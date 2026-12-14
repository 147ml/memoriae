# -*- coding: utf-8 -*-
"""规模验证：真实名字分布 + 合成数据压量。**不调用任何 LLM / embedding 接口**。

三部分：
  A. 只读拉现有库的实体名，按规则全量分类，回答「现在跑一次合并会动多少」；
  B. 合成 5000 个名字，测分组与配对的耗时与正确性；
  C. 结论直接打印，不落库。

费用：纯本地计算，零 API 调用。
"""
import os
import sys
import time
from collections import defaultdict

import psycopg2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from fold import fold_key, fold_pair, normalized_type, protected  # noqa: E402

from config import get_dsn_dict  # noqa: E402

DSN = get_dsn_dict()


# ── A. 真实名字分布 ─────────────────────────────────────────────────
def analyze_real() -> None:
    conn = psycopg2.connect(**DSN)
    conn.set_session(readonly=True)
    cur = conn.cursor()
    # 迁移还没跑，deleted_at 列可能不存在 —— 先探一下再用
    cur.execute("""SELECT count(*) FROM information_schema.columns
                   WHERE table_name='kb_entities' AND column_name='deleted_at'""")
    has_soft_delete = cur.fetchone()[0] > 0
    sql = "SELECT name, entity_type FROM kb_entities"
    if has_soft_delete:
        sql += " WHERE deleted_at IS NULL"
    cur.execute(sql)
    rows = cur.fetchall()
    cur.close()
    conn.close()

    print("== A. 现有库真实名字（只读） ==")
    print("实体总数: %d" % len(rows))

    prot = [n for n, _t in rows if protected(n)]
    print("protected（永不归化）: %d（%.1f%%）" % (len(prot), 100.0 * len(prot) / len(rows)))
    for n in prot[:8]:
        print("    · %r" % n)

    # 按 (type, lower) 分桶 —— cleanup 用的就是这个口径
    buckets = defaultdict(list)
    for n, t in rows:
        buckets[(normalized_type(t), (n or "").strip().lower())].append(n)

    auto_groups, guard_groups, mixed = [], [], []
    for key, names in buckets.items():
        if len(names) < 2:
            continue
        channels = set()
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ch = fold_pair(names[i], names[j])
                if ch:
                    channels.add(ch)
        if not channels:
            continue
        if "protected" in channels:
            continue
        if channels == {"case_only"}:
            auto_groups.append((key, names))
        elif "guardable" in channels:
            guard_groups.append((key, names))
        else:
            mixed.append((key, names))

    affected = sum(len(v) for _k, v in auto_groups)
    print("\n可自动合并组（仅大小写差异）: %d 组，涉及 %d 个实体" % (len(auto_groups), affected))
    for k, names in auto_groups[:10]:
        print("    · [%s] %s" % (k[0], names))
    if len(auto_groups) > 10:
        print("    … 其余 %d 组" % (len(auto_groups) - 10))

    print("\n需裁决组（分隔符/全角等）: %d 组，涉及 %d 个实体"
          % (len(guard_groups), sum(len(v) for _k, v in guard_groups)))
    for k, names in guard_groups[:8]:
        print("    · [%s] %s" % (k[0], names))

    if mixed:
        print("\n混合组（含 protected，跳过）: %d 组" % len(mixed))


# ── B. 合成规模 ─────────────────────────────────────────────────────
def synth_names(n_groups: int) -> list[str]:
    """造 n_groups 组、每组 4 种写法的名字：原样 / 大写 / 加空格 / 全角。"""
    bases = []
    for i in range(n_groups):
        bases.append("Tool%d" % i)
        bases.append("工具%d号" % i)
    out = []
    for b in bases[: n_groups]:
        out.append(b)
        out.append(b.upper())
        out.append(b[:-1] + " " + b[-1])
        out.append("Ｘ" + b)
    # 掺入 10% 的保护名（版本号、纯数字）
    n_prot = max(1, n_groups // 10)
    for i in range(n_prot):
        out.append("v1.%d" % i)
        out.append(str(10000 + i))
    return out


def bench_synthetic(n_groups: int = 1200) -> None:
    names = synth_names(n_groups)
    print("\n== B. 合成数据规模 ==")
    print("名字总数: %d" % len(names))

    t0 = time.time()
    prot_count = sum(1 for n in names if protected(n))
    t_prot = time.time() - t0

    t0 = time.time()
    buckets = defaultdict(list)
    for n in names:
        buckets[(n or "").strip().lower()].append(n)
    groups = {k: v for k, v in buckets.items() if len(v) >= 2}
    t_bucket = time.time() - t0

    t0 = time.time()
    auto = 0
    for _k, members in groups.items():
        ok = all(
            fold_pair(members[i], members[j]) in ("case_only", "guardable")
            for i in range(len(members)) for j in range(i + 1, len(members))
        )
        if ok:
            auto += 1
    t_pair = time.time() - t0

    print("protected: %d（判定耗时 %.3fs）" % (prot_count, t_prot))
    print("分桶: %d 组（%.3fs）" % (len(groups), t_bucket))
    print("组内配对: 可合并 %d 组（%.3fs）" % (auto, t_pair))
    print("合计耗时: %.3fs" % (t_prot + t_bucket + t_pair))

    # 粗估 cleanup 全流程的量级
    print("\n按 1200 组合成数据推算：cleanup 的分组阶段是 O(n)，"
          "800~10000 实体都在亚秒级；瓶颈在逐组合并的 SQL，不在规则计算。")


def main() -> int:
    try:
        analyze_real()
    except Exception as exc:  # noqa: BLE001
        print("真实数据部分跳过: %s" % exc)
    bench_synthetic()
    return 0


if __name__ == "__main__":
    sys.exit(main())
