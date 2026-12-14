"""guardable 候选的裁决器。

背景：归化分三通道——protected（永不合并）、case_only（仅大小写差异，自动合）、
guardable（fold_key 相同但原文有别，需裁决）。裁决结果写 `kb_fold_decision`，
cleanup 只认 `allow_merge`。

裁决分两档：
  * **自动档**：原文差异只在分隔符（空格 / 连字符 / 下划线 / 点）的增删上，
    去掉分隔符后完全一致。这类是同一实体的不同写法，直接 allow_merge。
  * **人工档**：差异涉及其他字符（全角、特殊符号、词序），规则判不了，
    只写一条 unresolved 等人看——**不阻塞**，也不会被自动合并。

用法：
    python adjudicate.py            # 干跑：只打印判定，不写库
    python adjudicate.py --execute  # 写 decision / unresolved
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import defaultdict

import psycopg2
import psycopg2.extras

HERE = __file__.rsplit("/", 1)[0]
sys.path.insert(0, HERE)

from fold import fold_key, fold_pair, normalized_type, protected  # noqa: E402

logger = logging.getLogger("adjudicate")

from config import get_dsn_dict  # noqa: E402

DSN = get_dsn_dict()

_SEP_ONLY = re.compile(r"[ \t\r\n\u3000._\-]+")
_RULE_VERSION = 1


def _squash(s: str) -> str:
    """去掉全部分隔符并 casefold，用于判断「差异是否只在分隔符」。"""
    return _SEP_ONLY.sub("", (s or "").strip().casefold())


def classify(names: list[str]) -> tuple[str, str]:
    """返回 (auto|manual, 理由)。"""
    if len({_squash(n) for n in names}) == 1:
        return "auto", "separator_only"
    return "manual", "non_separator_diff"


def collect(cur) -> list[dict]:
    cur.execute("""SELECT id, name, entity_type, created_at FROM kb_entities
                   WHERE deleted_at IS NULL""")
    rows = cur.fetchall()

    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        if protected(r["name"]):
            continue
        buckets[(normalized_type(r["entity_type"]), fold_key(r["name"]))].append(
            {"id": str(r["id"]), "name": r["name"], "type": normalized_type(r["entity_type"]),
             "created_at": r["created_at"]})

    groups = []
    for (etype, fk), items in buckets.items():
        if len(items) < 2:
            continue
        names = [i["name"] for i in items]
        channels = set()
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ch = fold_pair(names[i], names[j])
                if ch:
                    channels.add(ch)
        # 含 protected 的组整组跳过（规则上永不合并）
        if "protected" in channels or "guardable" not in channels:
            continue
        action, reason = classify(names)
        groups.append({"entity_type": etype, "fold_key": fk, "members": items,
                       "mode": action, "reason": reason})
    return groups


def ref_counts(cur, ids: list[str]) -> dict[str, int]:
    cur.execute(
        """SELECT e, count(*) AS n FROM (
             SELECT source_id AS e FROM kb_relations WHERE source_id = ANY(%s::uuid[])
             UNION ALL
             SELECT target_id FROM kb_relations WHERE target_id = ANY(%s::uuid[])
             UNION ALL
             SELECT unnest(entity_ids) FROM kb_observations WHERE entity_ids && %s::uuid[]
             UNION ALL
             SELECT unnest(entity_ids) FROM kb_insights WHERE entity_ids && %s::uuid[]
           ) t GROUP BY e""",
        (ids, ids, ids, ids),
    )
    out = {i: 0 for i in ids}
    for row in cur.fetchall():
        out[str(row["e"])] = int(row["n"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="真跑（默认 dry-run）")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    import time as _time
    _t0 = _time.monotonic()

    conn = psycopg2.connect(**DSN)
    conn.autocommit = False
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        groups = collect(cur)
        logger.info("[adjudicate] 开始 待裁决组数=%d", len(groups))
        print("guardable 候选组: %d" % len(groups))
        if not groups:
            print("无候选。")
            logger.info("[adjudicate] 完成 处理=0组 耗时=%.1fs", _time.monotonic() - _t0)
            return 0

        auto_n = manual_n = 0
        for g in groups:
            ids = [m["id"] for m in g["members"]]
            counts = ref_counts(cur, ids)
            survivor = sorted(g["members"],
                              key=lambda m: (-counts.get(m["id"], 0), m["created_at"], m["id"]))[0]
            print("\n[%s] fold_key=%r  mode=%s (%s)"
                  % (g["entity_type"], g["fold_key"], g["mode"], g["reason"]))
            for m in g["members"]:
                mark = "←保留" if m["id"] == survivor["id"] else ""
                print("    %s  %r  引用=%d %s" % (m["id"][:8], m["name"],
                                                counts.get(m["id"], 0), mark))

            if g["mode"] == "auto":
                auto_n += 1
                if not args.execute:
                    continue
                cur.execute(
                    """INSERT INTO kb_fold_decision
                         (bank_id, entity_type, fold_key, fold_rule_version, verdict,
                          approved_entity_id, evidence, decided_by, status)
                       VALUES ('default', %s, %s, %s, 'allow_merge', %s, %s::jsonb,
                               'rule:separator_only', 'resolved')
                       ON CONFLICT (bank_id, entity_type, fold_key, fold_rule_version)
                       DO UPDATE SET verdict = 'allow_merge',
                                     approved_entity_id = EXCLUDED.approved_entity_id,
                                     evidence = EXCLUDED.evidence,
                                     updated_at = NOW()
                       RETURNING id""",
                    (g["entity_type"], g["fold_key"], _RULE_VERSION, survivor["id"],
                     json.dumps({"members": [m["name"] for m in g["members"]],
                                 "reason": g["reason"]}, ensure_ascii=False)),
                )
                decision_id = cur.fetchone()["id"]
                cur.execute(
                    """INSERT INTO kb_fold_decision_history
                         (decision_id, decision_bank_id, decision_entity_type,
                          decision_fold_key, decision_fold_rule_version,
                          new_verdict, new_approved_entity_id, new_status,
                          evidence_snapshot, decided_by, fold_rule_version)
                       VALUES (%s,'default',%s,%s,%s,'allow_merge',%s,'resolved',%s::jsonb,
                               'rule:separator_only',%s)""",
                    (decision_id, g["entity_type"], g["fold_key"], _RULE_VERSION,
                     survivor["id"],
                     json.dumps({"members": [m["name"] for m in g["members"]]},
                                ensure_ascii=False),
                     _RULE_VERSION),
                )
            else:
                manual_n += 1
                if not args.execute:
                    continue
                for m in g["members"]:
                    cur.execute(
                        """INSERT INTO kb_fold_unresolved
                             (bank_id, entity_type, raw_name, fold_key, reason, hit_layer)
                           VALUES ('default', %s, %s, %s, 'conflict_guard_missing',
                                   'fold')
                           ON CONFLICT DO NOTHING""",
                        (g["entity_type"], m["name"], g["fold_key"]),
                    )

        print("\n自动裁决: %d 组；待人工: %d 组" % (auto_n, manual_n))
        logger.info("[adjudicate] 完成 处理=%d组 耗时=%.1fs",
                    auto_n + manual_n, _time.monotonic() - _t0)
        if args.execute:
            conn.commit()
            print("已写入 decision / unresolved。")
        else:
            conn.rollback()
            print("[dry-run] 未写库。加 --execute 执行。")
        return 0
    except Exception:
        conn.rollback()
        logger.exception("裁决失败，已回滚")
        raise
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
