"""批量合并流水线：把重复实体真正合掉（原 cleanup）。

单事务七步。设计取舍：

  * **只合并 case_only 组**（同类型、仅大小写/边缘空白不同）。guardable 组
    （分隔符/全角等差异）需要 decision 表支撑，本版不自动动。
  * **软删除**：被并实体不删行，只置 `deleted_at` + `merged_into`，回滚就是翻回来。
  * **压平链**：合并时把所有指向被并实体的 `merged_into` 直接改指 survivor，
    链长恒为 1，读侧只过滤 `deleted_at IS NULL`、不做递归。
  * **每分量一份 before-image**：文件先 fsync + 算 sha256 + 落 manifest，
    任一步失败就整批回滚，不做「先改后备份」。

默认 dry-run，`--execute` 才写库。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import uuid
from datetime import datetime, timezone

import psycopg2
import psycopg2.extras

# 不注册的话 uuid[] 数组会以 PG 文本格式("{a,b}")返回字符串，
# 下游按字符遍历会静默出错（实测：数组被拆成 38 个字符元素）。
psycopg2.extras.register_uuid()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from fold import fold_key, fold_pair, normalized_type  # noqa: E402

logger = logging.getLogger("cleanup")

from config import get_dsn_dict  # noqa: E402

DSN = get_dsn_dict()
BACKUP_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
    "hermes", "data", "fold_ops")
NS_FOLD = uuid.UUID("6f1d4c2e-9a3b-4c5d-8e7f-0a1b2c3d4e5f")


# ── 候选发现 ────────────────────────────────────────────────────────
def find_groups(cur, bank: str = "default", version: int = 1) -> list[dict]:
    """按 (type, fold_key) 分桶，返回可合并的组。

    两条来源：
      * case_only —— 组内两两仅大小写差异，直接可合；
      * guardable —— fold_key 相同但原文有别（空格/连字符/全角…），
        **必须有 decision=allow_merge 且 approved 实体仍在组内**才可合。

    含 protected 的组整组跳过（规则上永不合并）。
    """
    cur.execute(
        """SELECT id, name, entity_type, created_at
           FROM kb_entities
           WHERE bank_id = %s AND deleted_at IS NULL""",
        (bank,),
    )
    buckets: dict[tuple[str, str], list[dict]] = {}
    for r in cur.fetchall():
        etype = normalized_type(r["entity_type"])
        buckets.setdefault((etype, fold_key(r["name"])), []).append(
            {"id": str(r["id"]), "name": r["name"], "type": etype,
             "created_at": r["created_at"]}
        )

    groups = []
    for (etype, fk), rows in buckets.items():
        if len(rows) < 2:
            continue
        channels = set()
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                ch = fold_pair(rows[i]["name"], rows[j]["name"])
                if ch:
                    channels.add(ch)
        if not channels or "protected" in channels:
            continue

        ids = [r["id"] for r in rows]
        if channels <= {"case_only"}:
            groups.append({"entity_type": etype, "fold_key": fk, "members": rows,
                           "source": "case_only", "approved": None})
            continue

        if "guardable" not in channels:
            continue
        # guardable：查裁决
        cur.execute(
            """SELECT verdict, approved_entity_id, status FROM kb_fold_decision
               WHERE bank_id = %s AND entity_type = %s AND fold_key = %s
                 AND fold_rule_version = %s
               LIMIT 1""",
            (bank, etype, fk, version),
        )
        d = cur.fetchone()
        if not d or d["verdict"] != "allow_merge" or d["status"] != "resolved":
            continue
        approved = str(d["approved_entity_id"])
        if approved not in ids:
            # 裁决指向的实体已经不在组里（被合走或改名）→ 视为 stale，不合并
            logger.warning("decision 的 approved 实体不在组内，跳过: %r", fk)
            continue
        groups.append({"entity_type": etype, "fold_key": fk, "members": rows,
                       "source": "guardable", "approved": approved})
    return groups


def pick_survivor(cur, members: list[dict], approved: str | None = None) -> str:
    """裁决钦定的实体优先；否则 引用总数最多 → created_at 最早 → id 字典序最小。"""
    if approved:
        return approved
    ids = [m["id"] for m in members]
    counts = {i: 0 for i in ids}
    cur.execute(
        """SELECT e, count(*) AS n FROM (
             SELECT source_id AS e FROM kb_relations WHERE source_id = ANY(%s::uuid[])
             UNION ALL
             SELECT target_id FROM kb_relations WHERE target_id = ANY(%s::uuid[])
             UNION ALL
             SELECT unnest(entity_ids) FROM kb_observations WHERE entity_ids && %s::uuid[]
           ) t GROUP BY e""",
        (ids, ids, ids),
    )
    # 注意：游标是 RealDictCursor，取出来是 dict 不是 tuple
    for row in cur.fetchall():
        eid = str(row["e"])
        counts[eid] = counts.get(eid, 0) + int(row["n"])

    def sort_key(m):
        return (-counts.get(m["id"], 0), m["created_at"], m["id"])

    return sorted(members, key=sort_key)[0]["id"]


# ── before-image ────────────────────────────────────────────────────
def snapshot_rows(cur, ids: list[str]) -> dict:
    """把受影响行整行取出，作为回滚依据。"""
    cur.execute("SELECT * FROM kb_entities WHERE id = ANY(%s::uuid[])", (ids,))
    entities = [dict(r) for r in cur.fetchall()]

    cur.execute("""SELECT * FROM kb_relations
                   WHERE source_id = ANY(%s::uuid[]) OR target_id = ANY(%s::uuid[])""",
                (ids, ids))
    relations = [dict(r) for r in cur.fetchall()]

    cur.execute("""SELECT id, entity_ids FROM kb_observations
                   WHERE entity_ids && %s::uuid[]""", (ids,))
    observations = [dict(r) for r in cur.fetchall()]

    cur.execute("""SELECT id, entity_ids FROM kb_insights
                   WHERE entity_ids && %s::uuid[]""", (ids,))
    insights = [dict(r) for r in cur.fetchall()]

    cur.execute("""SELECT * FROM kb_entity_alias WHERE entity_id = ANY(%s::uuid[])""", (ids,))
    aliases = [dict(r) for r in cur.fetchall()]

    return {"entities": entities, "relations": relations,
            "observations": observations, "insights": insights, "aliases": aliases}


def write_backup(exec_id: str, run_id: str, idx: int, payload: dict,
                 merge_event_id: str) -> dict:
    """写 before-image 文件：fsync 文件 + 算 sha256 + 返回 manifest 字段。"""
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    out_dir = os.path.join(BACKUP_DIR, day)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "merge_%s_%02d.json" % (merge_event_id[:8], idx))

    data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())

    digest = hashlib.sha256(data).hexdigest()
    with open(path, "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == digest, "备份校验和不一致"

    return {
        "file_path": path,
        "sha256": digest,
        "row_counts": {k: len(v) for k, v in payload.items()},
        "cleanup_run_id": run_id,
        "component_idx": idx,
        "merge_event_id": merge_event_id,
        "exec_id": exec_id,
    }


# ── 合并动作 ────────────────────────────────────────────────────────
def replace_dedupe(values, old, new) -> list[str]:
    """把数组里的 old 换成 new，保序去重。

    为什么不在 SQL 里做：`unnest + WITH ORDINALITY + GROUP BY + array_agg ORDER BY`
    这一套在 UPDATE 子查询里实测行为不对（数组反而膨胀），可读性与可测性都差。
    实体量级 800+，Python 侧处理完全够用。
    """
    out: list[str] = []
    old_s, new_s = str(old), str(new)
    for v in values or []:
        s = new_s if str(v) == old_s else str(v)
        if s not in out:
            out.append(s)
    return out


def merge_one(cur, survivor: str, merged: str, etype: str) -> dict:
    """把 merged 合进 survivor。返回各步影响行数。"""
    stats = {}

    # 1) 关系：先搬再删（搬的时候靠唯一约束去重）
    cur.execute(
        """INSERT INTO kb_relations
             (bank_id, source_id, target_id, relation_type, metadata, valid_from, created_at)
           SELECT bank_id, %(survivor)s, target_id, relation_type, metadata, valid_from, created_at
           FROM kb_relations WHERE source_id = %(merged)s
           ON CONFLICT (source_id, target_id, relation_type) DO NOTHING""",
        {"survivor": survivor, "merged": merged},
    )
    stats["relations_moved_out"] = cur.rowcount
    cur.execute(
        """INSERT INTO kb_relations
             (bank_id, source_id, target_id, relation_type, metadata, valid_from, created_at)
           SELECT bank_id, source_id, %(survivor)s, relation_type, metadata, valid_from, created_at
           FROM kb_relations WHERE target_id = %(merged)s
           ON CONFLICT (source_id, target_id, relation_type) DO NOTHING""",
        {"survivor": survivor, "merged": merged},
    )
    stats["relations_moved_in"] = cur.rowcount
    cur.execute(
        "DELETE FROM kb_relations WHERE source_id = %s OR target_id = %s",
        (merged, merged),
    )
    stats["relations_deleted"] = cur.rowcount
    cur.execute("DELETE FROM kb_relations WHERE source_id = target_id")
    stats["self_loops_removed"] = cur.rowcount

    # 2) 观察的 entity_ids：保序去重（Python 侧处理，见 replace_dedupe 注释）
    cur.execute(
        "SELECT id, entity_ids FROM kb_observations WHERE %s = ANY(entity_ids)",
        (merged,),
    )
    obs_rows = cur.fetchall()
    for row in obs_rows:
        new_ids = replace_dedupe(row["entity_ids"], merged, survivor)
        cur.execute("UPDATE kb_observations SET entity_ids = %s::uuid[] WHERE id = %s",
                    (new_ids, row["id"]))
    stats["observations_rewritten"] = len(obs_rows)

    # 2b) 归纳层同理，否则 insight 还会挂在墓碑实体上
    cur.execute(
        "SELECT id, entity_ids FROM kb_insights WHERE %s = ANY(entity_ids)",
        (merged,),
    )
    ins_rows = cur.fetchall()
    for row in ins_rows:
        new_ids = replace_dedupe(row["entity_ids"], merged, survivor)
        cur.execute("UPDATE kb_insights SET entity_ids = %s::uuid[] WHERE id = %s",
                    (new_ids, row["id"]))
    stats["insights_rewritten"] = len(ins_rows)

    # 3) alias 并入
    cur.execute(
        """INSERT INTO kb_entity_alias (bank_id, entity_type, alias_name, entity_id, source)
           SELECT bank_id, entity_type, alias_name, %(survivor)s, source
           FROM kb_entity_alias WHERE entity_id = %(merged)s
           ON CONFLICT (bank_id, entity_type, alias_name) DO NOTHING""",
        {"survivor": survivor, "merged": merged},
    )
    stats["aliases_moved"] = cur.rowcount
    cur.execute("UPDATE kb_entity_alias SET invalidated_at = NOW() WHERE entity_id = %s",
                (merged,))
    stats["aliases_invalidated"] = cur.rowcount

    # 4) 软删除 + 压平链
    cur.execute(
        """UPDATE kb_entities
           SET deleted_at = NOW(), merged_into = %s, updated_at = NOW()
           WHERE id = %s""",
        (survivor, merged),
    )
    stats["soft_deleted"] = cur.rowcount
    cur.execute("UPDATE kb_entities SET merged_into = %s WHERE merged_into = %s",
                (survivor, merged))
    stats["chain_flattened"] = cur.rowcount

    # 5) 别名表里也记一条「原名→survivor」，让读侧能命中
    cur.execute(
        """SELECT name FROM kb_entities WHERE id = %s""", (merged,))
    row = cur.fetchone()
    if row and row["name"]:
        cur.execute(
            """INSERT INTO kb_entity_alias (bank_id, entity_type, alias_name, entity_id, source)
               VALUES ('default', %s, %s, %s, 'fold')
               ON CONFLICT (bank_id, entity_type, alias_name) DO NOTHING""",
            (etype, row["name"], survivor),
        )
        stats["alias_recorded"] = cur.rowcount

    return stats


# ── post-check ──────────────────────────────────────────────────────
def post_check(cur, survivor: str, merged: str) -> list[str]:
    """事务内检查。游标是 RealDictCursor，取值一律按列名。"""
    problems = []

    def scalar(sql, params=()):
        cur.execute(sql, params)
        row = cur.fetchone()
        return list(row.values())[0] if row else 0

    if scalar("SELECT count(*) AS n FROM kb_relations "
              "WHERE source_id IS NULL OR target_id IS NULL"):
        problems.append("存在悬空关系")
    if scalar("SELECT count(*) AS n FROM kb_relations WHERE source_id = target_id"):
        problems.append("存在自环")
    if scalar("SELECT count(*) AS n FROM kb_relations "
              "WHERE source_id = %s OR target_id = %s", (merged, merged)):
        problems.append("被并实体仍被关系引用")
    cur.execute("SELECT deleted_at, merged_into FROM kb_entities WHERE id = %s", (merged,))
    row = cur.fetchone()
    if not row or row["deleted_at"] is None or str(row["merged_into"]) != survivor:
        problems.append("被并实体未正确软删")
    if scalar("SELECT count(*) AS n FROM kb_entities "
              "WHERE merged_into = %s AND deleted_at IS NOT NULL", (merged,)):
        problems.append("压平链未生效（仍有指向被并实体的 merged_into）")
    return problems


# ── 主流程 ──────────────────────────────────────────────────────────
def run(execute: bool = False, bank: str = "default") -> int:
    conn = psycopg2.connect(**DSN)
    conn.autocommit = False
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    problems_total = 0
    try:
        # 1) 取锁（不碰 exec_id —— exec_id 只属 batch 执行域）
        cur.execute("""UPDATE kb_batch_state SET processing = TRUE, started_at = NOW()
                       WHERE id = 1 AND processing = FALSE RETURNING id""")
        if not cur.fetchone():
            print("已有批在跑，退出。")
            conn.rollback()
            return 1

        # 2) 取 run_id：仅上次已结束才换新的
        cur.execute("""INSERT INTO kb_fold_cleanup_state (id, run_id, status, started_at)
                       VALUES (1, gen_random_uuid(), 'running', NOW())
                       ON CONFLICT (id) DO UPDATE SET
                         run_id = CASE WHEN kb_fold_cleanup_state.status = 'running'
                                       THEN kb_fold_cleanup_state.run_id
                                       ELSE gen_random_uuid() END,
                         status = 'running', started_at = NOW()
                       RETURNING run_id, component_count""")
        row = cur.fetchone()
        run_id = str(row["run_id"])
        exec_id = run_id

        groups = find_groups(cur, bank)
        print("发现可合并组: %d" % len(groups))
        if not groups:
            cur.execute("UPDATE kb_fold_cleanup_state SET status='done', updated_at=NOW() "
                        "WHERE id=1")
            conn.commit()
            print("无可合并组，结束。")
            return 0

        total_merges = 0
        merge_seq = 0          # 跨分量单调递增，用作 backup 的 component_idx
        for idx, g in enumerate(groups):
            members = g["members"]
            survivor = pick_survivor(cur, members, g.get("approved"))
            merged_list = [m["id"] for m in members if m["id"] != survivor]
            print("  组 %d [%s/%s] %s → survivor=%s，待并 %d 个"
                  % (idx, g["entity_type"], g.get("source", "?"),
                     [m["name"] for m in members], survivor[:8], len(merged_list)))

            if not execute:
                total_merges += len(merged_list)
                continue

            # 3) 二次校验
            all_ids = [m["id"] for m in members]
            cur.execute("""SELECT id, name, entity_type FROM kb_entities
                           WHERE id = ANY(%s::uuid[]) AND deleted_at IS NULL""", (all_ids,))
            if len(cur.fetchall()) != len(all_ids):
                print("    跳过：成员状态已变")
                continue

            # 4~5) 逐个成员：一次合并 = 一份 before-image + 一条 merge_log
            for merged in merged_list:
                # merge_event_id 按 (survivor, merged) 派生：
                #   · 确定性 → 崩溃重跑得到同一 id，merge_log 命中即 no-op
                #   · 按「分量」派生会让同分量的第二个成员撞 UNIQUE(merge_event_id)
                merge_event_id = str(uuid.uuid5(
                    NS_FOLD, "%s:%s:%s" % (run_id, survivor, merged)))

                # 每次合并前重新取快照：上一次合并已经改过数据
                payload = snapshot_rows(cur, all_ids)
                manifest = write_backup(exec_id, run_id, merge_seq, payload, merge_event_id)
                merge_seq += 1
                cur.execute(
                    """INSERT INTO kb_fold_backup
                         (exec_id, cleanup_run_id, component_idx, file_path, sha256,
                          row_counts, fold_rule_version, state, merge_event_id)
                       VALUES (%(exec_id)s, %(cleanup_run_id)s, %(component_idx)s,
                               %(file_path)s, %(sha256)s, %(row_counts)s::jsonb, 1,
                               'prepared', %(merge_event_id)s)
                       RETURNING id""",
                    {**manifest, "row_counts": json.dumps(manifest["row_counts"])},
                )
                backup_id = cur.fetchone()["id"]

                stats = merge_one(cur, survivor, merged, g["entity_type"])
                cur.execute(
                    """INSERT INTO kb_fold_merge_log
                         (merge_event_id, survivor_id, merged_id, backup_id, exec_id)
                       VALUES (%s, %s, %s, %s, %s)""",
                    (merge_event_id, survivor, merged, backup_id, exec_id),
                )
                total_merges += 1
                print("    merged %s: %s" % (merged[:8], stats))

                # 审计：一次合并会写多行 action，靠 merge:{id}:{action}:{seq} 保唯一
                cur.execute(
                    """INSERT INTO kb_fold_audit
                         (mode, channel, action, raw_name, final_entity_id, exec_id,
                          idempotency_key, fold_rule_version, backup_id, merge_event_id)
                       VALUES ('active','case_only','merge_fusing',
                               (SELECT name FROM kb_entities WHERE id=%s), %s, %s, %s, 1, %s, %s)
                       ON CONFLICT (idempotency_key) DO NOTHING""",
                    (merged, survivor, exec_id,
                     "merge:%s:merge_fusing:0" % merge_event_id,
                     backup_id, merge_event_id),
                )

                # 6) post-check（不 commit）
                problems = post_check(cur, survivor, merged)
                if problems:
                    problems_total += len(problems)
                    print("    !! post-check 失败: %s → 回滚" % problems)
                    conn.rollback()
                    return 2

        if not execute:
            conn.rollback()
            print("\n[dry-run] 未写库，预计合并 %d 个实体。加 --execute 执行。" % total_merges)
            return 0

        # 7) 事务内标 done，再 commit
        cur.execute("""UPDATE kb_fold_cleanup_state
                       SET status='done', component_count=%s, updated_at=NOW()
                       WHERE id=1""", (len(groups),))
        conn.commit()
        print("\n完成：合并 %d 个实体，run_id=%s" % (total_merges, run_id))
        return 0
    except Exception:
        conn.rollback()
        logger.exception("cleanup 失败，已回滚")
        raise
    finally:
        # 释放锁（独立语句）
        try:
            cur.execute("UPDATE kb_batch_state SET processing = FALSE WHERE id = 1")
            conn.commit()
        except Exception:
            pass
        cur.close()
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="真跑（默认 dry-run）")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run(execute=args.execute)


if __name__ == "__main__":
    sys.exit(main())
