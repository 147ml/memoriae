# -*- coding: utf-8 -*-
"""白泽归化迁移执行器：建表 + 加列 + 补索引。幂等，可重复跑。

用法：
    python migrate.py              # 干跑（默认）：只报告将做什么，不写库
    python migrate.py --execute    # 真跑

设计要点：
  * 以 information_schema 的**实查结果**为基线，不信 schema.sql
    （存量库可能手工加过列，与建表脚本漂移过）
  * 先把现网表的关键列拍个快照写进日志，出问题能对照
  * 15 张 fold 表全部新建，不动现有 10 张表的数据
  * 唯一改动现有表的地方是两条 ALTER（加列，不删不改）
"""
from __future__ import annotations

import argparse
import os
import sys

import psycopg2

HERE = os.path.dirname(os.path.abspath(__file__))
QUERIES = os.path.join(HERE, "queries")

from config import get_dsn_dict  # noqa: E402

DSN = get_dsn_dict()

FOLD_TABLES = [
    "kb_fold_rule_version", "kb_fold_config", "kb_fold_config_history",
    "kb_fold_decision", "kb_fold_decision_history", "kb_fold_audit",
    "kb_fold_audit_event", "kb_fold_unresolved", "kb_fold_deadletter",
    "kb_entity_alias", "kb_fold_cleanup_state", "kb_fold_backup",
    "kb_fold_merge_log", "kb_fold_bump_state", "kb_fold_shadow_diff",
]

NEW_COLUMNS = [
    ("kb_batch_state", "exec_id", "uuid"),
    ("kb_entities", "deleted_at", "timestamp with time zone"),
    ("kb_entities", "merged_into", "uuid"),
]

NEW_INDEXES = [
    "idx_entities_alive",
    "idx_relations_target_created",
]


def _connect():
    conn = psycopg2.connect(**DSN)
    conn.autocommit = False
    return conn


def _query(cur, sql, params=None):
    cur.execute(sql, params)
    return cur.fetchall()


def survey(cur) -> dict:
    """实查现状：哪些要建、哪些已有。"""
    cur.execute("""SELECT table_name FROM information_schema.tables
                   WHERE table_schema = 'public'""")
    tables = {r[0] for r in _query(cur, """SELECT table_name FROM information_schema.tables
                                           WHERE table_schema = 'public'""")}

    cur.execute("""SELECT table_name, column_name FROM information_schema.columns
                   WHERE table_schema = 'public'""")
    columns = {(r[0], r[1]) for r in cur.fetchall()}

    cur.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")
    indexes = {r[0] for r in cur.fetchall()}

    missing_tables = [t for t in FOLD_TABLES if t not in tables]
    missing_columns = [c for c in NEW_COLUMNS if (c[0], c[1]) not in columns]
    missing_indexes = [i for i in NEW_INDEXES if i not in indexes]

    # 现网关键表行数（迁移前后对比，防误改数据）
    counts = {}
    for t in ("kb_entities", "kb_relations", "kb_observations", "kb_insights",
              "kb_batch_state"):
        if t in tables:
            cur.execute("SELECT count(*) FROM %s" % t)
            counts[t] = cur.fetchone()[0]

    return {
        "tables": tables,
        "columns": columns,
        "missing_tables": missing_tables,
        "missing_columns": missing_columns,
        "missing_indexes": missing_indexes,
        "counts": counts,
    }


def report(state: dict) -> None:
    print("== 迁移前核对 ==")
    print("现网表数: %d" % len(state["tables"]))
    print("待建 fold 表: %s" % (", ".join(state["missing_tables"]) or "无"))
    print("待加列: %s" % (", ".join("%s.%s" % (c[0], c[1]) for c in state["missing_columns"]) or "无"))
    print("待建索引: %s" % (", ".join(state["missing_indexes"]) or "无"))
    print("现网行数: %s" % ", ".join("%s=%d" % kv for kv in state["counts"].items()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="真跑（默认只干跑）")
    args = ap.parse_args()

    conn = _connect()
    cur = conn.cursor()
    try:
        state = survey(cur)
        report(state)

        if not (state["missing_tables"] or state["missing_columns"] or state["missing_indexes"]):
            print("\n已是最新，无需迁移。")
            return 0

        if not args.execute:
            print("\n[dry-run] 未写库。加 --execute 执行。")
            return 0

        # 1) 建 15 张表（schema_fold.sql 自身幂等）
        schema_sql = open(os.path.join(QUERIES, "schema_fold.sql"), encoding="utf-8").read()
        cur.execute(schema_sql)
        print("\n[1/3] schema_fold.sql 已执行")

        # 2) 加列 + 索引（migrate_fold.sql 自身幂等）
        migrate_sql = open(os.path.join(QUERIES, "migrate_fold.sql"), encoding="utf-8").read()
        cur.execute(migrate_sql)
        print("[2/3] migrate_fold.sql 已执行")

        # 3) 复核：列与表都在、行数没变
        after = survey(cur)
        assert not after["missing_tables"], "仍有表缺失: %s" % after["missing_tables"]
        assert not after["missing_columns"], "仍有列缺失: %s" % after["missing_columns"]
        for table, before_n in state["counts"].items():
            after_n = after["counts"].get(table)
            assert after_n == before_n, "%s 行数变化 %s → %s" % (table, before_n, after_n)
        print("[3/3] 复核通过（表/列齐全，现有数据行数未变）")

        conn.commit()
        print("\n迁移完成。")
        return 0
    except Exception:
        conn.rollback()
        print("\n迁移失败，已回滚。", file=sys.stderr)
        raise
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
