# -*- coding: utf-8 -*-
"""schema_fold.sql 的真库集成测试：在临时 schema 里建表、验约束、清理。

这是「DDL 不要只审文本」的落地——每轮被挑出的 PK/CHECK/jsonb 问题都靠它兜住。
不碰任何 live 表：所有对象建在 tmp_fold_test schema，结束时 DROP CASCADE。
"""
import os
import sys

import psycopg2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
SCHEMA_SQL = os.path.join(os.path.dirname(HERE), "queries", "schema_fold.sql")
TEST_SCHEMA = "tmp_fold_test"

from config import get_dsn_dict  # noqa: E402

DSN = get_dsn_dict()


def _connect(search_path=None):
    conn = psycopg2.connect(**DSN)
    conn.autocommit = True
    with conn.cursor() as cur:
        if search_path:
            cur.execute("SET search_path = %s, public" % search_path)
    return conn


def main() -> int:
    sql = open(SCHEMA_SQL, encoding="utf-8").read()
    fails = []

    def check(name, fn):
        try:
            fn()
            print("PASS  %s" % name)
        except Exception as e:  # noqa: BLE001
            fails.append((name, repr(e)))
            print("FAIL  %s  →  %s" % (name, e))

    conn = _connect()
    with conn.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS %s CASCADE" % TEST_SCHEMA)
        cur.execute("CREATE SCHEMA %s" % TEST_SCHEMA)
    conn.close()

    conn = _connect(TEST_SCHEMA)
    cur = conn.cursor()

    check("schema_fold.sql 可执行", lambda: cur.execute(sql))

    def table_count():
        cur.execute("""SELECT count(*) FROM information_schema.tables
                       WHERE table_schema = %s AND table_name LIKE 'kb_%%'""",
                    (TEST_SCHEMA,))
        n = cur.fetchone()[0]
        assert n == 15, "期望 15 张表，实际 %d" % n
    check("15 张表齐全", table_count)

    def every_table_has_pk():
        cur.execute("""SELECT t.table_name FROM information_schema.tables t
                       WHERE t.table_schema = %s AND t.table_name LIKE 'kb_%%'
                         AND NOT EXISTS (
                           SELECT 1 FROM information_schema.table_constraints c
                           WHERE c.table_schema = t.table_schema
                             AND c.table_name = t.table_name
                             AND c.constraint_type = 'PRIMARY KEY')""",
                    (TEST_SCHEMA,))
        missing = [r[0] for r in cur.fetchall()]
        assert not missing, "缺主键: %s" % missing
    check("每张表都有主键", every_table_has_pk)

    def action_enum_has_new_items():
        cur.execute("SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname LIKE 'kb_fold_audit_action_check%%' LIMIT 1")
        row = cur.fetchone()
        assert row, "找不到 action CHECK 约束"
        ddl = row[0]
        for item in ("soft_deleted_hit", "conflict_soft_deleted", "endpoint_hit",
                     "merge_backup_written", "conflict_alias_type"):
            assert item in ddl, "action 枚举缺 %s" % item
    check("action 枚举含新增项", action_enum_has_new_items)

    def audit_insert_works():
        cur.execute("""INSERT INTO kb_fold_audit
            (mode, channel, action, raw_name, exec_id, idempotency_key, fold_rule_version)
            VALUES ('shadow','case_only','soft_deleted_hit','X',
                    gen_random_uuid(),'k-%s',1)""" % os.getpid())
    check("audit 可插入（含新增 action）", audit_insert_works)

    def audit_bad_action_rejected():
        try:
            cur.execute("""INSERT INTO kb_fold_audit
                (mode, channel, action, raw_name, exec_id, idempotency_key, fold_rule_version)
                VALUES ('shadow','case_only','not_an_action','X',
                        gen_random_uuid(),'bad-%s',1)""" % os.getpid())
        except psycopg2.errors.CheckViolation:
            return
        raise AssertionError("非法 action 未被 CHECK 拦住")
    check("非法 action 被拒", audit_bad_action_rejected)

    def decision_constraints():
        # allow_merge 必须有 approved_entity_id
        try:
            cur.execute("""INSERT INTO kb_fold_decision
                (bank_id, entity_type, fold_key, fold_rule_version, verdict, status)
                VALUES ('default','tool','x',1,'allow_merge','resolved')""")
        except psycopg2.errors.CheckViolation:
            pass
        else:
            raise AssertionError("allow_merge 缺 approved_entity_id 未被拦")
        # force_review 必须 open
        try:
            cur.execute("""INSERT INTO kb_fold_decision
                (bank_id, entity_type, fold_key, fold_rule_version, verdict, status)
                VALUES ('default','tool','x',1,'force_review','resolved')""")
        except psycopg2.errors.CheckViolation:
            pass
        else:
            raise AssertionError("force_review + resolved 未被拦")
        # 合法插入
        cur.execute("""INSERT INTO kb_fold_decision
            (bank_id, entity_type, fold_key, fold_rule_version, verdict, status)
            VALUES ('default','tool','x',1,'force_review','open')""")
    check("decision 的 verdict×status 约束", decision_constraints)

    def jsonb_candidates_ok():
        cur.execute("""INSERT INTO kb_fold_audit
            (mode, channel, action, raw_name, exec_id, idempotency_key,
             fold_rule_version, candidates, candidate_count)
            VALUES ('shadow','guardable','reused','Y',gen_random_uuid(),'j-%s',1,
                    '[]'::jsonb, 0)""" % os.getpid())
        # 对象类型必须被拒
        try:
            cur.execute("""INSERT INTO kb_fold_audit
                (mode, channel, action, raw_name, exec_id, idempotency_key,
                 fold_rule_version, candidates, candidate_count)
                VALUES ('shadow','guardable','reused','Z',gen_random_uuid(),'k2-%s',1,
                        '{"a":1}'::jsonb, 1)""" % os.getpid())
        except psycopg2.errors.CheckViolation:
            return
        raise AssertionError("candidates 存成对象未被拦")
    check("candidates 限制为数组", jsonb_candidates_ok)

    def shadow_diff_unique():
        eid = "11111111-1111-1111-1111-111111111111"
        cur.execute("""INSERT INTO kb_fold_shadow_diff
            (exec_id, action_idx, raw_name, entity_type, channel)
            VALUES (%s, 0, 'A', 'tool', 'case_only')""", (eid,))
        try:
            cur.execute("""INSERT INTO kb_fold_shadow_diff
                (exec_id, action_idx, raw_name, entity_type, channel)
                VALUES (%s, 0, 'A', 'tool', 'case_only')""", (eid,))
        except psycopg2.errors.UniqueViolation:
            pass
        else:
            raise AssertionError("shadow_diff 同 (exec,action_idx,name,type) 未被拦")
        # 换 action_idx 可插 —— 覆盖「同批跨 chunk 重复名」
        cur.execute("""INSERT INTO kb_fold_shadow_diff
            (exec_id, action_idx, raw_name, entity_type, channel)
            VALUES (%s, 1, 'A', 'tool', 'case_only')""", (eid,))
    check("shadow_diff 唯一键含 action_idx", shadow_diff_unique)

    cur.close()
    conn.close()

    conn = _connect()
    with conn.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS %s CASCADE" % TEST_SCHEMA)
    conn.close()
    print("\n临时 schema 已清理")

    print("\n==== 汇总 ====")
    print("总用例: %d 通过: %d 失败: %d" % (8, 8 - len(fails), len(fails)))
    for name, err in fails:
        print("  - %s: %s" % (name, err))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
