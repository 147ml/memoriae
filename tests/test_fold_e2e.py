# -*- coding: utf-8 -*-
"""端到端验证：新链在**真 PostgreSQL** 上跑通。

之前的单测都是 mock，证明不了「真能合并」。这里在临时 schema 里建最小表结构，
造两条同名不同大小写的实体，跑 active 模式看是否复用同一个实体 + 写 alias；
再跑 shadow 模式，确认业务走 legacy、库里不多也不少。

不碰 public：所有对象建在 tmp_fold_e2e，结束 DROP CASCADE。
"""
import os
import sys
import uuid

import psycopg2
import psycopg2.extras

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import consolidation as C  # noqa: E402

from config import get_dsn_dict  # noqa: E402

DSN = get_dsn_dict()
SCHEMA = "tmp_fold_e2e"

BASE_DDL = """
CREATE TABLE kb_banks (
  id VARCHAR(100) PRIMARY KEY,
  name VARCHAR(200),
  mission TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW()
);
INSERT INTO kb_banks (id, name) VALUES ('default', '测试库');

CREATE TABLE kb_entities (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  bank_id VARCHAR(100),
  name VARCHAR(200) NOT NULL,
  entity_type VARCHAR(50),
  aliases TEXT[],
  metadata JSONB,
  embedding vector(768),
  created_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW(),
  deleted_at TIMESTAMPTZ,
  merged_into UUID
);
"""


class ConnDB:
    """把一条连接包成 engine 期待的 db 接口（execute 返回 list[dict]）。"""

    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, params=None):
        with self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            if cur.description:
                return [dict(r) for r in cur.fetchall()]
            return []


class FakeEmbedding:
    def embed(self, names):
        return [[0.01] * 768 for _ in names]

    def embed_one(self, name):
        return [0.01] * 768


def _connect(search_path=None):
    conn = psycopg2.connect(**DSN)
    conn.autocommit = False
    with conn.cursor() as cur:
        if search_path:
            cur.execute("SET search_path = %s" % search_path)
        else:
            cur.execute("SET search_path = public")
    conn.commit()
    return conn


def _make_engine(conn, mode):
    e = C.ConsolidationEngine.__new__(C.ConsolidationEngine)
    e._db = ConnDB(conn)
    e._embedding = FakeEmbedding()
    store = None
    if mode != "off":
        from fold_store import FoldStore
        store = FoldStore(e._db)
    e._fold_ctx = None if mode == "off" else C._FoldContext(
        mode=mode, version=1, exec_id=str(uuid.uuid4()), store=store)
    return e


def main() -> int:
    fails = []

    def check(name, fn):
        try:
            fn()
            print("PASS  %s" % name)
        except Exception as exc:  # noqa: BLE001
            fails.append((name, repr(exc)))
            print("FAIL  %s  →  %s" % (name, exc))

    # ── 准备临时 schema ────────────────────────────────────────
    setup = _connect()
    with setup.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS %s CASCADE" % SCHEMA)
        cur.execute("CREATE SCHEMA %s" % SCHEMA)
    setup.commit()
    setup.close()

    conn = _connect("%s, public" % SCHEMA)
    with conn.cursor() as cur:
        cur.execute(BASE_DDL)
        cur.execute(open(os.path.join(ROOT, "queries", "schema_fold.sql"),
                         encoding="utf-8").read())
        # 预置一条实体：Acme（tool）
        cur.execute("INSERT INTO kb_entities (bank_id, name, entity_type, embedding) "
                    "VALUES ('default','Acme','tool', %s::vector) RETURNING id",
                    ([0.01] * 768,))
        seed_id = str(cur.fetchone()[0])
    conn.commit()

    def count_entities():
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM kb_entities WHERE deleted_at IS NULL")
            return cur.fetchone()[0]

    # ── 用例 1：active 模式，大小写不同 → 复用同一实体 + 写 alias ──
    def case_active_case_only():
        e = _make_engine(conn, "active")
        got = e._resolve_entity("acme", "tool", "", {}, {})
        conn.commit()
        assert got == seed_id, "期望复用 %s，实际 %s" % (seed_id, got)
        assert count_entities() == 1, "不应该新建实体"
        with conn.cursor() as cur:
            cur.execute("SELECT entity_id, alias_name FROM kb_entity_alias")
            rows = cur.fetchall()
        assert len(rows) == 1, "应写一条 alias，实际 %d" % len(rows)
        assert rows[0][1] == "acme"
        # active 期必须留下审计（幂等键 + 动作 + 命中层）
        with conn.cursor() as cur:
            cur.execute("SELECT action, hit_layer, idempotency_key FROM kb_fold_audit")
            audits = cur.fetchall()
        assert audits, "active 解析必须写审计"
        assert audits[0][0] in ("reused", "create_new"), audits[0]
        assert audits[0][2], "幂等键不能为空"
    check("active：case_only 复用 + 写 alias", case_active_case_only)

    # ── 用例 2：active 模式，不同类型 → 挂起，不硬合 ──
    def case_active_cross_type():
        e = _make_engine(conn, "active")
        got = e._resolve_entity("Acme", "project", "", {}, {})
        conn.commit()
        assert got == "", "跨 type 应挂起（返回空），实际 %r" % got
        with conn.cursor() as cur:
            cur.execute("SELECT reason FROM kb_fold_unresolved")
            rows = [r[0] for r in cur.fetchall()]
        assert rows and rows[0] == "conflict_type", "应记 conflict_type，实际 %r" % rows
        assert count_entities() == 1, "不应新建实体"
    check("active：跨 type 挂起不硬合", case_active_cross_type)

    # ── 用例 3：shadow 模式，业务走 legacy、库里不变、旁路留痕 ──
    def case_shadow_no_side_effect():
        before = count_entities()
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM kb_fold_unresolved")
            unresolved_before = cur.fetchone()[0]
        e = _make_engine(conn, "shadow")
        got = e._resolve_entity("ACME", "tool", "", {}, {})
        e._fold_exit()          # 批末落 shadow_diff
        conn.commit()
        # legacy 只做精确同名匹配，"ACME" 与库里的 "Acme" 不同 → 它会新建。
        # 这正是归化要消除的重复：旁路应该识别出"本来可以复用"。
        assert got != seed_id, "legacy 对大小写不同会新建（预期行为）"
        assert count_entities() == before + 1, "shadow 业务照 legacy 走，会多一个实体"
        with conn.cursor() as cur:
            cur.execute("SELECT shadow_action, current_action FROM kb_fold_shadow_diff")
            rows = cur.fetchall()
        assert rows, "shadow 应留对照记录"
        assert rows[0][0] == "reused", "旁路应判为可复用，实际 %r" % (rows[0],)
        assert rows[0][1] == "create_new", "业务实际是新建，实际 %r" % (rows[0],)
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM kb_fold_unresolved")
            n_u = cur.fetchone()[0]
        assert n_u == unresolved_before, "shadow 不许写 unresolved"
    check("shadow：业务不变 + 旁路留痕", case_shadow_no_side_effect)

    # ── 用例 4：off 模式（未启用）→ 完全走 legacy，新表零写入 ──
    def case_off_zero_trace():
        before = count_entities()
        e = _make_engine(conn, "off")
        got = e._resolve_entity("Acme", "tool", "", {}, {})
        conn.commit()
        assert got == seed_id
        assert count_entities() == before
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM kb_entity_alias")
            assert cur.fetchone()[0] == 1, "off 模式不许新增 alias"
    check("off：零行为变化", case_off_zero_trace)

    # ── 用例 5：整数名/纯数字 → protected，不合并 ──
    def case_protected_not_merged():
        e = _make_engine(conn, "active")
        a = e._resolve_entity("v1.2", "tool", "", {"v1.2": [0.01]*768}, {})
        b = e._resolve_entity("v12", "tool", "", {"v12": [0.01]*768}, {})
        conn.commit()
        assert a and b and a != b, "protected 名字必须各建各的实体"
    check("active：protected 不合", case_protected_not_merged)

    # ── 用例 6：同批同名不同 type 是两个实体（缓存带 type）──
    def case_cache_with_type():
        e = _make_engine(conn, "active")
        t = e._resolve_entity("Beta", "tool", "", {"Beta": [0.01]*768}, {})
        p = e._resolve_entity("Beta", "project", "", {"Beta": [0.01]*768}, {})
        conn.commit()
        assert t != p, "同名不同类型必须是两个实体，实际 %s / %s" % (t, p)
    check("active：缓存带 type", case_cache_with_type)

    conn.close()

    cleanup = _connect()
    with cleanup.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS %s CASCADE" % SCHEMA)
    cleanup.commit()
    cleanup.close()
    print("\n临时 schema 已清理")

    print("\n==== 汇总 ====")
    total = 6
    print("总用例: %d 通过: %d 失败: %d" % (total, total - len(fails), len(fails)))
    for name, err in fails:
        print("  - %s: %s" % (name, err))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
