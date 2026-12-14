# -*- coding: utf-8 -*-
"""实体「同名唯一」的数据库保障测试。

两件事必须成立：
  1. ``uniq_entities_bank_lower_name`` 真的挡住两条未删同名（大小写不敏感），
     软删之后同名可以再建 —— 直接跑 queries/schema.sql 里那条 DDL 验证；
  2. 并发窗口：预检查不到、INSERT 才撞索引时，两条解析链都要「重查复用」对方
     刚建的那行，而不是把 UniqueViolation 抛出去打挂整批 20 轮。

全部在临时 schema 里造数据（跑完 DROP SCHEMA CASCADE），不碰 public。
"""
import os
import sys
import unittest
import uuid
from contextlib import contextmanager

import psycopg2
import psycopg2.extras

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import consolidation as C  # noqa: E402

from config import get_dsn_dict  # noqa: E402

DSN = get_dsn_dict()
SCHEMA = "tmp_uniq_entity"
INDEX_NAME = "uniq_entities_bank_lower_name"

# kb_entities 按生产结构建（含迁移补的 deleted_at/merged_into）。
# 先建出来再跑 schema.sql：里面的 CREATE TABLE IF NOT EXISTS 会跳过它，DO 守卫
# 因此能看到 deleted_at，从而真的执行 schema.sql 里那条唯一索引 DDL。
ENTITY_DDL = """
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

# 新链会查 alias 表；字段只要够它那条 JOIN 用（本测试里恒空）。
ALIAS_DDL = """
CREATE TABLE kb_entity_alias (
  bank_id VARCHAR(100) NOT NULL,
  entity_type VARCHAR(50) NOT NULL,
  alias_name VARCHAR(200) NOT NULL,
  entity_id UUID NOT NULL,
  source VARCHAR(30),
  created_at TIMESTAMPTZ DEFAULT NOW(),
  invalidated_at TIMESTAMPTZ,
  PRIMARY KEY (bank_id, entity_type, alias_name)
);
"""


class ConnDB:
    """把连接包成 engine 期待的 db 接口（execute 返回 list[dict]）。

    ``hide_exact_name_lookup=True`` 用来模拟并发窗口：两条链的「同名精确预查」
    一律返回空（此刻还看不到对方刚插进来的那一行），INSERT 才会真的撞索引。
    注意只隐藏精确名查询（``name = %s``），不隐藏撞索引后的 lower(name) 重查。
    """

    def __init__(self, conn, hide_exact_name_lookup=False):
        self.conn = conn
        self.hide_exact = hide_exact_name_lookup
        self.hidden = 0
        self.sqls = []

    def execute(self, sql, params=None):
        s = " ".join(sql.split())
        self.sqls.append((s, params))
        if (self.hide_exact
                and "AND name = %s AND deleted_at IS NULL" in s
                and "lower(name)" not in s):
            self.hidden += 1
            return []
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


class FakeStore:
    def get_audit(self, key):
        return None

    def write_audit(self, row):
        pass


class TxDB:
    """事务模式下的假库：只验证 INSERT 被 savepoint 包住、冲突后走重查。"""

    in_transaction = True

    def __init__(self):
        self.events = []
        self.queries = []

    @contextmanager
    def savepoint(self, name=None):
        self.events.append(("enter", name))
        try:
            yield
        except Exception:
            self.events.append(("rollback", name))
            raise
        else:
            self.events.append(("release", name))

    def execute(self, sql, params=None):
        s = " ".join(sql.split())
        self.queries.append(s)
        if "INSERT INTO kb_entities" in s:
            raise psycopg2.errors.UniqueViolation("duplicate key value")
        if "lower(name) = lower(%s)" in s:
            return [{"id": "E-EXIST", "entity_type": "tool"}]
        return []


def _engine(db):
    e = C.ConsolidationEngine.__new__(C.ConsolidationEngine)
    e._db = db
    e._embedding = FakeEmbedding()
    e._fold_ctx = None
    return e


def setUpModule():
    setup = psycopg2.connect(**DSN)
    setup.autocommit = True
    try:
        with setup.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS %s CASCADE" % SCHEMA)
            cur.execute("CREATE SCHEMA %s" % SCHEMA)
            cur.execute("SET search_path = %s, public" % SCHEMA)
            cur.execute(ENTITY_DDL)
            cur.execute(ALIAS_DDL)
            with open(os.path.join(ROOT, "queries", "schema.sql"), encoding="utf-8") as f:
                cur.execute(f.read())
    finally:
        setup.close()


def tearDownModule():
    setup = psycopg2.connect(**DSN)
    setup.autocommit = True
    try:
        with setup.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS %s CASCADE" % SCHEMA)
    finally:
        setup.close()


def _conn():
    """连到临时 schema；schema 不存在时直接报错，绝不回落到 public。

    临时 schema 若没建成，search_path 会静默退到 public —— 那样这些 DELETE /
    INSERT 会打在生产表上。所以连上先验 current_schema()，不对就立刻抛。
    """
    conn = psycopg2.connect(**dict(DSN, options="-csearch_path=%s,public" % SCHEMA))
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("SELECT current_schema()")
        got = cur.fetchone()[0]
    if got != SCHEMA:
        conn.close()
        raise RuntimeError(
            "临时 schema %r 未生效（current_schema=%r）；拒绝在别的 schema 上跑测试"
            % (SCHEMA, got))
    return conn


class TestUniqueIndexDDL(unittest.TestCase):
    """schema.sql 里那条部分唯一索引本身的语义。"""

    def test_schema_sql_created_partial_unique_index(self):
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT indexdef FROM pg_indexes "
                            "WHERE schemaname = %s AND indexname = %s",
                            (SCHEMA, INDEX_NAME))
                rows = cur.fetchall()
        finally:
            conn.close()
        self.assertEqual(len(rows), 1, "schema.sql 没建出 %s" % INDEX_NAME)
        indexdef = rows[0][0]
        # PG 会把它渲染成 lower((name)::text)，所以只断言前缀与谓词
        self.assertIn("UNIQUE", indexdef.upper())
        self.assertIn("lower(", indexdef)
        self.assertIn("name", indexdef)
        self.assertIn("deleted_at IS NULL", indexdef)

    def test_duplicate_live_name_rejected_then_allowed_after_soft_delete(self):
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM kb_entities WHERE lower(name) = 'indextool'")
                cur.execute("INSERT INTO kb_entities (bank_id, name, entity_type) "
                            "VALUES ('default', 'IndexTool', 'tool')")
                # 只差大小写也算同名
                with self.assertRaises(psycopg2.errors.UniqueViolation):
                    cur.execute("INSERT INTO kb_entities (bank_id, name, entity_type) "
                                "VALUES ('default', 'indextool', 'tool')")
                # 软删后同名可以再建（墓碑不参与唯一）
                cur.execute("UPDATE kb_entities SET deleted_at = NOW() "
                            "WHERE lower(name) = 'indextool' AND deleted_at IS NULL")
                cur.execute("INSERT INTO kb_entities (bank_id, name, entity_type) "
                            "VALUES ('default', 'IndexTool', 'tool')")
                cur.execute("SELECT count(*) FILTER (WHERE deleted_at IS NULL), count(*) "
                            "FROM kb_entities WHERE lower(name) = 'indextool'")
                alive, total = cur.fetchone()
        finally:
            conn.close()
        self.assertEqual(alive, 1, "未删同名必须只剩一条")
        self.assertEqual(total, 2, "软删的墓碑应保留")


class TestConcurrentInsertReuse(unittest.TestCase):
    """并发窗口：预查为空 → INSERT 撞索引 → 重查复用，不抛异常、不建重复。"""

    def _seed(self, conn, name, entity_type):
        """造「对方刚插进去的那一行」；只删本用例自己的同名数据。"""
        with conn.cursor() as cur:
            cur.execute("DELETE FROM kb_entities WHERE lower(name) = lower(%s)", (name,))
            cur.execute("INSERT INTO kb_entities (bank_id, name, entity_type) "
                        "VALUES ('default', %s, %s) RETURNING id",
                        (name, entity_type))
            return str(cur.fetchone()[0])

    def _alive_count(self, conn, name):
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM kb_entities "
                        "WHERE lower(name) = lower(%s) AND deleted_at IS NULL", (name,))
            return cur.fetchone()[0]

    def test_legacy_reuses_row_created_in_race_window(self):
        conn = _conn()
        try:
            name = "RaceLegacy"
            existing = self._seed(conn, name, "tool")
            db = ConnDB(conn, hide_exact_name_lookup=True)
            name_to_id = {}
            eid = _engine(db)._resolve_entity_legacy(name, "tool", "", {}, name_to_id)
            self.assertEqual(db.hidden, 1, "预查必须真的被隐藏过一次，否则没走到并发分支")
            self.assertEqual(eid, existing, "撞索引后必须返回已存在那条的 id")
            self.assertEqual(name_to_id.get(name), existing, "legacy 必须同时写缓存")
            self.assertEqual(self._alive_count(conn, name), 1)
            self.assertTrue(any("lower(name) = lower(%s)" in s for s, _ in db.sqls),
                            "撞索引后必须按名字大小写不敏感重查")
        finally:
            conn.close()

    def test_new_chain_reuses_row_created_in_race_window(self):
        conn = _conn()
        try:
            name = "RaceNew"
            existing = self._seed(conn, name, "service")
            db = ConnDB(conn, hide_exact_name_lookup=True)
            ctx = C._FoldContext(mode="active", version=1, exec_id=str(uuid.uuid4()),
                                 store=FakeStore())
            e = _engine(db)
            e._fold_ctx = ctx
            name_to_id = {}
            res = e._resolve_entity_new(name, "tool", "", {name: [0.01] * 768},
                                        name_to_id, dry=False)
            self.assertEqual(db.hidden, 1, "预查必须真的被隐藏过一次")
            self.assertEqual(res["entity_id"], existing, "撞索引后必须复用已存在实体")
            self.assertEqual(res["action"], C.ConsolidationEngine._ACTION_REUSED)
            self.assertEqual(res["hit_layer"], "canonical")
            self.assertEqual(res["type_hit"], "service", "type_hit 必须是库里真实类型")
            self.assertEqual(ctx.entity_by_key.get((name, "tool")), existing,
                             "新链必须调 _fold_remember 登记批内缓存")
            self.assertEqual(name_to_id.get(name), existing)
            self.assertEqual(self._alive_count(conn, name), 1)
        finally:
            conn.close()

    def test_transaction_mode_wraps_insert_in_savepoint(self):
        db = TxDB()
        eid = _engine(db)._resolve_entity_legacy("TxDup", "tool", "", {}, {})
        self.assertEqual(eid, "E-EXIST")
        self.assertIn(("enter", "uniq_entity_name"), db.events)
        self.assertIn(("rollback", "uniq_entity_name"), db.events,
                      "事务内撞索引必须回滚到保存点，外层事务才不会 aborted")
        self.assertTrue(any("lower(name) = lower(%s)" in q for q in db.queries))


if __name__ == "__main__":
    unittest.main(verbosity=2)
