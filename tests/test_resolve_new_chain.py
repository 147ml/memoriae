# -*- coding: utf-8 -*-
"""新链（_resolve_entity_new）的确定性问题回归测试。

覆盖本轮修的四处：
  1. normalized_type 把 "?" / unknown / n/a / 空 归一到 other
  2. 同名跨类型 → 复用并保留库里类型（不再 conflict_type 丢实体）
  3. 审计 type_hit 记实际命中实体的类型（拿不到才留空）
  4. use_id / 别名命中软删实体时跟随一次 merged_into；别名查询按
     「本次类型 > 未失效 > 存活 > id」确定化

全部是纯内存 FakeDB，不碰数据库。
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import consolidation as C  # noqa: E402
from fold import normalized_type  # noqa: E402


def _norm(t):
    return (t or "").strip().lower() or "other"


class FakeDB:
    """按 SQL 特征分派的假库，必要时自己实现被测 SQL 的排序语义。

    entities / aliases 是本测试造的数据；排序用的规则与 SQL 里的 ORDER BY
    一一对应（同类型优先 → 存活优先 → entity_id），保证「拿到 rows[0]」
    这层 Python 逻辑测的是真语义，而不是假库的偶然顺序。
    """

    def __init__(self, entities=None, aliases=None):
        self.entities = list(entities or [])
        self.aliases = list(aliases or [])
        self.sqls = []
        self.unresolved = []
        self.created = []

    # ── 工具 ────────────────────────────────────────────────────
    def _by_id(self, eid):
        for e in self.entities:
            if str(e["id"]) == str(eid):
                return e
        return None

    def _proj(self, e, keys):
        return {k: e.get(k) for k in keys}

    def execute(self, sql, params=None):
        s = " ".join(sql.split())
        self.sqls.append((s, params))
        p = list(params or [])

        # 同名冲突信号的去重查询 / 写入
        if "SELECT 1 FROM kb_fold_unresolved" in s:
            return []
        if "INSERT INTO kb_fold_unresolved" in s:
            self.unresolved.append(p)
            return []

        # 新建实体
        if "INSERT INTO kb_entities" in s:
            eid = "NEW-%d" % (len(self.created) + 1)
            self.created.append({"id": eid, "name": p[0], "entity_type": p[1]})
            self.entities.append({"id": eid, "name": p[0],
                                  "entity_type": p[1],
                                  "deleted_at": None, "merged_into": None})
            return [{"id": eid}]

        # 别名（名字级查询，带 JOIN + ORDER BY）
        if "FROM kb_entity_alias a" in s:
            alias_name, want_type = p[0], p[1]
            cands = [a for a in self.aliases if a["alias_name"] == alias_name]
            rows = []
            for a in cands:
                e = self._by_id(a["entity_id"])
                if e is None:
                    continue
                if e.get("deleted_at") and not e.get("merged_into"):
                    continue  # SQL: (e.deleted_at IS NULL OR e.merged_into IS NOT NULL)
                rows.append({"entity_id": a["entity_id"],
                             "entity_type": e.get("entity_type"),
                             "deleted_at": e.get("deleted_at"),
                             "merged_into": e.get("merged_into"),
                             "_id": a["id"]})
            rows.sort(key=lambda r: (0 if _norm(r["entity_type"]) == _norm(want_type) else 1,
                                     0 if r["deleted_at"] is None else 1,
                                     str(r["entity_id"])))
            return [{k: v for k, v in r.items() if k != "_id"} for r in rows[:1]]

        # use_id 直查
        if "WHERE id::text = %s" in s:
            e = self._by_id(p[0])
            return [self._proj(e, ("id", "name", "entity_type", "deleted_at", "merged_into"))] if e else []

        # _sync_entity_type 的库内类型读取。这里按「查不到行」响应：类型同步走
        # 「实体不存在就不写」的 no-op 分支，本测试断言的是复用不得改写库里类型，
        # 不需要在假库里模拟类型同步本身。
        if "SELECT entity_type FROM kb_entities" in s:
            return []

        # merged_into 跟随
        if "WHERE id = %s AND bank_id = 'default'" in s:
            e = self._by_id(p[0])
            return [self._proj(e, ("id", "name", "entity_type", "deleted_at"))] if e else []

        # 同名兜底（同类型优先）
        if "lower(btrim(coalesce(entity_type" in s:
            raw, want_type = p[0], p[1]
            hits = [e for e in self.entities
                    if e["name"] == raw and e.get("deleted_at") is None]
            hits.sort(key=lambda e: (0 if _norm(e.get("entity_type")) == _norm(want_type) else 1,
                                     str(e["id"])))
            return [self._proj(e, ("id", "entity_type")) for e in hits[:5]]

        # case_only（同类型下仅大小写不同）
        if "lower(name) = lower(%s)" in s:
            want_type, raw = p[0], p[1]
            hits = [e for e in self.entities
                    if e.get("entity_type") == want_type and e["name"].lower() == raw.lower()
                    and e.get("deleted_at") is None]
            return [self._proj(e, ("id", "name", "entity_type")) for e in hits[:5]]

        # fold_key 候选扫描（同类型全量）
        if "entity_type = %s AND deleted_at IS NULL" in s:
            want_type = p[0]
            return [self._proj(e, ("id", "name")) for e in self.entities
                    if e.get("entity_type") == want_type and e.get("deleted_at") is None]

        raise AssertionError("未预期的 SQL: %s" % s)


class FakeEmbedding:
    def embed(self, names):
        return [[0.01] * 8 for _ in names]

    def embed_one(self, name):
        return [0.01] * 8


class FakeStore:
    def __init__(self):
        self.audit_rows = []
        self.unresolved = []
        self.alias_rows = []

    def get_audit(self, key):
        return None

    def write_audit(self, row):
        self.audit_rows.append(row)

    def write_unresolved(self, **kw):
        self.unresolved.append(kw)

    def write_alias(self, **kw):
        self.alias_rows.append(kw)


def make_engine(db):
    e = C.ConsolidationEngine.__new__(C.ConsolidationEngine)
    e._db = db
    e._embedding = FakeEmbedding()
    store = FakeStore()
    e._fold_ctx = C._FoldContext(mode="active", version=1,
                                 exec_id="11111111-1111-1111-1111-111111111111",
                                 store=store)
    return e, store


class TestNormalizedTypePlaceholders(unittest.TestCase):
    def test_placeholders_collapse_to_other(self):
        for raw in ("", None, " ", "?", "??", "unknown", "Unknown", "n/a", "N/A", "  ?  "):
            self.assertEqual(normalized_type(raw), "other", repr(raw))

    def test_real_types_keep_value(self):
        self.assertEqual(normalized_type(" Tool "), "tool")
        self.assertEqual(normalized_type("Person"), "person")
        self.assertEqual(normalized_type("other"), "other")


class TestSameNameCrossType(unittest.TestCase):
    """② / ③：同名不再按类型卡死，且审计要记库里真类型。"""

    def test_cross_type_reuse_keeps_library_type(self):
        db = FakeDB(entities=[{"id": "E1", "name": "Alpha", "entity_type": "project",
                               "deleted_at": None, "merged_into": None}])
        e, store = make_engine(db)
        eid = e._resolve_entity("Alpha", "tool", "", {}, {})
        self.assertEqual(eid, "E1", "同名跨类型必须复用，不能返回空 id")
        row = store.audit_rows[0]
        self.assertEqual(row["action"], "reused")
        self.assertEqual(row["hit_layer"], "canonical")
        self.assertEqual(row["type_wanted"], "tool")
        self.assertEqual(row["type_hit"], "project", "type_hit 必须是库里的实际类型")
        self.assertFalse(any("UPDATE kb_entities" in s for s, _ in db.sqls),
                         "复用不得改写库里的类型")
        self.assertEqual(len(db.unresolved), 1, "同名跨类型要留一条人工裁决信号")

    def test_placeholder_type_not_lost(self):
        db = FakeDB(entities=[{"id": "E2", "name": "SPD", "entity_type": "device",
                               "deleted_at": None, "merged_into": None}])
        e, store = make_engine(db)
        eid = e._resolve_entity("SPD", "?", "", {}, {})
        self.assertEqual(eid, "E2", 'type="?" 的同名实体不能丢')
        row = store.audit_rows[0]
        self.assertEqual(row["type_wanted"], "other")
        self.assertEqual(row["type_hit"], "device")
        self.assertEqual(db.unresolved, [], "类型不可信时不该污染裁决队列")

    def test_same_type_reuse_type_hit_equals_wanted(self):
        db = FakeDB(entities=[{"id": "E3", "name": "Beta", "entity_type": "tool",
                               "deleted_at": None, "merged_into": None}])
        e, store = make_engine(db)
        self.assertEqual(e._resolve_entity("Beta", "tool", "", {}, {}), "E3")
        row = store.audit_rows[0]
        self.assertEqual((row["type_wanted"], row["type_hit"]), ("tool", "tool"))


class TestUseIdFollowsMerge(unittest.TestCase):
    """④：use_id 命中墓碑时跟一跳，跟完再校验存活。"""

    def test_follows_merged_into_once(self):
        db = FakeDB(entities=[
            {"id": "DEAD", "name": "Alpha", "entity_type": "tool",
             "deleted_at": "2026-01-01T00:00:00", "merged_into": "LIVE"},
            {"id": "LIVE", "name": "Alpha Pro", "entity_type": "tool",
             "deleted_at": None, "merged_into": None},
        ])
        e, store = make_engine(db)
        eid = e._resolve_entity("Alpha", "tool", "DEAD", {}, {})
        self.assertEqual(eid, "LIVE")
        row = store.audit_rows[0]
        self.assertEqual(row["hit_layer"], "use_id")
        self.assertEqual(row["action"], "reused")
        self.assertEqual(row["type_hit"], "tool")

    def test_followed_entity_still_deleted_is_conflict(self):
        db = FakeDB(entities=[
            {"id": "DEAD", "name": "Alpha", "entity_type": "tool",
             "deleted_at": "2026-01-01T00:00:00", "merged_into": "DEAD2"},
            {"id": "DEAD2", "name": "Alpha", "entity_type": "tool",
             "deleted_at": "2026-02-01T00:00:00", "merged_into": None},
        ])
        e, store = make_engine(db)
        eid = e._resolve_entity("Alpha", "tool", "DEAD", {}, {})
        self.assertEqual(eid, "")
        row = store.audit_rows[0]
        self.assertEqual(row["action"], "conflict_soft_deleted")
        self.assertEqual(row["type_hit"], "tool", "类型仍应记真值")
        self.assertEqual(len(store.unresolved), 1)

    def test_dead_without_merge_is_conflict_with_blank_type_hit(self):
        db = FakeDB(entities=[{"id": "DEAD", "name": "Ghost", "entity_type": None,
                               "deleted_at": "2026-01-01T00:00:00", "merged_into": None}])
        e, store = make_engine(db)
        self.assertEqual(e._resolve_entity("Ghost", "tool", "DEAD", {}, {}), "")
        # entity_type 为 NULL 归一成 other（不是空白），但绝不能是 type_wanted
        self.assertEqual(store.audit_rows[0]["type_hit"], "other")


class TestAliasDeterminism(unittest.TestCase):
    """⑤：别名同名跨类型按本次类型优先命中；指向墓碑时跟随 merged_into。"""

    def _db(self):
        return FakeDB(
            entities=[
                {"id": "A", "name": "Alpha", "entity_type": "tool",
                 "deleted_at": None, "merged_into": None},
                {"id": "B", "name": "Beta", "entity_type": "person",
                 "deleted_at": None, "merged_into": None},
            ],
            aliases=[
                {"id": 1, "entity_type": "tool", "alias_name": "别名X", "entity_id": "A"},
                {"id": 2, "entity_type": "person", "alias_name": "别名X", "entity_id": "B"},
            ],
        )

    def test_alias_prefers_matching_type(self):
        db = self._db()
        e, store = make_engine(db)
        self.assertEqual(e._resolve_entity("别名X", "person", "", {}, {}), "B")
        row = store.audit_rows[0]
        self.assertEqual((row["hit_layer"], row["type_hit"]), ("alias", "person"))

        db2 = self._db()
        e2, store2 = make_engine(db2)
        self.assertEqual(e2._resolve_entity("别名X", "tool", "", {}, {}), "A")
        self.assertEqual(store2.audit_rows[0]["type_hit"], "tool")

    def test_alias_query_is_deterministic(self):
        db = self._db()
        e, _ = make_engine(db)
        e._resolve_entity("别名X", "person", "", {}, {})
        sql = next(s for s, _ in db.sqls if "FROM kb_entity_alias a" in s)
        self.assertIn("ORDER BY", sql)
        self.assertIn("JOIN kb_entities", sql)
        self.assertIn("(e.deleted_at IS NULL OR e.merged_into IS NOT NULL)", sql)

    def test_alias_to_tombstone_follows_merged_into(self):
        db = FakeDB(
            entities=[
                {"id": "OLD", "name": "旧名", "entity_type": "tool",
                 "deleted_at": "2026-01-01T00:00:00", "merged_into": "NEW"},
                {"id": "NEW", "name": "新名", "entity_type": "tool",
                 "deleted_at": None, "merged_into": None},
            ],
            aliases=[{"id": 1, "entity_type": "tool", "alias_name": "旧名", "entity_id": "OLD"}],
        )
        e, store = make_engine(db)
        self.assertEqual(e._resolve_entity("旧名", "tool", "", {}, {}), "NEW")
        row = store.audit_rows[0]
        self.assertEqual(row["hit_layer"], "alias")
        self.assertEqual(row["type_hit"], "tool")


class TestCreateAudit(unittest.TestCase):
    def test_create_new_leaves_type_hit_blank(self):
        db = FakeDB()
        e, store = make_engine(db)
        eid = e._resolve_entity("全新实体", "tool", "", {"全新实体": [0.01] * 8}, {})
        self.assertTrue(eid)
        row = store.audit_rows[0]
        self.assertEqual(row["action"], "create_new")
        self.assertEqual(row["type_wanted"], "tool")
        self.assertEqual(row["type_hit"], "", "没有命中实体时留空，不能填 etype")
        self.assertEqual(db.created[0]["entity_type"], "tool")


if __name__ == "__main__":
    unittest.main(verbosity=2)
