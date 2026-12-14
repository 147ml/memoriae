# -*- coding: utf-8 -*-
"""cleanup 流水线的真库集成测试（临时 schema，不碰生产）。

造三个仅大小写不同的实体 + 关系 + 观察，跑一次合并，验证：
  存活实体唯一 / 关系不丢且不重复 / 自环被删 / observation 与 insight 的
  entity_ids 已重写 / 被并实体软删且 merged_into 指向存活者 /
  merge_log 与 backup manifest 各按分量落一行 / alias 表记下原名
"""
import os
import shutil
import sys
import tempfile
import unittest

import psycopg2
import psycopg2.extras

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import cleanup as CL  # noqa: E402

SCHEMA = "tmp_cleanup_test"

BASE_DDL = """
CREATE TABLE kb_banks (
  id VARCHAR(100) PRIMARY KEY, name VARCHAR(200), mission TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW()
);
INSERT INTO kb_banks (id, name) VALUES ('default','测试');

CREATE TABLE kb_entities (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  bank_id VARCHAR(100), name VARCHAR(200) NOT NULL, entity_type VARCHAR(50),
  aliases TEXT[], metadata JSONB, embedding vector(768),
  created_at TIMESTAMPTZ DEFAULT NOW(), updated_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE TABLE kb_relations (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  bank_id VARCHAR(100),
  source_id UUID REFERENCES kb_entities(id),
  target_id UUID REFERENCES kb_entities(id),
  relation_type VARCHAR(50), metadata JSONB,
  valid_from TIMESTAMPTZ, valid_until TIMESTAMPTZ,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  UNIQUE (source_id, target_id, relation_type)
);
CREATE TABLE kb_observations (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  bank_id VARCHAR(100), content TEXT, evidence JSONB, proof_count INT,
  freshness VARCHAR(50), evolution JSONB, embedding vector(768),
  created_at TIMESTAMPTZ DEFAULT NOW(), updated_at TIMESTAMPTZ DEFAULT NOW(),
  entity_ids UUID[], seq BIGINT
);
CREATE TABLE kb_insights (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  bank_id VARCHAR(100), content TEXT, embedding vector(768),
  source_obs_ids UUID[], entity_ids UUID[], proof_count INT, evolution JSONB,
  created_at TIMESTAMPTZ DEFAULT NOW(), updated_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE TABLE kb_batch_state (
  id INTEGER PRIMARY KEY DEFAULT 1, turn_count INTEGER DEFAULT 0,
  last_batch_time TIMESTAMPTZ DEFAULT NOW(), processing BOOLEAN DEFAULT FALSE,
  started_at TIMESTAMPTZ, batch_no INTEGER,
  CONSTRAINT single_row CHECK (id = 1)
);
INSERT INTO kb_batch_state (id) VALUES (1);
"""


class TestCleanup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp(prefix="fold_cleanup_")
        cls._orig_dsn = CL.DSN
        cls._orig_backup = CL.BACKUP_DIR
        CL.BACKUP_DIR = cls.tmpdir

        setup = psycopg2.connect(**cls._orig_dsn)
        setup.autocommit = True
        with setup.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS %s CASCADE" % SCHEMA)
            cur.execute("CREATE SCHEMA %s" % SCHEMA)
        setup.close()

        cls.dsn = dict(cls._orig_dsn)
        cls.dsn["options"] = "-csearch_path=%s,public" % SCHEMA
        CL.DSN = cls.dsn

        conn = psycopg2.connect(**cls.dsn)
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute(BASE_DDL)
            cur.execute(open(os.path.join(ROOT, "queries", "schema_fold.sql"),
                             encoding="utf-8").read())
            cur.execute(open(os.path.join(ROOT, "queries", "migrate_fold.sql"),
                             encoding="utf-8").read())

            # 三个仅大小写不同的实体 + 一个无关实体
            ids = {}
            for nm in ("Acme", "acme", "ACME", "Beta"):
                cur.execute(
                    "INSERT INTO kb_entities (bank_id,name,entity_type,embedding) "
                    "VALUES ('default',%s,'tool',%s::vector) RETURNING id",
                    (nm, [0.01] * 768))
                ids[nm] = str(cur.fetchone()[0])
            # 关系：acme -> Beta（合并后应转到 survivor）
            cur.execute("INSERT INTO kb_relations (bank_id,source_id,target_id,relation_type) "
                        "VALUES ('default',%s,%s,'uses')",
                        (ids["acme"], ids["Beta"]))
            # 观察：同时引用两个变体（合并后应去重成一个 id）
            cur.execute("INSERT INTO kb_observations (bank_id,content,entity_ids) "
                        "VALUES ('default','obs',%s::uuid[])",
                        ([ids["Acme"], ids["acme"]],))
            # insight 也引用
            cur.execute("INSERT INTO kb_insights (bank_id,content,entity_ids) "
                        "VALUES ('default','ins',%s::uuid[])", ([ids["acme"]],))
        conn.commit()
        conn.close()
        cls.ids = ids

    @classmethod
    def tearDownClass(cls):
        CL.DSN = cls._orig_dsn
        CL.BACKUP_DIR = cls._orig_backup
        conn = psycopg2.connect(**cls._orig_dsn)
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS %s CASCADE" % SCHEMA)
        conn.close()
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _conn(self):
        conn = psycopg2.connect(**self.dsn)
        conn.autocommit = False
        return conn

    def test_01_dry_run_changes_nothing(self):
        before = self._count_alive()
        rc = CL.run(execute=False)
        self.assertEqual(rc, 0)
        self.assertEqual(self._count_alive(), before, "dry-run 不许改数据")

    def test_02_execute_merges(self):
        rc = CL.run(execute=True)
        self.assertEqual(rc, 0)

        conn = self._conn()
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        # 存活实体只剩 Acme 组里的一个 + Beta
        cur.execute("SELECT id,name FROM kb_entities WHERE deleted_at IS NULL ORDER BY name")
        alive = cur.fetchall()
        self.assertEqual(len(alive), 2, "应只剩 2 个存活实体，实际 %s" % [r["name"] for r in alive])
        survivor = str([r["id"] for r in alive if r["name"].lower() == "acme"][0])
        self.assertEqual(str(survivor), str(alive[0]["id"]))

        # 被并的两个：软删 + merged_into 指向 survivor
        cur.execute("""SELECT id, merged_into FROM kb_entities
                       WHERE deleted_at IS NOT NULL""")
        dead = cur.fetchall()
        self.assertEqual(len(dead), 2, "应有两个被并实体")
        for r in dead:
            self.assertEqual(str(r["merged_into"]), str(survivor))

        # 关系：不丢、不重复、无自环
        cur.execute("SELECT source_id,target_id,relation_type FROM kb_relations")
        rels = cur.fetchall()
        self.assertTrue(rels, "关系不该丢")
        for r in rels:
            self.assertNotEqual(r["source_id"], r["target_id"], "不该有自环")

        # observation 的 entity_ids：两个变体塌成一个
        cur.execute("SELECT entity_ids FROM kb_observations")
        obs_ids = cur.fetchall()[0]["entity_ids"]
        self.assertEqual(len(obs_ids), len(set(obs_ids)), "observation 里不该有重复 id")
        self.assertIn(survivor, [str(x) for x in obs_ids])

        # insight 同步重写
        cur.execute("SELECT entity_ids FROM kb_insights")
        ins_ids = [str(x) for x in cur.fetchall()[0]["entity_ids"]]
        self.assertIn(str(survivor), ins_ids)
        merged_ids = {self.ids["Acme"], self.ids["ACME"]}
        self.assertTrue(merged_ids.isdisjoint(set(ins_ids)),
                        "insight 不该再引用被并实体，实际 %s" % ins_ids)

        # merge_log / backup / alias
        cur.execute("SELECT count(*) AS n FROM kb_fold_merge_log")
        self.assertEqual(cur.fetchone()["n"], 2, "两个被并实体应有两条 merge_log")
        cur.execute("SELECT count(*) AS n FROM kb_fold_backup")
        self.assertEqual(cur.fetchone()["n"], 2, "每次合并一份 backup（2 个被并实体）")
        cur.execute("SELECT alias_name FROM kb_entity_alias WHERE invalidated_at IS NULL")
        names = {r["alias_name"] for r in cur.fetchall()}
        # survivor 自身的名字不需要记 alias；被并的两个名字必须都能查到
        self.assertIn("Acme", names)
        self.assertIn("ACME", names)

        conn.close()

    def test_03_rerun_is_noop(self):
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM kb_entities WHERE deleted_at IS NULL")
            alive_before = cur.fetchone()[0]
        conn.close()
        CL.run(execute=True)
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM kb_entities WHERE deleted_at IS NULL")
            self.assertEqual(cur.fetchone()[0], alive_before, "重跑不该再合并")
        conn.close()

    def _count_alive(self):
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM kb_entities WHERE deleted_at IS NULL")
            n = cur.fetchone()[0]
        conn.close()
        return n


if __name__ == "__main__":
    unittest.main(verbosity=2)
