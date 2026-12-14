# -*- coding: utf-8 -*-
"""guardable 通道测试：没裁决不合，有 allow_merge 才合，且保留钦定实体。"""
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

SCHEMA = "tmp_guard_test"

BASE_DDL = """
CREATE TABLE kb_banks (id VARCHAR(100) PRIMARY KEY, name VARCHAR(200),
  mission TEXT, created_at TIMESTAMPTZ DEFAULT NOW());
INSERT INTO kb_banks (id, name) VALUES ('default','t');
CREATE TABLE kb_entities (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(), bank_id VARCHAR(100),
  name VARCHAR(200) NOT NULL, entity_type VARCHAR(50), aliases TEXT[],
  metadata JSONB, embedding vector(768),
  created_at TIMESTAMPTZ DEFAULT NOW(), updated_at TIMESTAMPTZ DEFAULT NOW());
CREATE TABLE kb_relations (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(), bank_id VARCHAR(100),
  source_id UUID REFERENCES kb_entities(id), target_id UUID REFERENCES kb_entities(id),
  relation_type VARCHAR(50), metadata JSONB, valid_from TIMESTAMPTZ,
  valid_until TIMESTAMPTZ, created_at TIMESTAMPTZ DEFAULT NOW(),
  UNIQUE (source_id, target_id, relation_type));
CREATE TABLE kb_observations (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(), bank_id VARCHAR(100), content TEXT,
  evidence JSONB, proof_count INT, freshness VARCHAR(50), evolution JSONB,
  embedding vector(768), created_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW(), entity_ids UUID[], seq BIGINT);
CREATE TABLE kb_insights (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(), bank_id VARCHAR(100), content TEXT,
  embedding vector(768), source_obs_ids UUID[], entity_ids UUID[], proof_count INT,
  evolution JSONB, created_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW());
CREATE TABLE kb_batch_state (
  id INTEGER PRIMARY KEY DEFAULT 1, turn_count INTEGER DEFAULT 0,
  last_batch_time TIMESTAMPTZ DEFAULT NOW(), processing BOOLEAN DEFAULT FALSE,
  started_at TIMESTAMPTZ, batch_no INTEGER, CONSTRAINT single_row CHECK (id = 1));
INSERT INTO kb_batch_state (id) VALUES (1);
"""


class TestGuardable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp(prefix="guard_")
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
            ids = {}
            for nm in ("WPS云盘", "WPS 云盘"):
                cur.execute("INSERT INTO kb_entities (bank_id,name,entity_type,embedding) "
                            "VALUES ('default',%s,'tool',%s::vector) RETURNING id",
                            (nm, [0.01] * 768))
                ids[nm] = str(cur.fetchone()[0])
            # 给第一个实体加两条引用，让它成为引用最多的候选
            cur.execute("INSERT INTO kb_observations (bank_id,content,entity_ids) "
                        "VALUES ('default','o1',%s::uuid[])", ([ids["WPS云盘"]],))
            cur.execute("INSERT INTO kb_observations (bank_id,content,entity_ids) "
                        "VALUES ('default','o2',%s::uuid[])", ([ids["WPS云盘"]],))
            cur.execute("INSERT INTO kb_observations (bank_id,content,entity_ids) "
                        "VALUES ('default','o3',%s::uuid[])", ([ids["WPS 云盘"]],))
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
        c = psycopg2.connect(**self.dsn)
        c.autocommit = False
        return c

    def test_1_no_decision_no_merge(self):
        """guardable 组在没有裁决时绝不能被合并。"""
        CL.run(execute=True)
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM kb_entities WHERE deleted_at IS NULL")
            self.assertEqual(cur.fetchone()[0], 2, "未裁决的 guardable 组不该被合")
        conn.close()

    def test_2_allow_merge_then_merge(self):
        """写入 allow_merge 后应该合，且保留钦定的那个。"""
        approved = self.ids["WPS云盘"]          # 引用多
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute("""INSERT INTO kb_fold_decision
                (bank_id, entity_type, fold_key, fold_rule_version, verdict,
                 approved_entity_id, decided_by, status)
                VALUES ('default','tool','wps云盘',1,'allow_merge',%s,'test','resolved')""",
                (approved,))
        conn.commit()
        conn.close()

        CL.run(execute=True)

        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute("SELECT id,name FROM kb_entities WHERE deleted_at IS NULL")
            alive = cur.fetchall()
            self.assertEqual(len(alive), 1, "应只剩一个实体")
            self.assertEqual(str(alive[0][0]), approved, "应保留裁决指定的实体")
            cur.execute("""SELECT count(*) FROM kb_entities
                           WHERE deleted_at IS NOT NULL AND merged_into = %s""",
                        (approved,))
            self.assertEqual(cur.fetchone()[0], 1, "被并实体应指向钦定实体")
        conn.close()

    def test_3_stale_approved_skipped(self):
        """裁决指向的实体不在组内时必须跳过。

        注意 FK 保证 approved_entity_id 必然存在，所以「stale」的现实形态是
        「实体存在但在别的组里 / 已被软删」，不是「id 不存在」。
        """
        # 上一个测试已经把组合完了；这里再造一对 + 一条指向不存在实体的裁决
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute("INSERT INTO kb_entities (bank_id,name,entity_type,embedding) "
                        "VALUES ('default','Alpha 笔记','tool',%s::vector) RETURNING id",
                        ([0.01] * 768,))
            a = str(cur.fetchone()[0])
            cur.execute("INSERT INTO kb_entities (bank_id,name,entity_type,embedding) "
                        "VALUES ('default','Alpha笔记','tool',%s::vector) RETURNING id",
                        ([0.01] * 768,))
            b = str(cur.fetchone()[0])
            cur.execute("""INSERT INTO kb_fold_decision
                (bank_id, entity_type, fold_key, fold_rule_version, verdict,
                 approved_entity_id, decided_by, status)
                VALUES ('default','tool','alpha笔记',1,'allow_merge',%s,'test','resolved')""",
                (self.ids["WPS云盘"],))   # 存在、但不属于这个组 → FK 合法、语义 stale
        conn.commit()
        conn.close()

        CL.run(execute=True)

        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM kb_entities WHERE deleted_at IS NULL "
                        "AND name IN ('Alpha 笔记','Alpha笔记')")
            self.assertEqual(cur.fetchone()[0], 2, "stale 裁决应跳过，不该合并")
        conn.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
