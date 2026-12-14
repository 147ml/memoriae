# -*- coding: utf-8 -*-
"""db.savepoint / transaction 的真库测试（临时 schema）。

覆盖：
  1. 在事务外调用 savepoint 必须拒绝
  2. savepoint 内正常 → 改动随外层提交
  3. savepoint 内异常 → 只回滚本段，外层还能继续写，异常照常外抛
  4. 吞掉语句错误后提交 → 必须被 aborted 状态断言拦住（不能静默丢整批）
  5. savepoint 名字非法 → ValueError
"""
import os
import sys
import unittest

import psycopg2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from db import MemoriaeDB  # noqa: E402

SCHEMA = "tmp_sp_test"
from config import get_dsn_dict  # noqa: E402

BASE = get_dsn_dict()


def dsn_for(schema=None):
    parts = ["%s=%s" % (k, v) for k, v in BASE.items()]
    if schema:
        parts.append("options='-csearch_path=%s,public'" % schema)
    return " ".join(parts)


class TestSavepoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        conn = psycopg2.connect(**BASE)
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS %s CASCADE" % SCHEMA)
            cur.execute("CREATE SCHEMA %s" % SCHEMA)
            cur.execute("SET search_path = %s" % SCHEMA)
            cur.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v INT)")
        conn.close()

    @classmethod
    def tearDownClass(cls):
        conn = psycopg2.connect(**BASE)
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS %s CASCADE" % SCHEMA)
        conn.close()

    def _db(self):
        return MemoriaeDB(dsn_for(SCHEMA), minconn=1, maxconn=2)

    def _reset(self):
        db = self._db()
        try:
            db.execute("TRUNCATE kv")
        finally:
            db.close()

    def _keys(self):
        db = self._db()
        try:
            rows = db.execute("SELECT k FROM kv ORDER BY k")
            return [r["k"] for r in rows]
        finally:
            db.close()

    def test_savepoint_outside_transaction_rejected(self):
        db = self._db()
        try:
            with self.assertRaises(RuntimeError):
                with db.savepoint():
                    pass
        finally:
            db.close()

    def test_savepoint_commit_path(self):
        self._reset()
        db = self._db()
        try:
            with db.transaction():
                db.execute("INSERT INTO kv VALUES ('a', 1)")
                with db.savepoint():
                    db.execute("INSERT INTO kv VALUES ('b', 2)")
        finally:
            db.close()
        self.assertEqual(self._keys(), ["a", "b"])

    def test_savepoint_rollback_only_inner(self):
        self._reset()
        db = self._db()
        try:
            with db.transaction():
                db.execute("INSERT INTO kv VALUES ('a', 1)")
                with self.assertRaises(ValueError):
                    with db.savepoint():
                        db.execute("INSERT INTO kv VALUES ('b', 2)")
                        raise ValueError("boom")
                # 事务没被打断，还能继续写
                db.execute("INSERT INTO kv VALUES ('c', 3)")
        finally:
            db.close()
        self.assertEqual(self._keys(), ["a", "c"], "b 应被回滚，a/c 应提交")

    def test_swallowed_error_blocks_commit(self):
        """吞掉语句错误后事务已 aborted，提交必须被拦住而不是静默回滚。"""
        self._reset()
        db = self._db()
        try:
            with self.assertRaises(RuntimeError) as ctx:
                with db.transaction():
                    db.execute("INSERT INTO kv VALUES ('x', 1)")
                    try:
                        db.execute("INSERT INTO kv VALUES ('x', 1)")  # 唯一冲突
                    except Exception:
                        pass
            self.assertIn("aborted", str(ctx.exception))
        finally:
            db.close()
        self.assertEqual(self._keys(), [], "整批应回滚")

    def test_illegal_savepoint_name(self):
        db = self._db()
        try:
            with db.transaction():
                with self.assertRaises(ValueError):
                    with db.savepoint("bad name; drop"):
                        pass
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
