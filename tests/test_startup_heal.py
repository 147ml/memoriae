# -*- coding: utf-8 -*-
"""启动自愈测试：只在「锁是上个进程留下的」时才清。

三种情况必须分清：
  1. 锁在、started_at 早于本进程启动 → 遗留，清
  2. 锁在、started_at 在本次启动之后 → 本进程持的，不动
  3. 没锁 → 不动作
"""
import os
import sys
import unittest

import psycopg2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from db import MemoriaeDB  # noqa: E402

SCHEMA = "tmp_heal_test"
from config import get_dsn_dict  # noqa: E402

BASE = get_dsn_dict()


def dsn_for(schema=None):
    """MemoriaeDB 要的是连接串（不是 dict）。"""
    parts = ["%s=%s" % (k, v) for k, v in BASE.items()]
    if schema:
        parts.append("options='-csearch_path=%s,public'" % schema)
    return " ".join(parts)


class TestStartupHeal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        conn = psycopg2.connect(**BASE)
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS %s CASCADE" % SCHEMA)
            cur.execute("CREATE SCHEMA %s" % SCHEMA)
            cur.execute("SET search_path = %s" % SCHEMA)
            cur.execute("""CREATE TABLE kb_batch_state (
                id INTEGER PRIMARY KEY DEFAULT 1,
                turn_count INTEGER DEFAULT 0,
                last_batch_time TIMESTAMPTZ DEFAULT NOW(),
                processing BOOLEAN DEFAULT FALSE,
                started_at TIMESTAMPTZ,
                batch_no INTEGER,
                CONSTRAINT single_row CHECK (id = 1))""")
            cur.execute("INSERT INTO kb_batch_state (id) VALUES (1)")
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

    def _set_state(self, processing, started_sql):
        """started_sql 是 SQL 表达式（NOW()、NOW() - INTERVAL ...），测试里可控。"""
        conn = psycopg2.connect(**BASE)
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("SET search_path = %s" % SCHEMA)
            cur.execute(
                "UPDATE kb_batch_state SET processing = %s, started_at = %s WHERE id = 1"
                % ("TRUE" if processing else "FALSE", started_sql))
        conn.close()

    def _read(self):
        conn = psycopg2.connect(**BASE)
        with conn.cursor() as cur:
            cur.execute("SET search_path = %s" % SCHEMA)
            cur.execute("SELECT processing, started_at FROM kb_batch_state WHERE id=1")
            row = cur.fetchone()
        conn.close()
        return row

    def test_clears_lock_from_previous_process(self):
        """上个进程的锁（1 小时前）→ 必须清掉。"""
        self._set_state(True, "NOW() - INTERVAL '1 hour'")
        db = self._db()
        try:
            cleared = db.clear_stale_lock_from_previous_process()
        finally:
            db.close()
        self.assertTrue(cleared, "应识别为遗留锁并清理")
        self.assertFalse(self._read()[0], "processing 应被置为 FALSE")

    def test_keeps_lock_held_by_this_process(self):
        """本进程启动之后才开始的锁 → 不能动。"""
        self._set_state(True, "NOW()")
        db = self._db()
        try:
            cleared = db.clear_stale_lock_from_previous_process()
        finally:
            db.close()
        self.assertFalse(cleared, "本进程持的锁不该被清")
        self.assertTrue(self._read()[0], "processing 应保持 TRUE")

    def test_noop_when_idle(self):
        self._set_state(False, "NOW() - INTERVAL '1 hour'")
        db = self._db()
        try:
            cleared = db.clear_stale_lock_from_previous_process()
        finally:
            db.close()
        self.assertFalse(cleared)


if __name__ == "__main__":
    unittest.main(verbosity=2)
