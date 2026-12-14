# -*- coding: utf-8 -*-
"""三项可靠性改造的离线测试（不调真实 LLM、不连数据库、不实际发告警）。

覆盖：
  1. 整理 unsure 非空 → 一个 action 都不执行、库零写入、抛 ConsolidationUnsure
  2. unsure 为空 → 行为与改造前一致（照常执行 actions）
  3. 旧的「单实体类型拿不准」（带 name 的条目）不被误判成整批不写
  4. 同一批 turns 连续 3 次 unsure → 第 3 次改为标记 processed
  5. 积压告警：1500 档只告警一次、回落重置、再涨再告警；失败不影响流程
"""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import consolidation as C  # noqa: E402
import memoriae as M  # noqa: E402


class FakeEmbedding:
    def embed(self, texts):
        return [[0.1] * 8 for _ in texts]

    def embed_one(self, text):
        return [0.1] * 8


class StubDB:
    """只记 SQL，不返回数据。"""

    def __init__(self):
        self.sqls = []

    def execute(self, sql, params=None):
        self.sqls.append((" ".join(sql.split()), params))
        return []


def make_consolidation(db=None):
    db = db or StubDB()
    eng = C.ConsolidationEngine(db, FakeEmbedding(), None, "fake-model",
                                SimpleNamespace())
    return eng, db


class TestConsolidationUnsure(unittest.TestCase):
    def test_batch_unsure_writes_nothing_and_raises(self):
        eng, db = make_consolidation()
        payload = {"actions": [{"type": "create", "text": "会被丢弃"}],
                   "unsure": ["两条事实互相矛盾，看不出该新建还是该改已有观察"]}
        executed = []
        with patch.object(eng, "_llm_consolidate", return_value=payload), \
             patch.object(eng, "_execute_actions",
                          side_effect=lambda *a, **k: executed.append(a) or 0):
            with self.assertRaises(C.ConsolidationUnsure) as ctx:
                eng.run([{"t": "事实 A", "f": "user"}])   # 无向量 → 召回也不查库
        self.assertIn("互相矛盾", str(ctx.exception))
        self.assertEqual(executed, [], "_execute_actions 不该被调用")
        writes = [s for s, _ in db.sqls
                  if s.split()[0].upper() in ("INSERT", "UPDATE", "DELETE")]
        self.assertEqual(writes, [], f"库零写入被破坏，实际执行了：{writes}")

    def test_batch_unsure_as_string_single(self):
        """unsure 直接给字符串（不是数组）也算批级。"""
        batch, items = C._split_unsure("整批没法判断")
        self.assertEqual(batch, ["整批没法判断"])
        self.assertEqual(items, [])

    def test_empty_unsure_behaves_as_before(self):
        eng, db = make_consolidation()
        payload = {"actions": [{"type": "skip", "reason": "重复"}], "unsure": []}
        called = {}

        def fake_execute(actions, facts, observations):
            called["actions"] = actions
            return 1

        with patch.object(eng, "_llm_consolidate", return_value=payload), \
             patch.object(eng, "_fold_enter"), \
             patch.object(eng, "_fold_exit"), \
             patch.object(eng, "_execute_actions", side_effect=fake_execute):
            n = eng.run([{"t": "事实 A", "f": "user"}])
        self.assertEqual(n, 1)
        self.assertEqual(called["actions"]["actions"], payload["actions"])
        self.assertEqual(called["actions"]["_unsure"], [])

    def test_legacy_entity_unsure_not_treated_as_batch(self):
        """老写法 {name,reason}（单实体类型拿不准）仍走挂起分支，不整批不写。"""
        eng, db = make_consolidation()
        payload = {"actions": [{"type": "skip"}],
                   "unsure": [{"name": "Alpha", "reason": "判不出类型"}]}
        called = {}

        def fake_execute(actions, facts, observations):
            called["unsure"] = actions.get("_unsure")
            return 0

        with patch.object(eng, "_llm_consolidate", return_value=payload), \
             patch.object(eng, "_fold_enter"), \
             patch.object(eng, "_fold_exit"), \
             patch.object(eng, "_execute_actions", side_effect=fake_execute):
            eng.run([{"t": "事实 A", "f": "user"}])
        self.assertEqual(called["unsure"], payload["unsure"])


# ── batch_process 的 3 次兜底 ────────────────────────────────────────

class BatchFakeDB:
    """够 batch_process 跑完一轮的最小假库。"""

    def __init__(self, turn_ids, pending_override=None):
        self.turns = [{"id": i, "user_content": f"u{i}", "assistant_content": f"a{i}",
                       "processed": False} for i in turn_ids]
        self.pending_override = pending_override
        self.batch_no = 0
        self.sqls = []

    def pending(self):
        if self.pending_override is not None:
            return self.pending_override
        return sum(1 for t in self.turns if not t["processed"])

    def execute(self, sql, params=None):
        s = " ".join(sql.split())
        self.sqls.append((s, params))
        if "FROM kb_fold_unresolved" in s:
            return []
        if "started_at <" in s:
            return []
        if s.startswith("UPDATE kb_batch_state SET processing = TRUE"):
            return [{"id": 1}]
        if "SET batch_no" in s:
            self.batch_no += 1
            return [{"batch_no": self.batch_no}]
        if "AS oldest" in s:
            return [{"cnt": self.pending(), "oldest": None}]
        if "FROM memoriae_session_turns WHERE processed = FALSE ORDER BY id" in s:
            return [dict(t) for t in self.turns if not t["processed"]][:20]
        if s.startswith("UPDATE memoriae_session_turns SET processed = TRUE"):
            for t in self.turns:
                if t["id"] == params[0]:
                    t["processed"] = True
            return []
        return []


class FakeExtractor:
    def batch_extract(self, turns):
        return [{"t": f"事实{len(turns)}条", "f": "user"}]


class UnsureConsolidation:
    def run(self, facts):
        raise C.ConsolidationUnsure(["拿不准：原文含义没法确定"])


class OkConsolidation:
    def __init__(self):
        self.calls = 0

    def run(self, facts):
        self.calls += 1
        return 1


def make_engine(db, consolidation):
    eng = M.MemoriaeEngine(db, SimpleNamespace(), FakeEmbedding(), None)
    eng.init_extractor(FakeExtractor())
    eng.init_consolidation(consolidation)
    return eng


class TestUnsureStrikes(unittest.TestCase):
    def test_three_strikes_then_marked_processed(self):
        db = BatchFakeDB([1, 2, 3])
        eng = make_engine(db, UnsureConsolidation())
        alerts = []
        with patch.object(M, "send_alert", side_effect=lambda text, cmd="": alerts.append(text)):
            first = eng.batch_process()
            self.assertFalse(any(t["processed"] for t in db.turns), "第 1 次不该标 processed")
            second = eng.batch_process()
            self.assertFalse(any(t["processed"] for t in db.turns), "第 2 次不该标 processed")
            third = eng.batch_process()
        self.assertEqual((first, second, third), (0, 0, 3))
        self.assertTrue(all(t["processed"] for t in db.turns), "第 3 次必须改标 processed")
        self.assertEqual(len(alerts), 3, f"应告警 3 次，实际 {len(alerts)}")
        self.assertIn("第 1/3 次", alerts[0])
        self.assertIn("第 3/3 次", alerts[2])
        self.assertIn("超限", alerts[2])
        self.assertIn("批次号", alerts[0])
        self.assertIn("拿不准：原文含义没法确定", alerts[0])

    def test_success_resets_strike_counter(self):
        db = BatchFakeDB([1, 2])
        ok = OkConsolidation()
        eng = make_engine(db, ok)
        with patch.object(M, "send_alert", side_effect=lambda text, cmd="": None):
            eng.batch_process()
        self.assertEqual(eng._unsure_strikes, {})
        self.assertTrue(all(t["processed"] for t in db.turns))


class TestBacklogAlert(unittest.TestCase):
    def test_tier_alerts_once_and_resets(self):
        db = BatchFakeDB([1], pending_override=1600)
        eng = make_engine(db, OkConsolidation())
        alerts = []
        with patch.object(M, "send_alert", side_effect=lambda text, cmd="": alerts.append(text)):
            eng._check_backlog(7)
            eng._check_backlog(7)          # 同一档位 → 不再告警
            self.assertEqual(len(alerts), 1)
            self.assertIn("1600", alerts[0])
            self.assertIn("#7", alerts[0])

            db.pending_override = 100      # 回落 → 重置
            eng._check_backlog(7)
            db.pending_override = 3100     # 再涨 → 新档位
            eng._check_backlog(7)
        self.assertEqual(len(alerts), 2)
        self.assertIn("3100", alerts[1])

    def test_alert_failure_does_not_raise(self):
        db = BatchFakeDB([1], pending_override=2000)
        eng = make_engine(db, OkConsolidation())
        with patch.object(M, "send_alert", side_effect=RuntimeError("no alert")):
            eng._check_backlog(1)          # 不许抛出
        self.assertEqual(eng._backlog_alerted, 1500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
