# -*- coding: utf-8 -*-
"""队列暂停接口（memoriae_queue / queue_control）+ LLM 兜底/告警 的离线测试。"""
import json
import os
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llm as L  # noqa: E402
import memoriae as M  # noqa: E402


class FakePauseDB:
    """只认 kb_batch_state.paused 和 turns 计数的假 DB。"""

    def __init__(self, paused=False):
        self.ready = True
        self.paused = paused
        self.sqls = []

    def execute(self, sql, params=None):
        s = " ".join(sql.split())
        self.sqls.append(s)
        if "UPDATE kb_batch_state SET paused = TRUE" in s:
            self.paused = True
            return []
        if "UPDATE kb_batch_state SET paused = FALSE" in s:
            self.paused = False
            return []
        if "SELECT paused FROM kb_batch_state" in s:
            return [{"paused": self.paused}]
        if "RETURNING turn_count" in s:
            return [{"turn_count": 1}]
        if "COUNT(*) AS cnt" in s:
            return [{"cnt": 30}]
        return []


def make_engine(db):
    e = M.MemoriaeEngine.__new__(M.MemoriaeEngine)
    e._db = db
    e._extractor = object()
    e._batch_lock = threading.Lock()
    e._batch_thread = None
    return e


class TestQueuePause(unittest.TestCase):
    def test_queue_control_pause_resume_status(self):
        db = FakePauseDB(paused=False)
        e = make_engine(db)
        out = json.loads(e.queue_control("pause"))
        self.assertTrue(out["ok"])
        self.assertTrue(out["paused"])
        self.assertTrue(db.paused)
        out = json.loads(e.queue_control("status"))
        self.assertTrue(out["paused"])
        out = json.loads(e.queue_control("resume"))
        self.assertFalse(out["paused"])
        self.assertFalse(db.paused)

    def test_queue_control_bad_action(self):
        e = make_engine(FakePauseDB())
        out = json.loads(e.queue_control("foo"))
        self.assertFalse(out["ok"])

    def test_sync_turn_does_not_start_batch_when_paused(self):
        db = FakePauseDB(paused=True)
        e = make_engine(db)
        e.sync_turn("你好", "你好！")
        self.assertIsNone(e._batch_thread, "暂停时不该起批处理线程")
        self.assertTrue(any("SELECT paused FROM kb_batch_state" in s for s in db.sqls))

    def test_batch_process_skips_when_paused(self):
        db = FakePauseDB(paused=True)
        e = make_engine(db)
        self.assertEqual(e.batch_process(), 0)
        self.assertFalse(any("SELECT id, user_content FROM memoriae_session_turns" in s
                             for s in db.sqls), "暂停时不该取待处理 turns")


class TestLLMFallback(unittest.TestCase):
    def setUp(self):
        L._alert_last.clear()

    def _specs(self):
        primary = L.ProviderSpec(name="primary", base_url="http://x/v1", api_key="k")
        fb = L.ProviderSpec(name="fb", base_url="http://y/v1", api_key="k")
        primary.fallback = fb
        primary.fallback_model = "fb-model"
        return primary, fb

    def test_switch_to_fallback_and_alert(self):
        primary, fb = self._specs()
        calls = []

        def fake_once(spec, model, messages, **kw):
            calls.append((spec.name, model))
            if spec.name == "primary":
                raise L.LLMTimeout("timed out", provider=spec.name, model=model)
            return L.Reply(content="兜底正文")

        alerts = []
        with patch.object(L, "_once", side_effect=fake_once), \
             patch("notify.send_alert", side_effect=lambda text, cmd="": alerts.append(text)):
            reply = L.chat(primary, "pm", [{"role": "user", "content": "hi"}], retries=1)
        self.assertEqual(reply.content, "兜底正文")
        self.assertEqual(calls, [("primary", "pm"), ("fb", "fb-model")])
        self.assertTrue(any("兜底" in a for a in alerts), alerts)

    def test_no_fallback_error_alert(self):
        spec = L.ProviderSpec(name="primary", base_url="http://x/v1", api_key="k")

        def fake_once(spec, model, messages, **kw):
            raise L.LLMTimeout("timed out", provider=spec.name, model=model)

        alerts = []
        with patch.object(L, "_once", side_effect=fake_once), \
             patch("notify.send_alert", side_effect=lambda text, cmd="": alerts.append(text)):
            with self.assertRaises(L.LLMTimeout):
                L.chat(spec, "pm", [{"role": "user", "content": "hi"}], retries=1)
        self.assertTrue(any("调用失败" in a and "超时" in a for a in alerts), alerts)

    def test_both_fail_alert(self):
        primary, _ = self._specs()

        def fake_once(spec, model, messages, **kw):
            raise L.LLMTimeout("timed out", provider=spec.name, model=model)

        alerts = []
        with patch.object(L, "_once", side_effect=fake_once), \
             patch("notify.send_alert", side_effect=lambda text, cmd="": alerts.append(text)):
            with self.assertRaises(L.LLMTimeout):
                L.chat(primary, "pm", [{"role": "user", "content": "hi"}], retries=1)
        self.assertTrue(any("都失败" in a for a in alerts), alerts)

    def test_empty_content_is_retried_and_raises(self):
        spec = L.ProviderSpec(name="primary", base_url="http://x/v1", api_key="k")
        calls = []

        def fake_once(spec_, model, messages, **kw):
            calls.append(1)
            return L.Reply(content="", tool_calls=[])

        alerts = []
        with patch.object(L, "_once", side_effect=fake_once), \
             patch("notify.send_alert", side_effect=lambda text, cmd="": alerts.append(text)), \
             patch.object(L.time, "sleep"):
            with self.assertRaises(L.LLMEmpty):
                L.chat(spec, "pm", [{"role": "user", "content": "hi"}], retries=2)
        self.assertEqual(len(calls), 2, "空正文要走满重试")
        self.assertTrue(any("无输出正文" in a for a in alerts), alerts)


if __name__ == "__main__":
    unittest.main()
