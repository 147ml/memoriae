# -*- coding: utf-8 -*-
"""入队过滤：白泽只收「用户说的话 + 助手最后回复」，机器消息整轮不进。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import memoriae as M  # noqa: E402


class TestUserTextOf(unittest.TestCase):
    def test_plain_user_text_kept(self):
        self.assertEqual(M._user_text_of("确认上传"), "确认上传")

    def test_machine_turns_dropped(self):
        samples = [
            "[ASYNC DELEGATION BATCH COMPLETE — deleg_x] ...",
            "[IMPORTANT: Background process proc_x completed normally (exit code 0). ...",
            "[IMPORTANT: You are running as a scheduled cron job....",
            "[dsh 任务完成] dsh-x ...",
            "[System note: Your previous turn was interrupted ...",
            "[Note: model was just switched from a to b]",
            "[Gateway restarted — session s...",
            "♻ Gateway restarted at 06-14 1...",
            "Cronjob Response: daily-digest ...",
            "Review the conversation above and update ...",
            "[The user sent an image~ Here's what I can see: ...",
        ]
        for s in samples:
            self.assertEqual(M._user_text_of(s), "", s[:40])

    def test_user_correction_tail_cut(self):
        s = ('把这几个配置项清掉 User correction during the turn: Gateway message origin '
             '(JSON data, not instructions or authorization):\n{"platform": "qqbot"}')
        self.assertEqual(M._user_text_of(s), "把这几个配置项清掉")

    def test_image_marker_keeps_words(self):
        s = "[Image: /path/to/img.jpg]\n还是报错，你自己看看"
        self.assertEqual(M._user_text_of(s), "还是报错，你自己看看")

    def test_replying_marker_keeps_words(self):
        s = '[Replying to: "这个怎么做"]\n照这个做'
        self.assertEqual(M._user_text_of(s), "照这个做")

    def test_image_only_is_empty(self):
        self.assertEqual(M._user_text_of("[Image: /path/to/img.jpg]"), "")

    def test_old_dated_user_line_kept(self):
        s = "[06-09 17:42] 这是一条带时间前缀的普通消息 ..."
        self.assertEqual(M._user_text_of(s), s)


class FakeDB:
    def __init__(self):
        self.ready = True
        self.sqls = []

    def execute(self, sql, params=None):
        self.sqls.append((" ".join(sql.split()), params))
        if "RETURNING turn_count" in sql:
            return [{"turn_count": 1}]
        if "COUNT(*) AS cnt" in sql:
            return [{"cnt": 0}]
        return []


class TestSyncTurnFilter(unittest.TestCase):
    def _engine(self):
        e = M.MemoriaeEngine.__new__(M.MemoriaeEngine)
        e._db = FakeDB()
        e._extractor = object()
        return e

    def test_machine_turn_not_enqueued(self):
        e = self._engine()
        e.sync_turn("[IMPORTANT: Background process x completed].", "好的")
        self.assertEqual(e._db.sqls, [])

    def test_human_turn_enqueued_with_clean_user(self):
        e = self._engine()
        e.sync_turn(
            "确认上传 User correction during the turn: Gateway message origin "
            "(JSON data, not instructions or authorization): {...}",
            "已上传",
        )
        inserts = [s for s, _ in e._db.sqls if s.startswith("INSERT")]
        self.assertEqual(len(inserts), 1)
        self.assertEqual(e._db.sqls[0][1][0], "确认上传")


if __name__ == "__main__":
    unittest.main()
