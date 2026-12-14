# -*- coding: utf-8 -*-
"""验证 _resolve_entity 的模式分流，以及 legacy 副本的自包含性。

三条硬约束：
  1. 未启用（无 ctx）时只走 legacy —— 行为零变化
  2. shadow 时业务走 legacy、新链只跑旁路（dry=True），结果攒进 experiments
  3. active 时不碰 legacy，直接走新链
  4. legacy 副本不得引用任何新表 / 新 helper（否则 shadow 基线就变了）
"""
import inspect
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import consolidation as C  # noqa: E402


class FakeDB:
    def __init__(self):
        self.calls = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        return []


class FakeStore:
    """active 分支会写审计；测试里只记下来，不碰库。"""

    def __init__(self):
        self.rows = []

    def get_audit(self, key):
        return None

    def write_audit(self, row):
        self.rows.append(row)


def make_engine():
    e = C.ConsolidationEngine.__new__(C.ConsolidationEngine)
    e._db = FakeDB()
    e._embedding = None
    e._fold_ctx = None
    return e


class TestDispatch(unittest.TestCase):
    def test_off_goes_legacy_only(self):
        e = make_engine()
        with patch.object(e, "_resolve_entity_legacy", return_value="E-OLD") as legacy, \
             patch.object(e, "_resolve_entity_new", return_value={"entity_id": "E-NEW"}) as new:
            got = e._resolve_entity("Acme", "tool", "", {}, {})
        self.assertEqual(got, "E-OLD")
        legacy.assert_called_once()
        new.assert_not_called()

    def test_shadow_business_uses_legacy_and_records(self):
        e = make_engine()
        ctx = C._FoldContext(mode="shadow", version=1, exec_id="run-1", store=None)
        e._fold_ctx = ctx
        new_result = {"entity_id": "E-NEW", "action": "reused", "channel": "case_only",
                      "fold_key": "acme", "hit_layer": "case_only",
                      "diff_class": None, "candidates": []}
        with patch.object(e, "_resolve_entity_legacy", return_value="E-OLD") as legacy, \
             patch.object(e, "_resolve_entity_new", return_value=new_result) as new:
            got = e._resolve_entity("Acme", "tool", "", {}, {})
        self.assertEqual(got, "E-OLD", "shadow 期业务必须走 legacy")
        legacy.assert_called_once()
        self.assertEqual(new.call_args.kwargs.get("dry"), True, "旁路必须是只读")
        self.assertEqual(len(ctx.experiments), 1)
        row = ctx.experiments[0]
        self.assertEqual(row.current_entity_id, "E-OLD")
        self.assertEqual(row.shadow_entity_id, "E-NEW")
        self.assertEqual(row.channel, "case_only")

    def test_active_uses_new_chain(self):
        e = make_engine()
        ctx = C._FoldContext(mode="active", version=1, exec_id="run-2", store=FakeStore())
        e._fold_ctx = ctx
        new_result = {"entity_id": "E-NEW", "action": "create_new", "channel": "none",
                      "fold_key": None, "hit_layer": "none", "diff_class": None,
                      "candidates": []}
        with patch.object(e, "_resolve_entity_legacy", return_value="E-OLD") as legacy, \
             patch.object(e, "_resolve_entity_new", return_value=new_result) as new:
            got = e._resolve_entity("Beta", "tool", "", {}, {})
        self.assertEqual(got, "E-NEW")
        legacy.assert_not_called()
        self.assertEqual(new.call_args.kwargs.get("dry"), False)

    def test_shadow_sidecar_failure_does_not_break_business(self):
        e = make_engine()
        e._fold_ctx = C._FoldContext(mode="shadow", version=1, exec_id="run-3", store=None)
        # 旁路异常会被 logger.exception 打出来（这是生产诊断的一部分），
        # 这里用 assertLogs 收掉，免得测试输出里出现误导性的 traceback。
        with patch.object(e, "_resolve_entity_legacy", return_value="E-OLD"), \
             patch.object(e, "_resolve_entity_new", side_effect=RuntimeError("boom")), \
             self.assertLogs("consolidation", level="ERROR"):
            got = e._resolve_entity("X", "tool", "", {}, {})
        self.assertEqual(got, "E-OLD", "旁路异常绝不能让业务失败")


class TestLegacySelfContained(unittest.TestCase):
    """legacy 副本一旦引用新表/新 helper，shadow 基线就不再是基线了。"""

    # 只认 SQL / 调用特征：docstring 里提到新表名是说明文字，不算违规
    # 注：deleted_at 不是「新链专属」——软删过滤已经是 legacy 基线的一部分
    # （use_id / 同名兜底都带着 deleted_at IS NULL），所以不再列入禁词；
    # merged_into / 新表 / 新 helper 仍然禁止，legacy 一旦引用它们基线就变了。
    FORBIDDEN = ("FROM kb_fold_", "INTO kb_fold_", "UPDATE kb_fold_",
                 "FROM kb_entity_alias", "INTO kb_entity_alias", "UPDATE kb_entity_alias",
                 "self._fold_", "merged_into",
                 "fold_pair(", "fold_key(")

    def _src(self, name):
        return inspect.getsource(getattr(C.ConsolidationEngine, name))

    def test_resolve_legacy_is_clean(self):
        src = self._src("_resolve_entity_legacy")
        for token in self.FORBIDDEN:
            self.assertNotIn(token, src, "legacy 里出现了 %s" % token)

    def test_record_alias_legacy_is_clean(self):
        src = self._src("_record_alias_legacy")
        for token in self.FORBIDDEN:
            self.assertNotIn(token, src, "legacy alias 里出现了 %s" % token)

    def test_record_alias_legacy_writes_old_column(self):
        src = self._src("_record_alias_legacy")
        self.assertIn("array_append", src, "legacy alias 必须仍写 aliases 数组")


if __name__ == "__main__":
    unittest.main(verbosity=2)
