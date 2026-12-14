# -*- coding: utf-8 -*-
"""fold.py 规则层单测（不依赖数据库，可直接 python -m unittest 跑）。

覆盖：
  * 配对判定的四类结果与优先序（protected > case_only > guardable > None）
  * 两处算子顺序坑（.py 剥离时机、protected 判 core 而非原串）
  * 版本形态收紧后的正反例
  * 幂等键的分隔符碰撞
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fold import (  # noqa: E402
    CHANNEL_CASE_ONLY,
    CHANNEL_GUARDABLE,
    CHANNEL_PROTECTED,
    fold_key,
    fold_pair,
    idempotency_key,
    normalized_type,
    protected,
)


class TestProtected(unittest.TestCase):
    def test_short_and_empty(self):
        for name in ("", " ", "a", "A", "1", "１"):
            self.assertTrue(protected(name), name)

    def test_pure_digits_and_kb(self):
        for name in ("12345", "2024", "KB5121794", "kb5121794", "KB 5121794"):
            self.assertTrue(protected(name), name)

    def test_digit_grouping(self):
        for name in ("AB-12-3", "CVE-2024-1234", "1-23", "2024-12-01",
                     "KB-5121794", "Python 3.12", "v1.2", "v1-2", "1\u200b2"):
            self.assertTrue(protected(name), name)

    def test_version_collapse(self):
        for name in ("R2024a", "1.2", "v1_2"):
            self.assertTrue(protected(name), name)

    def test_not_protected(self):
        # 裸前缀版本不保护：B 案不剥离数字，不同版本不会互相碰撞
        for name in ("pipeline_v3", "pipeline_v3.py", "foo_v1", "Acme", "Beta"):
            self.assertFalse(protected(name), name)

    def test_py_suffix_does_not_trigger_digit_guard(self):
        """pipeline_v3.py 的 .py 点紧邻数字 3——必须在剥掉 .py 的 core 上判。"""
        self.assertFalse(protected("pipeline_v3.py"))
        self.assertFalse(protected("foo1.py"))
        self.assertTrue(protected("foo-1.py"))  # 连字符贴数字仍然保护


class TestFoldKey(unittest.TestCase):
    def test_py_stripped_before_separator_norm(self):
        """顺序坑：先归一分隔符再去 .py 会得到 pipelinev3py。"""
        self.assertEqual(fold_key("pipeline_v3.py"), fold_key("pipeline_v3"))
        self.assertNotIn("py", fold_key("pipeline_v3.py"))

    def test_fullwidth_dot(self):
        """全角点也应在 .py 判定里生效（NFKC 前先剥）。"""
        self.assertEqual(fold_key("pipeline_v3\uff0epy"), fold_key("pipeline_v3"))

    def test_space_and_hyphen_collapse(self):
        self.assertEqual(fold_key("WPS 云盘"), fold_key("WPS云盘"))
        self.assertEqual(fold_key("open-code"), fold_key("open code"))

    def test_casefold_not_lower(self):
        self.assertEqual(fold_key("Straße"), fold_key("STRASSE"))


class TestFoldPair(unittest.TestCase):
    CASES = [
        ("acme", "Acme", CHANNEL_CASE_ONLY),
        ("Beta", "BETA", CHANNEL_CASE_ONLY),
        ("WPS 云盘", "WPS云盘", CHANNEL_GUARDABLE),
        ("微信读书", "微信 读书", CHANNEL_GUARDABLE),
        ("pipeline_v3", "pipelinev3", CHANNEL_GUARDABLE),
        ("pipeline_v3.py", "pipeline_v3", CHANNEL_GUARDABLE),
        ("foo_v1", "foov1", CHANNEL_GUARDABLE),
        ("Straße", "strasse", CHANNEL_GUARDABLE),
        ("ＡＢＣ", "ABC", CHANNEL_GUARDABLE),
        # 不匹配
        ("foo_v1", "foo_v2", None),
        ("note", "notes", None),
        # protected 优先于一切
        ("v1.2", "v12", CHANNEL_PROTECTED),
        ("v1-2", "v12", CHANNEL_PROTECTED),
        ("R2024a", "r2024a", CHANNEL_PROTECTED),
        ("KB-5121794", "kb-5121794", CHANNEL_PROTECTED),
        ("2024-12-01", "20241201", CHANNEL_PROTECTED),
        ("AB-12-3", "AB123", CHANNEL_PROTECTED),
        ("１２", "12", CHANNEL_PROTECTED),
        ("Python 3.12", "python3.12", CHANNEL_PROTECTED),
        ("a", "A", CHANNEL_PROTECTED),
    ]

    def test_matrix(self):
        for a, b, want in self.CASES:
            with self.subTest(a=a, b=b):
                self.assertEqual(fold_pair(a, b), want)

    def test_symmetry(self):
        for a, b, want in self.CASES:
            self.assertEqual(fold_pair(b, a), want, (a, b))

    def test_protected_never_overridden(self):
        """任一命中 step 0 即整对 protected，另一侧再怎么像也不合。"""
        self.assertEqual(fold_pair("v1.2", "V1.2"), CHANNEL_PROTECTED)
        self.assertEqual(fold_pair("ab-12-3", "AB 12 3"), CHANNEL_PROTECTED)


class TestIdempotencyKey(unittest.TestCase):
    def test_separator_collision(self):
        """朴素拼接会碰撞，JSON 不会——这是选 JSON 的原因。"""
        k1 = idempotency_key("run-1", "a|b", "tool")
        k2 = idempotency_key("run-1", "a", "b|tool")
        self.assertNotEqual(k1, k2)

    def test_stable_and_normalized(self):
        a = idempotency_key("run-1", "  Acme ", "TOOL")
        b = idempotency_key("run-1", "Acme", "tool")
        self.assertEqual(a, b)

    def test_exec_id_changes_key(self):
        self.assertNotEqual(
            idempotency_key("run-1", "Acme", "tool"),
            idempotency_key("run-2", "Acme", "tool"),
        )


class TestNormalizedType(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(normalized_type(" Tool "), "tool")
        self.assertEqual(normalized_type(""), "other")
        self.assertEqual(normalized_type(None), "other")


if __name__ == "__main__":
    unittest.main(verbosity=2)
