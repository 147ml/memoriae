# -*- coding: utf-8 -*-
"""lexical / bm25 的纯离线测试（不连库、不调 LLM、不调 embedding）。

覆盖：NFKC 归一、双字切分、停用词、标识符抽取、Jaccard、MMR 重排、
BM25 打分与 LexicalIndex 的签名失效逻辑。假 db 只实现 execute()。
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bm25 as B  # noqa: E402
import lexical as L  # noqa: E402


def _filtered(text):
    """模拟调用方：分词后过滤停用词。"""
    return [t for t in L.tokenize(L.normalize_text(text)) if t not in L.STOP_TOKENS]


class TokenizeTest(unittest.TestCase):
    def test_pure_chinese_bigram(self):
        self.assertEqual(
            L.tokenize(L.normalize_text("白泽恢复")),
            ["白泽", "泽恢", "恢复"],
        )

    def test_single_char_kept(self):
        self.assertEqual(L.tokenize(L.normalize_text("白")), ["白"])

    def test_pure_english(self):
        self.assertEqual(
            L.tokenize(L.normalize_text("prefetch timeout")),
            ["prefetch", "timeout"],
        )

    def test_mixed(self):
        self.assertEqual(
            L.tokenize(L.normalize_text("prefetch 超时怎么办")),
            ["prefetch", "超时", "时怎", "怎么", "么办"],
        )

    def test_punctuation_splits(self):
        # 标点把汉字段切开，不跨标点组 bigram
        self.assertEqual(
            L.tokenize(L.normalize_text("白泽，恢复。")),
            ["白泽", "恢复"],
        )
        # 英文也不会跨标点粘连
        self.assertEqual(
            L.tokenize(L.normalize_text("a,b")),
            ["a", "b"],
        )

    def test_empty(self):
        self.assertEqual(L.tokenize(""), [])
        self.assertEqual(L.tokenize(L.normalize_text("   ")), [])

    def test_identifier_kept_whole(self):
        # 版本号/点分名/下划线词不该被切碎
        self.assertEqual(L.tokenize(L.normalize_text("4.79.5")), ["4.79.5"])
        self.assertEqual(L.tokenize(L.normalize_text("app.settings")), ["app.settings"])
        self.assertEqual(L.tokenize(L.normalize_text("kb_observations")),
                         ["kb_observations"])


class StopTokenTest(unittest.TestCase):
    def test_chinese_stop_tokens_removed(self):
        toks = _filtered("白泽的恢复怎么办")
        self.assertNotIn("的", toks)
        self.assertNotIn("怎么", toks)
        self.assertNotIn("么办", L.STOP_TOKENS)  # 不是停用词，允许保留
        self.assertIn("白泽", toks)

    def test_english_stop_tokens_removed(self):
        toks = _filtered("what is the prefetch")
        self.assertNotIn("the", toks)
        self.assertNotIn("is", toks)
        self.assertNotIn("what", toks)
        self.assertIn("prefetch", toks)

    def test_stop_tokens_is_frozenset(self):
        self.assertIsInstance(L.STOP_TOKENS, frozenset)


class NormalizeTest(unittest.TestCase):
    def test_fullwidth_to_halfwidth(self):
        self.assertEqual(L.normalize_text("ＡＢＣ"), "abc")

    def test_casefold_and_strip(self):
        self.assertEqual(L.normalize_text("  Hello World  "), "hello world")

    def test_empty(self):
        self.assertEqual(L.normalize_text(""), "")
        self.assertEqual(L.normalize_text(None), "")


class IdentifierTest(unittest.TestCase):
    def test_version(self):
        self.assertIn("4.79.5", L.extract_identifiers(L.normalize_text("升级到 4.79.5")))

    def test_windows_path(self):
        ids = L.extract_identifiers(L.normalize_text("改 C:/x/y.py 这个文件"))
        self.assertIn("c:/x/y.py", ids)

    def test_dotted_name(self):
        self.assertIn("app.settings",
                      L.extract_identifiers(L.normalize_text("访问 app.settings")))

    def test_plain_chinese_has_none(self):
        self.assertEqual(L.extract_identifiers(L.normalize_text("白泽怎么恢复")), set())


class JaccardTest(unittest.TestCase):
    def test_empty_sets(self):
        self.assertEqual(L.jaccard(set(), set()), 0.0)
        self.assertEqual(L.jaccard({"a"}, set()), 0.0)

    def test_identical(self):
        self.assertEqual(L.jaccard({"a", "b"}, {"a", "b"}), 1.0)

    def test_disjoint(self):
        self.assertEqual(L.jaccard({"a"}, {"b"}), 0.0)

    def test_partial(self):
        # 交 1 / 并 3
        self.assertAlmostEqual(L.jaccard({"a", "b"}, {"b", "c"}), 1 / 3)


def _cand(cid, content, score):
    return {"id": cid, "content": content, "rrf_score": score}


class MMRTest(unittest.TestCase):
    def test_prefers_diversity(self):
        cands = [
            _cand("a", "Alpha 撤销 实现 撤销栈 快照", 1.00),
            _cand("b", "Alpha 撤销 实现 撤销栈 快照", 0.95),
            _cand("c", "Alpha 撤销 实现 撤销栈 快照", 0.94),
            _cand("d", "零售系统 使用 demo 模型 做 排行", 0.70),
        ]
        out = L.mmr_select(cands, limit=2, lambda_mult=0.65)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["id"], "a")          # 第一条是最高分锚点
        self.assertEqual(out[1]["id"], "d")          # 第二条换主题，不再选相似条
        self.assertEqual([x["mmr_rank"] for x in out], [1, 2])

    def test_shorter_than_limit_returned_as_is(self):
        cands = [_cand("a", "白泽 恢复", 1.0), _cand("b", "零售 系统", 0.5)]
        out = L.mmr_select(cands, limit=5, lambda_mult=0.65)
        self.assertEqual([x["id"] for x in out], ["a", "b"])
        self.assertEqual([x["mmr_rank"] for x in out], [1, 2])

    def test_lambda_one_degrades_to_score_order(self):
        cands = [
            _cand("a", "Alpha 撤销 栈", 0.5),
            _cand("b", "Alpha 撤销 栈", 0.9),
            _cand("c", "零售 demo", 0.7),
        ]
        out = L.mmr_select(cands, limit=3, lambda_mult=1.0,
                           token_sets={"a": {"app"}, "b": {"app"}, "c": {"x"}})
        # 候选数 == limit，原样返回（不重排），验证「退化」要看 limit 更小的情形
        out = L.mmr_select(cands, limit=2, lambda_mult=1.0,
                           token_sets={"a": {"app"}, "b": {"app"}, "c": {"x"}})
        self.assertEqual([x["id"] for x in out], ["b", "c"])

    def test_anchor_is_highest_score(self):
        cands = [
            _cand("low", "白泽 恢复 方法", 0.1),
            _cand("high", "白泽 恢复 方法", 0.9),
            _cand("mid", "零售 系统", 0.5),
        ]
        out = L.mmr_select(cands, limit=1, lambda_mult=0.0)
        self.assertEqual(out[0]["id"], "high")

    def test_empty_and_zero_limit(self):
        self.assertEqual(L.mmr_select([], limit=3), [])
        self.assertEqual(L.mmr_select([_cand("a", "x", 1.0)], limit=0), [])

    def test_token_set_callable(self):
        calls = []

        def provider(doc_id, content):
            calls.append(doc_id)
            return {"app"}

        cands = [_cand("a", "x", 1.0), _cand("b", "y", 0.9), _cand("c", "z", 0.8)]
        L.mmr_select(cands, limit=2, token_sets=provider)
        self.assertEqual(len(calls), 3)


class BM25ScoreTest(unittest.TestCase):
    """给定 3 篇小文档 + 1 个查询，目标文档必须排第一。"""

    def setUp(self):
        rows = [
            {"id": "d1", "content": "白泽的 prefetch 超时应该调大 embedding 超时",
             "created_at": None},
            {"id": "d2", "content": "零售系统使用 demo 模型做排行和趋势判断",
             "created_at": None},
            {"id": "d3", "content": "Alpha 的撤销基于 50 步快照栈实现",
             "created_at": None},
        ]
        self.db = FakeDB(rows, sig=(3, 3))
        self.index = B.LexicalIndex(self.db, config=None)

    def test_target_doc_ranks_first(self):
        out = self.index.search("prefetch 超时", limit=10)
        self.assertTrue(out)
        self.assertEqual(out[0]["id"], "d1")

    def test_chinese_query_hits(self):
        out = self.index.search("撤销 快照", limit=10)
        self.assertTrue(out)
        self.assertEqual(out[0]["id"], "d3")

    def test_result_shape(self):
        out = self.index.search("白泽", limit=10)
        row = out[0]
        for key in ("id", "content", "topic", "source", "created_at", "score"):
            self.assertIn(key, row)
        self.assertEqual(row["topic"], "observation")
        self.assertEqual(row["source"], "obs")
        self.assertGreater(row["score"], 0)

    def test_limit_respected(self):
        out = self.index.search("白泽 零售 撤销", limit=2)
        self.assertLessEqual(len(out), 2)

    def test_no_hit_returns_empty(self):
        self.assertEqual(self.index.search("量子纠缠 的 拓扑 绝缘体", limit=10), [])

    def test_empty_query(self):
        self.assertEqual(self.index.search("", limit=10), [])
        self.assertEqual(self.index.search("   ", limit=10), [])


class BM25IdentifierBoostTest(unittest.TestCase):
    """标识符命中要能把文档顶上来：纯 bigram 会把 4.79.5 切碎。"""

    def setUp(self):
        # 两篇文档都含"升级"bigram，但只有 d1 原文里有 4.79.5
        rows = [
            {"id": "d1", "content": "升级到 4.79.5 之后通道恢复正常",
             "created_at": None},
            {"id": "d2", "content": "升级流程：先备份 再解压 再重启 服务",
             "created_at": None},
        ]
        self.index = B.LexicalIndex(FakeDB(rows, sig=(2, 2)), None)

    def test_identifier_doc_first(self):
        out = self.index.search("升级 4.79.5", limit=10)
        self.assertTrue(out)
        self.assertEqual(out[0]["id"], "d1")

    def test_identifier_absent_no_boost(self):
        out = self.index.search("升级 9.99.9", limit=10)
        self.assertTrue(out)
        # 标识符谁都不命中，排序回到纯 BM25，两篇都该在池子里
        self.assertEqual({r["id"] for r in out}, {"d1", "d2"})


class FakeDB:
    """只实现 execute：按 SQL 关键字返回预设行，并记录调用次数。"""

    def __init__(self, rows, sig=(3, 3)):
        self.rows = rows
        self.sig = sig
        self.sig_calls = 0
        self.doc_calls = 0

    def execute(self, sql, params=None):
        compact = " ".join(sql.split())
        if "COUNT(*)" in compact and "MAX(seq)" in compact:
            self.sig_calls += 1
            return [{"n": self.sig[0], "s": self.sig[1]}]
        if "FROM kb_observations" in compact:
            self.doc_calls += 1
            return list(self.rows)
        return []


class LexicalIndexCacheTest(unittest.TestCase):
    def _make(self):
        rows = [
            {"id": "d1", "content": "白泽 恢复 方法", "created_at": None},
            {"id": "d2", "content": "零售 系统 排行", "created_at": None},
        ]
        return FakeDB(rows, sig=(2, 2)), B.LexicalIndex(FakeDB(rows, sig=(2, 2)), None)

    def test_rebuild_only_when_signature_changes(self):
        db, index = self._make()
        index._db = db

        index.search("白泽", limit=5)
        self.assertEqual(db.doc_calls, 1)      # 首次建索引
        index.search("白泽", limit=5)
        index.search("零售", limit=5)
        self.assertEqual(db.doc_calls, 1)      # 签名没变，不重建
        self.assertEqual(db.sig_calls, 3)      # 但每次都要跑签名查询

        db.sig = (3, 3)                         # 新观察入库
        index.search("白泽", limit=5)
        self.assertEqual(db.doc_calls, 2)

    def test_token_set_uses_cache(self):
        rows = [{"id": "d1", "content": "白泽 恢复 方法", "created_at": None}]
        db = FakeDB(rows, sig=(1, 1))
        index = B.LexicalIndex(db, None)
        index.search("白泽", limit=5)
        got = index.token_set("d1", "完全不同 的 内容")
        self.assertIn("白泽", got)             # 走了缓存，不是现场重切
        self.assertNotIn("内容", got)

    def test_db_error_returns_empty(self):
        class BrokenDB:
            def execute(self, sql, params=None):
                raise RuntimeError("db down")

        index = B.LexicalIndex(BrokenDB(), None)
        self.assertEqual(index.search("白泽", limit=5), [])


class ConfigTest(unittest.TestCase):
    """新增三个配置项：默认值 + yaml 布尔假值的解析。"""

    def test_defaults(self):
        import config as C
        cfg = C.MemoriaeConfig()
        self.assertEqual(cfg.keyword_backend, "bm25")
        self.assertIs(cfg.mmr_enabled, True)
        self.assertAlmostEqual(cfg.mmr_lambda, 0.65)

    def test_bool_false_parsed(self):
        import config as C
        for raw in ("false", "False", "0", "off", "no", False, 0):
            self.assertIs(C._as_bool(raw), False, raw)
        for raw in ("true", "True", "1", "on", "yes", True):
            self.assertIs(C._as_bool(raw), True, raw)


if __name__ == "__main__":
    unittest.main()
