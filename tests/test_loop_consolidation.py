# -*- coding: utf-8 -*-
"""整理环节 loop 化的离线回归测试（不调真实 LLM、不连数据库）。

覆盖：
  1. loop 正常路径：工具调用 → 结果回灌 → 交卷
  2. 超轮次抛 LoopError
  3. 工具异常 / 非法参数回灌，循环不中断
  4. llm.py 流式 tool_calls 按 index 归并（含 arguments 分片）
  5. llm.py 不传 tools 时请求体与旧版一致
  6. consolidation 接入：loop 路径、失败回退单次、开关关闭走单次
  7. 工具实现的 SQL / 返回结构 / 错误兜底
"""
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import consolidation as C  # noqa: E402
import llm  # noqa: E402
import loop as L  # noqa: E402


# ── 公共假件 ─────────────────────────────────────────────────────────

def make_reply(content="", tool_calls=None, finish_reason="tool_calls"):
    return llm.Reply(content=content, tool_calls=list(tool_calls or []),
                     finish_reason=finish_reason)


def make_call(call_id, name, arguments):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


class ScriptedChat:
    """按脚本返回 Reply，并记录每次请求的 messages / kwargs。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, spec, model, messages, **kw):
        self.calls.append({"messages": [dict(m) for m in messages], **kw})
        if not self.replies:
            raise AssertionError("脚本已用完：模型被多调了一次")
        return self.replies.pop(0)


class StubDB:
    def __init__(self, rows=None):
        self.sqls = []
        self.rows = list(rows or [])

    def execute(self, sql, params=None):
        self.sqls.append((" ".join(sql.split()), params))
        return self.rows


class FakeEmbedding:
    def __init__(self):
        self.queries = []

    def embed_one(self, text):
        self.queries.append(text)
        return [0.1] * 8


# ── 1~3. loop 控制流 ─────────────────────────────────────────────────

class TestLoopControlFlow(unittest.TestCase):
    def test_tool_call_then_submit(self):
        actions = [{"type": "create", "text": "Alpha 用 ezdxf 导出 DXF"}]
        chat = ScriptedChat([
            make_reply("先查一下库", [make_call("c1", "search_entities", '{"name": "Alpha"}')]),
            make_reply("", [make_call("c2", "submit_actions",
                                      json.dumps({"actions": actions, "unsure": []},
                                                 ensure_ascii=False))]),
        ])
        seen = []

        def executor(name, args):
            seen.append((name, args))
            if name == "submit_actions":
                return {"__submit__": True,
                        "payload": {"actions": args["actions"],
                                    "unsure": args["unsure"]}}
            return [{"id": "E1", "name": "Alpha", "entity_type": "project"}]

        with patch.object(L, "chat", chat):
            got = L.run_loop(None, "m", "SYS", "USER",
                             tools=L.build_tool_schemas(), executor=executor,
                             max_rounds=5)

        self.assertEqual(got, {"actions": actions, "unsure": []})
        self.assertEqual([n for n, _ in seen], ["search_entities", "submit_actions"])
        self.assertEqual(seen[0][1], {"name": "Alpha"})
        self.assertEqual(len(chat.calls), 2, "两轮：查库 + 交卷")

        first = chat.calls[0]
        self.assertEqual(first["tool_choice"], "auto")
        self.assertEqual(first["reasoning_effort"], "high")
        self.assertEqual(first["max_tokens"], 393216)
        self.assertTrue(first["tools"], "工具清单必须随请求下发")

        # 第二轮 messages：system / user / assistant(tool_calls) / tool
        msgs = chat.calls[1]["messages"]
        self.assertEqual(msgs[0], {"role": "system", "content": "SYS"})
        self.assertEqual(msgs[1], {"role": "user", "content": "USER"})
        self.assertEqual(msgs[2]["role"], "assistant")
        self.assertEqual(msgs[2]["content"], "先查一下库", "assistant 正文要一并保留")
        self.assertEqual(msgs[2]["tool_calls"][0]["id"], "c1")
        self.assertEqual(msgs[3]["role"], "tool")
        self.assertEqual(msgs[3]["tool_call_id"], "c1")
        self.assertEqual(json.loads(msgs[3]["content"]),
                         [{"id": "E1", "name": "Alpha", "entity_type": "project"}],
                         "tool 结果必须是 JSON 字符串回灌")

    def test_max_rounds_raises(self):
        chat = ScriptedChat([
            make_reply("", [make_call("c%d" % i, "search_entities", '{"name": "x"}')])
            for i in range(5)
        ])
        with patch.object(L, "chat", chat):
            with self.assertRaises(L.LoopError) as ctx:
                L.run_loop(None, "m", "S", "U", L.build_tool_schemas(),
                           lambda name, args: [], max_rounds=3)
        msg = str(ctx.exception)
        self.assertIn("3", msg)
        self.assertIn("submit_actions", msg)
        self.assertEqual(len(chat.calls), 3, "最多只应该请求 3 轮")

    def test_tool_exception_fed_back_and_loop_continues(self):
        chat = ScriptedChat([
            make_reply("", [make_call("c1", "search_entities", '{"name": "Alpha"}')]),
            make_reply("", [make_call("c2", "submit_actions", '{"actions": []}')]),
        ])

        def executor(name, args):
            if name == "search_entities":
                raise RuntimeError("库挂了")
            return {"__submit__": True,
                    "payload": {"actions": args["actions"], "unsure": []}}

        with patch.object(L, "chat", chat), self.assertLogs("loop", level="WARNING"):
            got = L.run_loop(None, "m", "S", "U", L.build_tool_schemas(),
                             executor, max_rounds=4)

        self.assertEqual(got["actions"], [])
        tool_msg = chat.calls[1]["messages"][-1]
        self.assertEqual(tool_msg["role"], "tool")
        self.assertIn("库挂了", json.loads(tool_msg["content"])["error"])

    def test_invalid_json_arguments_fed_back_without_calling_executor(self):
        chat = ScriptedChat([
            make_reply("", [make_call("c1", "search_entities", "{不是 JSON")]),
            make_reply("", [make_call("c2", "submit_actions", '{"actions": []}')]),
        ])
        seen = []

        def executor(name, args):
            seen.append(name)
            if name == "submit_actions":
                return {"__submit__": True, "payload": {"actions": [], "unsure": []}}
            return []

        with patch.object(L, "chat", chat), self.assertLogs("loop", level="WARNING"):
            got = L.run_loop(None, "m", "S", "U", [], executor, max_rounds=4)

        self.assertEqual(seen, ["submit_actions"], "参数坏了就不该执行工具")
        tool_msg = chat.calls[1]["messages"][-1]
        self.assertIn("JSON", json.loads(tool_msg["content"])["error"])
        self.assertEqual(got, {"actions": [], "unsure": []})

    def test_empty_round_nudges_model(self):
        chat = ScriptedChat([
            make_reply("我想想", [], finish_reason="stop"),
            make_reply("", [make_call("c2", "submit_actions", '{"actions": []}')]),
        ])
        with patch.object(L, "chat", chat), self.assertLogs("loop", level="WARNING"):
            got = L.run_loop(None, "m", "S", "U", [],
                             lambda n, a: {"__submit__": True, "payload": {"actions": []}},
                             max_rounds=3)
        self.assertEqual(got["actions"], [])
        msgs = chat.calls[1]["messages"]
        self.assertEqual(msgs[-2], {"role": "assistant", "content": "我想想"})
        self.assertEqual(msgs[-1]["role"], "user", "空轮次要推一句再进下一轮")


# ── 4~5. llm.py 流式工具调用解析 ─────────────────────────────────────

class _FakeStream:
    """urllib response 的最小替身：可 with、可迭代出 bytes 行。"""

    def __init__(self, lines):
        self._lines = [ln.encode("utf-8") for ln in lines]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self._lines)


def _sse(obj):
    return "data: " + json.dumps(obj, ensure_ascii=False)


def _spec():
    return llm.ProviderSpec(name="test", base_url="http://example.invalid/v1",
                            api_key="k")


class TestStreamToolCalls(unittest.TestCase):
    def _chunks(self):
        return [
            _sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_a", "type": "function",
                 "function": {"name": "search_entities", "arguments": '{"name": "Al'}}]},
                "finish_reason": None}]}),
            _sse({"choices": [{"delta": {"tool_calls": [
                {"index": 1, "id": "call_b", "type": "function",
                 "function": {"name": "submit_actions", "arguments": '{"actions": '}}]},
                "finish_reason": None}]}),
            _sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": 'pha"'}}]},
                "finish_reason": None}]}),
            _sse({"choices": [{"delta": {"tool_calls": [
                {"index": 1, "function": {"arguments": '[]'}}]},
                "finish_reason": None}]}),
            _sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": '}'}}]},
                "finish_reason": None}]}),
            _sse({"choices": [{"delta": {"tool_calls": [
                {"index": 1, "function": {"arguments": ', "unsure": []}'}}]},
                "finish_reason": "tool_calls"}]}),
            "data: [DONE]",
        ]

    def test_fragments_merged_by_index(self):
        captured = {}

        def fake_urlopen(req, timeout=None, context=None):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeStream(self._chunks())

        tools = L.build_tool_schemas()
        with patch("urllib.request.urlopen", fake_urlopen):
            reply = llm.chat(_spec(), "m", [{"role": "user", "content": "hi"}],
                             tools=tools, tool_choice="auto", retries=1)

        self.assertEqual([c["id"] for c in reply.tool_calls], ["call_a", "call_b"])
        self.assertEqual([c["function"]["name"] for c in reply.tool_calls],
                         ["search_entities", "submit_actions"])
        self.assertEqual(json.loads(reply.tool_calls[0]["function"]["arguments"]),
                         {"name": "Alpha"}, "index 0 的 arguments 必须拼满三片")
        self.assertEqual(json.loads(reply.tool_calls[1]["function"]["arguments"]),
                         {"actions": [], "unsure": []},
                         "index 1 的 arguments 必须拼满三片")
        self.assertEqual(reply.finish_reason, "tool_calls")

        self.assertEqual(captured["body"]["tools"], tools)
        self.assertEqual(captured["body"]["tool_choice"], "auto")

    def test_without_tools_request_body_unchanged(self):
        captured = {}

        def fake_urlopen(req, timeout=None, context=None):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeStream([
                _sse({"choices": [{"delta": {"content": "好"}, "finish_reason": "stop"}]}),
                "data: [DONE]",
            ])

        with patch("urllib.request.urlopen", fake_urlopen):
            reply = llm.chat(_spec(), "m", [{"role": "user", "content": "hi"}], retries=1)

        self.assertNotIn("tools", captured["body"], "不传工具时不能凭空加字段")
        self.assertNotIn("tool_choice", captured["body"])
        self.assertEqual(reply.tool_calls, [])
        self.assertEqual(reply.content, "好")


# ── 6. consolidation 接入 ────────────────────────────────────────────

def make_engine(config):
    """绕过 __init__（要读文件/连库），直接给足 _llm_consolidate 需要的属性。"""
    e = C.ConsolidationEngine.__new__(C.ConsolidationEngine)
    e._db = StubDB()
    e._embedding = FakeEmbedding()
    e._llm_spec = None
    e._model = "m"
    e._config = config
    e._prompt = ("FACTS={new_facts_with_index}\nOBS={existing_observations_with_index}\n"
                 "CAND={candidate_entities}\nTYPES={existing_types}")
    e._loop_prompt = "LOOP\nFACTS={new_facts_with_index}"
    return e


class RoutingDB:
    """按 SQL 特征返回不同行：类型清单 / 实体模糊查。"""

    def __init__(self, entities=None):
        self.entities = list(entities or [])
        self.sqls = []

    def execute(self, sql, params=None):
        s = " ".join(sql.split())
        self.sqls.append((s, params))
        if "name ILIKE %s" in s:
            needle = str((params or [""])[0]).strip("%").lower()
            return [e for e in self.entities if needle in e["name"].lower()]
        if "count(*) AS n" in s:
            return [{"entity_type": "project", "n": 3}, {"entity_type": "tool", "n": 1}]
        return []


class TestConsolidationIntegration(unittest.TestCase):
    def test_loop_end_to_end_with_real_tools(self):
        """真工具 + 真提示词，只把 chat 换成脚本：证明整条接线通。"""
        e = make_engine(SimpleNamespace(consolidate_loop_enabled=True,
                                        consolidate_loop_max_rounds=4))
        e._db = RoutingDB([{"id": "E1", "name": "Alpha", "entity_type": "project"}])
        with open(C._CONSOLIDATE_PROMPT_PATH, encoding="utf-8") as f:
            e._prompt = f.read()
        with open(C._CONSOLIDATE_LOOP_PROMPT_PATH, encoding="utf-8") as f:
            e._loop_prompt = f.read()

        submit_args = {"actions": [{"type": "skip", "reason": "已记过"}], "unsure": []}
        chat = ScriptedChat([
            make_reply("查一下", [make_call("c1", "search_entities", '{"name": "Alpha"}')]),
            make_reply("", [make_call("c2", "submit_actions",
                                      json.dumps(submit_args, ensure_ascii=False))]),
        ])
        with patch.object(L, "chat", chat):
            data = e._llm_consolidate([{"t": "Alpha 用 ezdxf 导出 DXF", "f": "user"}], [], {})

        self.assertEqual(data["actions"], submit_args["actions"])
        self.assertEqual(data["_unsure"], [])
        first = chat.calls[0]["messages"]
        self.assertEqual(first[0]["role"], "system")
        self.assertIn("Alpha 用 ezdxf 导出 DXF", first[1]["content"])
        self.assertIn("可以参考这些已有类型：project", first[1]["content"])
        tool_msgs = [m for m in chat.calls[1]["messages"] if m.get("role") == "tool"]
        self.assertEqual(json.loads(tool_msgs[0]["content"]),
                         [{"id": "E1", "name": "Alpha", "entity_type": "project"}],
                         "工具真查了库，结果真回灌给了模型")

    def test_loop_path_used_and_unsure_normalized(self):
        e = make_engine(SimpleNamespace(consolidate_loop_enabled=True,
                                        consolidate_loop_max_rounds=7))
        captured = {}

        def fake_run_loop(spec, model, **kw):
            captured.update(kw)
            return {"actions": [{"type": "skip", "reason": "寒暄"}],
                    "unsure": [{"name": "X"}]}

        with patch.object(C, "run_loop", fake_run_loop), \
             patch.object(C, "chat_text",
                          side_effect=AssertionError("开着 loop 不该走单次调用")):
            data = e._llm_consolidate([{"t": "事实一", "f": "user"}], [], {})

        self.assertEqual(data["actions"], [{"type": "skip", "reason": "寒暄"}])
        self.assertEqual(data["_unsure"], [{"name": "X"}])
        self.assertEqual(captured["max_rounds"], 7)
        self.assertEqual(captured["reasoning_effort"], "high")
        self.assertIn("事实一", captured["user_prompt"])
        self.assertTrue(captured["user_prompt"].startswith("LOOP"),
                        "loop 路径要用 consolidate_loop 提示词")

    def test_loop_failure_falls_back_to_single_call(self):
        e = make_engine(SimpleNamespace(consolidate_loop_enabled=True))
        with patch.object(C, "run_loop", side_effect=RuntimeError("未在 12 轮内提交")), \
             patch.object(C, "chat_text",
                          return_value='{"actions": [], "unsure": []}') as chat_text, \
             self.assertLogs("consolidation", level="WARNING"):
            data = e._llm_consolidate([{"t": "事实二", "f": "user"}], [], {})
        self.assertEqual(data["actions"], [])
        self.assertEqual(data["_unsure"], [])
        chat_text.assert_called_once()

    def test_switch_off_uses_single_call_only(self):
        e = make_engine(SimpleNamespace(consolidate_loop_enabled=False))
        with patch.object(C, "run_loop",
                          side_effect=AssertionError("开关关了不该进 loop")), \
             patch.object(C, "chat_text",
                          return_value='{"actions": [{"type": "skip"}], "unsure": []}'):
            data = e._llm_consolidate([{"t": "x", "f": "user"}], [], {})
        self.assertEqual(data["actions"], [{"type": "skip"}])

    def test_single_path_still_gets_shared_texts(self):
        e = make_engine(SimpleNamespace(consolidate_loop_enabled=False))
        seen = {}

        def fake_chat_text(spec, model, messages, **kw):
            seen["prompt"] = messages[0]["content"]
            return '{"actions": []}'

        with patch.object(C, "chat_text", fake_chat_text):
            e._llm_consolidate([{"t": "事实三", "f": "user", "subject": "甲",
                                 "predicate": "用", "object": "乙"}], [], {})

        self.assertIn("事实三", seen["prompt"])
        self.assertIn("主体=甲", seen["prompt"])
        self.assertIn("关系=用", seen["prompt"])
        self.assertIn("CAND=（无）", seen["prompt"], "没有候选时占位不能缺")


# ── 7. 工具实现 ──────────────────────────────────────────────────────

class TestConsolidationTools(unittest.TestCase):
    def test_search_entities(self):
        db = StubDB([{"id": "E1", "name": "Alpha", "entity_type": None}])
        tools = L.ConsolidationTools(db, FakeEmbedding())
        self.assertEqual(tools.search_entities("Alpha"),
                         [{"id": "E1", "name": "Alpha", "entity_type": ""}])
        sql, params = db.sqls[0]
        self.assertIn("name ILIKE %s", sql)
        self.assertIn("deleted_at IS NULL", sql)
        self.assertIn("ORDER BY (lower(name) = lower(%s)) DESC, id LIMIT 20", sql)
        self.assertEqual(params, ("%Alpha%", "Alpha"))

    def test_search_entities_with_type_filter(self):
        db = StubDB()
        tools = L.ConsolidationTools(db, FakeEmbedding())
        tools.search_entities("Alpha", "tool")
        sql, params = db.sqls[0]
        self.assertIn("AND entity_type = %s", sql)
        self.assertEqual(params, ("%Alpha%", "tool", "Alpha"))

    def test_list_entity_types(self):
        db = StubDB([{"entity_type": "tool", "n": 7}])
        tools = L.ConsolidationTools(db, FakeEmbedding())
        self.assertEqual(tools.list_entity_types(),
                         [{"entity_type": "tool", "count": 7}])
        sql, _ = db.sqls[0]
        self.assertIn("GROUP BY 1 ORDER BY 2 DESC", sql)

    def test_search_observations_embeds_once_and_passes_vector_twice(self):
        db = StubDB([{"id": "O1", "content": "摘要", "entity_ids": "{u1,u2}",
                      "distance": 0.12345}])
        emb = FakeEmbedding()
        tools = L.ConsolidationTools(db, emb)
        rows = tools.search_observations("有没有记过", limit=3)

        self.assertEqual(emb.queries, ["有没有记过"], "只 embed 一次")
        sql, params = db.sqls[0]
        self.assertIn("embedding <=> %s::vector", sql)
        self.assertEqual(params[0], params[1], "向量要传两次")
        self.assertEqual(params[2], 3)
        self.assertEqual(rows[0]["entity_ids"], "{u1,u2}")
        self.assertEqual(rows[0]["distance"], 0.1235)

    def test_get_entity_observations(self):
        db = StubDB([{"id": "O2", "content": "内容", "created": "2026-11-01"}])
        tools = L.ConsolidationTools(db, FakeEmbedding())
        rows = tools.get_entity_observations("11111111-1111-1111-1111-111111111111")
        sql, params = db.sqls[0]
        self.assertIn("%s::uuid = ANY(entity_ids)", sql)
        self.assertEqual(params[0], "11111111-1111-1111-1111-111111111111")
        self.assertEqual(params[1], 10)
        self.assertEqual(rows, [{"id": "O2", "content": "内容", "created": "2026-11-01"}])

    def test_submit_actions(self):
        tools = L.ConsolidationTools(StubDB(), FakeEmbedding())
        got = tools.dispatch("submit_actions",
                             {"actions": [{"type": "skip"}], "unsure": []})
        self.assertTrue(got["__submit__"])
        self.assertEqual(got["payload"], {"actions": [{"type": "skip"}], "unsure": []})

        got = tools.submit_actions(actions=[{"type": "skip"}])
        self.assertEqual(got["payload"]["unsure"], [], "unsure 缺省给空数组")

    def test_dispatch_errors_do_not_raise(self):
        tools = L.ConsolidationTools(StubDB(), FakeEmbedding())
        self.assertIn("error", tools.dispatch("no_such_tool", {}))
        self.assertIn("error", tools.dispatch("search_entities", {"bogus": 1}))
        self.assertIn("error", tools.dispatch("submit_actions", {"actions": "不是数组"}))

    def test_tool_exception_becomes_error_dict(self):
        class Boom:
            def execute(self, *a, **kw):
                raise RuntimeError("db down")

        tools = L.ConsolidationTools(Boom(), FakeEmbedding())
        with self.assertLogs("loop", level="WARNING"):
            got = tools.dispatch("list_entity_types", {})
        self.assertIn("db down", got["error"])


# ── 8. 配置白名单 ────────────────────────────────────────────────────

class TestConfigWhitelist(unittest.TestCase):
    def test_loop_keys_read_from_yaml(self):
        """config.py 的字段白名单漏加会静默回落默认值，这里直接验一遍。"""
        import tempfile
        from config import MemoriaeConfig

        text = ("memory:\n  memoriae:\n"
                "    consolidate_loop_enabled: false\n"
                "    consolidate_loop_max_rounds: 5\n")
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                         encoding="utf-8") as f:
            f.write(text)
            path = f.name
        try:
            cfg = MemoriaeConfig.from_yaml(path)
        finally:
            os.unlink(path)

        self.assertFalse(cfg.consolidate_loop_enabled)
        self.assertEqual(cfg.consolidate_loop_max_rounds, 5)
        # 默认值也要对
        self.assertTrue(MemoriaeConfig().consolidate_loop_enabled)
        self.assertEqual(MemoriaeConfig().consolidate_loop_max_rounds, 30)


if __name__ == "__main__":
    unittest.main(verbosity=2)