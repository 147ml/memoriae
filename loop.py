"""轻量工具循环（agent loop）：模型可多轮查库核对，最后用 submit_actions 交卷。

只做控制流，不含业务语义：

  - 每轮把当前 messages + tools 交给 ``llm.chat``
  - 模型回 tool_calls → 逐个交给 executor 执行 → 结果以 ``role=tool`` 回灌
  - executor 返回 ``{"__submit__": True, "payload": {...}}`` → 立即结束并返回 payload
  - 达到 max_rounds 仍未提交 → 抛 LoopError
  - 单个工具失败 → ``{"error": ...}`` 回灌，循环继续（模型可以换条路）
  - LLM 调用失败不在这里重试（chat 内部已带分级重试），LLMError 直接抛出

业务侧工具实现见 ``ConsolidationTools``（整理环节专用，全部只读）。
"""

from __future__ import annotations

import inspect
import json
import logging
import time

try:
    from .llm import LLMError, chat
except ImportError:  # 独立脚本加载（无包上下文）时走平铺导入
    from llm import LLMError, chat

logger = logging.getLogger(__name__)

__all__ = [
    "LoopError", "run_loop", "build_tool_schemas", "ConsolidationTools",
    "SUBMIT_TOOL",
]

# 交卷工具名：executor 返回 __submit__ 时 loop 立即结束
SUBMIT_TOOL = "submit_actions"

# 模型偶尔空手而归（既不调工具也不给正文）。空轮次照样算一轮，只推它一把，
# 不替它做决定。
_NUDGE = ("请继续：需要核对就调用工具；核对完成后调用 submit_actions "
          "提交 actions 与 unsure。")


class LoopError(RuntimeError):
    """工具循环没能正常收敛（超轮次 / 模型一直不交卷）。"""


def run_loop(
    spec,
    model: str,
    system_prompt: str,
    user_prompt: str,
    tools: list[dict],
    executor,                      # executor(name, args) -> 任意可序列化结果
    max_rounds: int = 30,
    max_tokens: int = 393216,
    reasoning_effort: str = "high",
    cost_sink=None,
) -> dict:
    """跑多轮工具循环，返回 submit_actions 提交的 payload。

    executor(name, args) 收到工具名与已解析好的参数 dict，返回任意可 JSON
    序列化的结果；返回 ``{"__submit__": True, "payload": {...}}`` 表示交卷。
    executor 抛异常不会中断循环——异常文本会作为 ``{"error": ...}`` 回灌。
    """
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    rounds = max(1, int(max_rounds))
    loop_start = time.monotonic()
    last_finish = "-"

    for round_no in range(1, rounds + 1):
        t0 = time.monotonic()
        reply = chat(
            spec, model, messages,
            tools=tools, tool_choice="auto",
            max_tokens=max_tokens, reasoning_effort=reasoning_effort,
            cost_sink=cost_sink,
        )
        elapsed = time.monotonic() - t0
        last_finish = reply.finish_reason or "-"
        calls = list(reply.tool_calls or [])
        logger.info(
            "[loop] 第%d/%d轮 耗时=%.1fs 工具调用=%d个 finish=%s 正文=%d字 "
            "usage=in%d/out%d",
            round_no, rounds, elapsed, len(calls), reply.finish_reason or "-",
            len(reply.content),
            reply.usage.prompt_tokens, reply.usage.completion_tokens)

        if not calls:
            # 没调工具也没交卷：留下正文、推一句，下一轮继续（照样算一轮）
            if reply.content:
                messages.append({"role": "assistant", "content": reply.content})
            logger.warning("工具循环第 %d 轮：模型未调用工具（finish_reason=%r）耗时=%.1fs",
                           round_no, reply.finish_reason, elapsed)
            messages.append({"role": "user", "content": _NUDGE})
            continue

        messages.append({"role": "assistant", "content": reply.content or "",
                         "tool_calls": calls})
        if reply.truncated:
            logger.warning("工具循环第 %d 轮：输出被 max_tokens 截断，工具参数可能残缺",
                           round_no)

        for call in calls:
            fn = call.get("function") or {}
            name = (fn.get("name") or "").strip()
            logger.info("工具循环第 %d 轮：调用工具 %s", round_no, name or "(无名)")
            result = _execute(executor, name, fn.get("arguments") or "")
            if isinstance(result, dict) and result.get("__submit__"):
                payload = result.get("payload")
                if not isinstance(payload, dict):
                    # executor 直接给 actions 数组也认，别把提交丢掉
                    payload = {"actions": payload if isinstance(payload, list) else []}
                logger.info("工具循环第 %d 轮：已提交，循环结束", round_no)
                return payload
            messages.append({
                "role": "tool",
                "tool_call_id": call.get("id") or "",
                "content": _dumps(result),
            })
        logger.info("工具循环第 %d 轮结束：本轮 %d 个工具调用", round_no, len(calls))

    logger.error("[loop] 未收敛 共跑%d轮 累计=%.1fs 最后一次 finish=%s",
                 rounds, time.monotonic() - loop_start, last_finish)
    raise LoopError(f"工具循环未在 {rounds} 轮内提交（{SUBMIT_TOOL} 未被调用）")


# ── 循环内部工具 ─────────────────────────────────────────────────────

def _execute(executor, name: str, raw_args) -> object:
    """解析参数并执行工具。任何失败都转成 {"error": ...}，不抛到 loop 外。"""
    try:
        args = _parse_args(raw_args)
        return executor(name, args)
    except Exception as e:  # 工具/参数问题一律回灌，模型可换方式
        logger.warning("工具 %s 执行失败，错误回灌: %s", name or "(无名)", e,
                       exc_info=True)
        return {"error": f"{type(e).__name__}: {e}"}


def _parse_args(raw) -> dict:
    """工具参数解析：空串当无参，非对象 JSON 报错（错误文本回灌给模型）。"""
    if isinstance(raw, dict):
        return raw
    text = raw.strip() if isinstance(raw, str) else ""
    if not text:
        return {}
    try:
        args = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"参数不是合法 JSON（{e}）：{text[:200]!r}") from e
    if not isinstance(args, dict):
        raise ValueError(f"参数必须是 JSON 对象，收到 {type(args).__name__}")
    return args


def _dumps(value) -> str:
    """工具结果 → 回灌用的 JSON 字符串。"""
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception as e:   # 极少见（循环引用等），也不能让循环崩掉
        return json.dumps({"error": f"结果无法序列化: {e}"}, ensure_ascii=False)


# ── 工具定义（OpenAI 格式，名字/参数必须与提示词一致）────────────────

def build_tool_schemas() -> list[dict]:
    """整理环节可用工具的定义，交卷工具 submit_actions 也在其中。"""
    return [
        {
            "type": "function",
            "function": {
                "name": "search_entities",
                "description": ("按名字模糊查库内已有实体（大小写不敏感），返回 id、"
                                "名字、类型。用来核对同名实体、历史类型和叫法变体。"),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string",
                                 "description": "实体名或其中一段文字"},
                        "entity_type": {"type": "string",
                                        "description": "可选：只查这个类型的实体"},
                    },
                    "required": ["name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_entity_types",
                "description": "列出库里现有的实体类型及各自数量，按数量从多到少。",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_observations",
                "description": "按语义检索已有记忆（观察），返回 id、内容摘要、"
                               "关联实体 id、距离。用来核对这件事是否已经记过。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "检索用的自然语言描述"},
                        "limit": {"type": "integer",
                                  "description": "返回条数，默认 5"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_entity_observations",
                "description": "看某个实体名下已经有哪些记忆，最新的在前。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "entity_id": {"type": "string",
                                      "description": "实体 id（search_entities 返回的那个）"},
                        "limit": {"type": "integer", "description": "返回条数，默认 10"},
                    },
                    "required": ["entity_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": SUBMIT_TOOL,
                "description": ("提交最终整理结果，调用后本次流程结束。actions 的"
                                "结构与提示词输出 JSON 里的顶层 actions 完全一致；"
                                "unsure 放「判不出类型的实体」（{name,reason}）或"
                                "「整批拿不准的原因」（字符串），没有就给空数组。"),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "actions": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": ("动作列表，元素为 create / update / delete / "
                                            "skip，字段见提示词"),
                        },
                        "unsure": {
                            "type": "array",
                            "description": ("判不出类型的实体说明（{name,reason}），或整批"
                                            "拿不准的原因（字符串）；没有就给 []"),
                        },
                    },
                    "required": ["actions"],
                },
            },
        },
    ]


# ── 整理环节的工具实现（全部只读）───────────────────────────────────

class ConsolidationTools:
    """整理环节的查库工具 + 交卷工具。

    全部只读：不改库。实体类型同步由写阶段（consolidation._sync_entity_type）
    负责，这里只负责让模型看清库里现状。
    """

    _SEARCH_ENTITIES_SQL = """SELECT id, name, entity_type FROM kb_entities
               WHERE bank_id = 'default' AND deleted_at IS NULL AND name ILIKE %s"""

    def __init__(self, db, embedding, bank_id: str = "default"):
        self._db = db
        self._embedding = embedding
        self._bank_id = bank_id

    # ── 分发 ────────────────────────────────────────────────────────

    def dispatch(self, name: str, args: dict) -> object:
        """按工具名分发。未知工具 / 参数不匹配 / 执行异常一律返回 error 字典。"""
        handlers = {
            "search_entities": self.search_entities,
            "list_entity_types": self.list_entity_types,
            "search_observations": self.search_observations,
            "get_entity_observations": self.get_entity_observations,
            SUBMIT_TOOL: self.submit_actions,
        }
        handler = handlers.get(name)
        if handler is None:
            return {"error": f"未知工具 {name!r}；可用："
                             + " / ".join(handlers)}
        try:
            bound = inspect.signature(handler).bind(**(args or {}))
        except TypeError as e:
            return {"error": f"参数不对：{e}"}
        try:
            return handler(*bound.args, **bound.kwargs)
        except Exception as e:
            logger.warning("工具 %s 执行失败: %s", name, e, exc_info=True)
            return {"error": f"{type(e).__name__}: {e}"}

    # ── 查询 ────────────────────────────────────────────────────────

    def search_entities(self, name: str = "", entity_type: str = "") -> list[dict]:
        """按名字模糊查库内实体，同名精确匹配排最前。"""
        needle = (name or "").strip()
        if not needle:
            return []
        sql = self._SEARCH_ENTITIES_SQL
        params: list = [f"%{needle}%"]
        etype = (entity_type or "").strip()
        if etype:
            sql += " AND entity_type = %s"
            params.append(etype)
        sql += " ORDER BY (lower(name) = lower(%s)) DESC, id LIMIT 20"
        params.append(needle)
        rows = self._db.execute(sql, tuple(params))
        return [{"id": str(r["id"]), "name": r["name"],
                 "entity_type": r["entity_type"] or ""}
                for r in (rows or [])]

    def list_entity_types(self) -> list[dict]:
        """库里现有实体类型及数量。"""
        rows = self._db.execute(
            """SELECT entity_type, count(*) AS n FROM kb_entities
               WHERE deleted_at IS NULL AND entity_type <> ''
               GROUP BY 1 ORDER BY 2 DESC""")
        return [{"entity_type": r["entity_type"], "count": int(r["n"])}
                for r in (rows or [])]

    def search_observations(self, query: str = "", limit: int = 5) -> list[dict]:
        """按语义检索已有观察。"""
        q = (query or "").strip()
        if not q:
            return []
        vec = self._embedding.embed_one(q)
        rows = self._db.execute(
            """SELECT id, left(content, 200) AS content, entity_ids,
                      (embedding <=> %s::vector) AS distance
               FROM kb_observations
               ORDER BY embedding <=> %s::vector LIMIT %s""",
            (vec, vec, int(limit or 5)))
        return [{"id": str(r["id"]),
                 "content": r["content"],
                 "entity_ids": _ids_text(r.get("entity_ids")),
                 "distance": round(float(r["distance"]), 4)}
                for r in (rows or [])]

    def get_entity_observations(self, entity_id: str = "", limit: int = 10) -> list[dict]:
        """某个实体名下已有的观察，最新的在前。"""
        eid = (entity_id or "").strip()
        if not eid:
            return []
        rows = self._db.execute(
            """SELECT id, left(content, 200) AS content,
                      created_at::date AS created
               FROM kb_observations
               WHERE %s::uuid = ANY(entity_ids)
               ORDER BY created_at DESC LIMIT %s""",
            (eid, int(limit or 10)))
        return [{"id": str(r["id"]),
                 "content": r["content"],
                 "created": str(r.get("created") or "")}
                for r in (rows or [])]

    # ── 交卷 ────────────────────────────────────────────────────────

    def submit_actions(self, actions=None, unsure=None) -> dict:
        """交卷。payload 结构与单次调用的输出 JSON 一致（actions + unsure）。"""
        if not isinstance(actions, list):
            return {"error": "actions 必须是数组（元素结构见提示词里的输出 JSON）"}
        if unsure is None:
            unsure = []
        if not isinstance(unsure, list):
            return {"error": "unsure 必须是数组"}
        return {"__submit__": True,
                "payload": {"actions": actions, "unsure": unsure}}


def _ids_text(value) -> str:
    """uuid[] 经 psycopg2 可能拿到字面量字符串，统一转成文本。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return "{" + ",".join(str(v) for v in value) + "}"
    except TypeError:
        return str(value)
