"""Fact extraction — LLM extracts facts from conversation turns.

Facts carry optional structured slots (subject/predicate/object/since) that feed
the relations layer downstream; they stay empty for facts with no clear relation.
"""

import json
import logging
import os
import time
from datetime import date

try:
    from .llm import LLMError, chat_text
except ImportError:  # 独立脚本加载（无包上下文）时走平铺导入
    from llm import LLMError, chat_text

logger = logging.getLogger(__name__)

_PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")
_BATCH_EXTRACTION_PROMPT_PATH = os.path.join(_PROMPTS_DIR, "batch_extract.txt")
_DOC_EXTRACTION_PROMPT_PATH = os.path.join(_PROMPTS_DIR, "doc_extract.txt")


def _load_prompt(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


class FactExtractor:
    """Uses LLM to extract facts from conversations. Entities are handled by consolidation."""

    # 只用于「解析失败」重试；调用的重试/超时由 llm 负责
    MAX_RETRIES = 1

    def __init__(self, spec, model: str, reasoning_effort: str = "high"):
        self._spec = spec
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._batch_prompt = _load_prompt(_BATCH_EXTRACTION_PROMPT_PATH)
        if not self._batch_prompt:
            raise FileNotFoundError(
                f"对话抽取提示词缺失：{_BATCH_EXTRACTION_PROMPT_PATH}")
        # 文档抽取提示词（memoriae_submit 用）。缺失时退化为对话提示词并告警，
        # 与 consolidation 处理 loop 提示词缺失同口径——漏部署一个文件不至于
        # 让 submit 整条挂掉，只是退化成旧行为。
        self._doc_prompt = _load_prompt(_DOC_EXTRACTION_PROMPT_PATH)
        if not self._doc_prompt:
            logger.warning("文档抽取提示词缺失（%s），submit 退化为对话提示词",
                           _DOC_EXTRACTION_PROMPT_PATH)

    def batch_extract(self, turns: list[tuple[str, str]],
                      doc_mode: bool = False) -> list[dict]:
        """Extract facts from MULTIPLE turns in ONE LLM call. No entity extraction.

        doc_mode=True 用文档抽取提示词（prompts/doc_extract.txt），把 turns 当
        整篇文档处理；默认 False 走对话提示词，自动批处理 batch_process 不变。
        """
        lines = []
        for i, (user, asst) in enumerate(turns, 1):
            lines.append(f"--- 第 {i} 轮 ---")
            lines.append(f"用户：{user}")
            lines.append(f"助手：{asst}")
            lines.append("")
        conversation = "\n".join(lines)

        template = self._batch_prompt
        if doc_mode and self._doc_prompt:
            # 文档模式：不做「用户/助手」的对话包装，正文直接灌进 {conversation}，
            # 否则模型会按对话轮次理解、把整篇文档当成一个人的一次发言再概括。
            template = self._doc_prompt
            conversation = "\n\n".join(user for user, _ in turns if user)

        prompt = (
            template
            .replace("{current_date}", date.today().strftime("%Y-%m-%d"))
            .replace("{conversation}", conversation)
        )
        logger.info("[extract] 开始抽取 模式=%s 轮数=%d 对话=%d字 提示词=%d字",
                    "doc" if template is self._doc_prompt else "batch",
                    len(turns), len(conversation), len(prompt))

        for attempt in range(self.MAX_RETRIES + 1):
            content = ""
            try:
                content = chat_text(
                    self._spec, self._model,
                    [{"role": "user", "content": prompt}],
                    max_tokens=393216,
                    reasoning_effort=self._reasoning_effort,
                ).strip()
                if not content:
                    # 必须抛而不是 continue：continue 用完两次后循环自然结束，
                    # 函数隐式 return None，上层会把 None 当「没有事实」标 processed，
                    # 整批 20 轮永久丢失。DeepSeek Flash 偶尔返回空是已知现象。
                    raise ValueError("LLM 返回空内容")
                if content.startswith("```"):
                    content = content.split("\n", 1)[-1] if "\n" in content else content[3:]
                    content = content.rsplit("```", 1)[0].strip()
                data = json.loads(content)
                raw = data.get("facts", [])
                if not isinstance(raw, list):
                    raise ValueError(f"facts 不是数组: {type(raw).__name__}")
                facts = []
                for item in raw:
                    if not isinstance(item, dict) or not isinstance(item.get("t"), str):
                        raise ValueError(f"fact 元素格式不对: {item!r}")
                    facts.append({
                        "t": item["t"],
                        "f": item.get("f", "user"),
                        "subject": (item.get("subject") or "").strip(),
                        "predicate": (item.get("predicate") or "").strip(),
                        "object": (item.get("object") or "").strip(),
                        "since": (item.get("since") or "").strip(),
                    })
                return facts
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                # 只重试「模型输出格式不对」；调用层失败（LLMError）由 llm 自己重试过，直接穿透
                if attempt < self.MAX_RETRIES:
                    logger.warning(
                        "[extract] 解析失败 第%d/%d次 轮数=%d 对话=%d字 提示词=%d字 "
                        "异常=%s: %s 返回内容(%d字)=%r",
                        attempt + 1, self.MAX_RETRIES + 1, len(turns),
                        len(conversation), len(prompt),
                        type(e).__name__, e, len(content), content[:200])
                    time.sleep(1.0 * (2 ** attempt))
                    continue
                # 关键：失败不再 return []。空列表的含义是「对话里确实没有持久事实」，
                # 而解析/网络失败必须让上层知道——否则 batch_process 会把整批 20 轮
                # 当成「0 facts」标记 processed，对话被永久丢弃。
                logger.error(
                    "[extract] 解析失败 第%d/%d次 轮数=%d 对话=%d字 提示词=%d字 "
                    "异常=%s: %s 返回内容(%d字)=%r",
                    attempt + 1, self.MAX_RETRIES + 1, len(turns),
                    len(conversation), len(prompt),
                    type(e).__name__, e, len(content), content[:200])
                try:
                    try:
                        from .health import bump
                    except ImportError:
                        from health import bump
                    bump("json")
                except Exception:
                    pass
                raise
            except LLMError as e:
                # 调用层失败（超时/HTTP/空正文）：llm 层已经重试过并打过日志，这里只补抽取上下文
                logger.error(
                    "[extract] 调用失败（已由 llm 层重试）轮数=%d 对话=%d字 "
                    "异常=%s: %s",
                    len(turns), len(conversation), type(e).__name__, e)
                raise
