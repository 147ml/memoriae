"""llm — 轻量级 LLM 文本调用基座（零依赖，只用标准库）

只管一件事：把一段 messages 稳定地变成一段正文（+ 工具调用）回来。
不管 agent 循环（loop.py 负责）、不管业务后处理。

设计立场
--------
1. 失败必须抛。空串只表示「模型确实回了空内容」，不能拿来冒充「调用失败」。
   上层要能区分「没有结果」和「坏掉了」——混淆两者会把失败静默当成空结果。
2. 流式 + 双闸超时。空闲 N 秒没有任何数据 = 卡死（上游挂起就这形态）；
   总时长 M 分钟 = 兜底（防「一直在吐但吐不完」）。非流式下超时值等于总用时，
   流式下才变成「两次数据的间隔」，两种语义差别很大。
3. 重试要分级。4xx 是配置/参数错，重试三次还是错，直接失败；
   429 是限流，退避要长（分钟级）；5xx 和网络抖动短退避即可。
4. provider 差异集中在 ProviderSpec。调用方不写 `if provider == "kimi"`。

典型用法
--------
    spec = ProviderSpec(name="my-provider",
                        base_url="https://api.example.com/v1",
                        api_key=os.environ["LLM_API_KEY"])
    r = chat(spec, "my-model", [{"role": "user", "content": "hello"}])
    print(r.content, r.usage.prompt_tokens)

    # 只想要字符串
    text = chat_text(spec, model, messages)

    # 要 JSON，带容错
    data = chat_json(spec, model, messages)
"""

from __future__ import annotations

import json
import logging
import random
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

__all__ = [
    "ProviderSpec", "Reply", "Usage",
    "LLMError", "LLMHTTPError", "LLMTimeout", "LLMEmpty", "LLMJSONError",
    "chat", "chat_text", "chat_json", "extract_json", "chat_chain",
]

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


# ── 异常 ─────────────────────────────────────────────────────────────

class LLMError(Exception):
    """所有调用失败的基类。字段带上下文，方便上层记日志。"""

    def __init__(self, message: str, *, provider: str = "", model: str = "",
                 status: int | None = None, body: str = ""):
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.status = status
        self.body = body


class LLMHTTPError(LLMError):
    """HTTP 层错误（带状态码）。"""


class LLMTimeout(LLMError):
    """空闲超时 / 总时长超时。"""


class LLMEmpty(LLMError):
    """调用成功但正文为空。注意：这和「失败」是两件事，由调用方决定怎么处理。"""


class LLMJSONError(LLMError):
    """期望 JSON 但解析不出来。"""


# ── 数据结构 ─────────────────────────────────────────────────────────

@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0


@dataclass
class Reply:
    content: str
    reasoning: str = ""
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = ""
    # OpenAI 格式的工具调用（流式下已按 index 归并拼成完整列表）：
    # [{"id": "...", "type": "function",
    #   "function": {"name": "...", "arguments": "<JSON 字符串>"}}]
    tool_calls: list[dict] = field(default_factory=list)

    @property
    def truncated(self) -> bool:
        """输出被 max_tokens 截断（tool_calls 的 arguments 会残缺，正文也会断）。"""
        return self.finish_reason == "length"


@dataclass
class ProviderSpec:
    """一个 provider 的差异点。

    thinking_style:
      - "auto"            有 reasoning_effort 才发，否则不发
      - "reasoning_effort" 强制发 reasoning_effort（DeepSeek 系）
      - "thinking"        发 thinking={"type":"enabled"/"disabled"}（部分厂商）
      - "none"            从不发
    max_tokens_key:
      绝大多数是 "max_tokens"；kimi-coding 是 "max_completion_tokens"
    temperature:
      非 None 时强制覆盖（比如 kimi 只接受 1）
    ssl_context:
      自定义 SSL context。部分企业网络的 HTTPS 扫描代理会重签上游证书，
      只用 certifi 会 CERTIFICATE_VERIFY_FAILED，需要传「certifi + 系统证书库」
      合并后的 context。
    proxy_url:
      显式代理（如 "http://127.0.0.1:7890"）。None = 走 urllib 默认（环境变量/系统）。
      要「按域名白名单决定是否走代理」请由调用方决定传不传。
    """
    name: str
    base_url: str
    api_key: str
    headers: dict = field(default_factory=dict)
    temperature: float | None = None
    max_tokens_key: str = "max_tokens"
    thinking_style: str = "auto"
    extra_body: dict = field(default_factory=dict)
    verify_ssl: bool = True
    ssl_context: object | None = None      # ssl.SSLContext
    proxy_url: str | None = None
    disable_proxy: bool = False            # True=强制直连（忽略环境/系统代理）
    # 兜底通道：主通道重试用尽仍失败时，改用它再跑一轮（fallback=None 表示不启用）
    fallback: object | None = None         # ProviderSpec | None
    fallback_model: str = ""
    alert_cmd: str = ""                    # 告警命令模板（notify.send_alert 用）

    @property
    def url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"


# ── 告警：切兜底 / 调用失败（推 alert_cmd）──────────────────
_ALERT_DEDUP_SECONDS = 600
_alert_last: dict[str, float] = {}


def _llm_error_brief(e: Exception) -> str:
    if isinstance(e, LLMTimeout):
        return f"超时（{str(e)[:120]}）"
    if isinstance(e, LLMEmpty):
        return f"无输出正文（{str(e)[:120]}）"
    if isinstance(e, LLMHTTPError):
        return f"HTTP {e.status}（{str(e)[:120]}）"
    if isinstance(e, LLMError):
        return f"{type(e).__name__}（{str(e)[:120]}）"
    return f"{type(e).__name__}: {str(e)[:120]}"


def _alert(spec: ProviderSpec, key: str, text: str) -> None:
    """发告警；同 key 在 _ALERT_DEDUP_SECONDS 内只发一次（防 loop 每轮失败刷屏）。"""
    now = time.time()
    if now - _alert_last.get(key, 0.0) < _ALERT_DEDUP_SECONDS:
        logger.info("[llm] 同类告警 %ds 内已发过，跳过（%s）", _ALERT_DEDUP_SECONDS, key)
        return
    _alert_last[key] = now
    try:
        try:
            from .notify import send_alert
        except ImportError:
            from notify import send_alert
        send_alert(text, getattr(spec, "alert_cmd", "") or "")
    except Exception:
        logger.exception("[llm] 告警发送失败（不影响主流程）")


# ── 主入口 ───────────────────────────────────────────────────────────

def chat(
    spec: ProviderSpec,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int | None = None,
    temperature: float = 0,
    reasoning_effort: str | None = None,
    idle_timeout: float = 180.0,
    total_timeout: float = 3600.0,
    retries: int = 3,
    cost_sink=None,
    extra_body: dict | None = None,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
) -> Reply:
    """流式调用（统一入口）。

    - 未配兜底（spec.fallback=None）：重试用尽仍失败 → 推一条错误告警（超时/空正文/HTTP…）；
    - 配了兜底：主模型失败 → 自动改走兜底模型再试一轮，成功推「已切换到兜底模型」，
      兜底也失败推「都失败」。
    告警发到 spec.alert_cmd，同 key 10 分钟内只发一次。
    """
    if spec.name == "mock":
        return _mock_reply(messages, max_tokens or 0)

    def _call(spec_: ProviderSpec, model_: str) -> Reply:
        return _chat_with_retries(
            spec_, model_, messages,
            max_tokens=max_tokens, temperature=temperature,
            reasoning_effort=reasoning_effort, idle_timeout=idle_timeout,
            total_timeout=total_timeout, retries=retries, cost_sink=cost_sink,
            extra_body=extra_body, tools=tools, tool_choice=tool_choice,
        )

    try:
        return _call(spec, model)
    except LLMError as e:
        fb = getattr(spec, "fallback", None)
        if fb is None:
            _alert(spec, f"error:{spec.name}:{type(e).__name__}",
                   f"白泽 LLM 调用失败：{_llm_error_brief(e)}\n模型：{model}")
            raise
        fb_model = getattr(spec, "fallback_model", "") or model
        try:
            reply = _call(fb, fb_model)
        except LLMError as e2:
            _alert(spec, f"error:{spec.name}:{type(e).__name__}+{type(e2).__name__}",
                   f"白泽 LLM 调用失败（主模型和兜底都失败）\n"
                   f"主模型 {model}：{_llm_error_brief(e)}\n"
                   f"兜底 {fb_model}：{_llm_error_brief(e2)}")
            raise e2
        _alert(spec, f"switch:{spec.name}:{type(e).__name__}",
               f"白泽已切换到兜底模型：{fb_model}\n"
               f"主模型 {model} 失败：{_llm_error_brief(e)}")
        return reply


def _chat_with_retries(
    spec: ProviderSpec,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int | None = None,
    temperature: float = 0,
    reasoning_effort: str | None = None,
    idle_timeout: float = 180.0,
    total_timeout: float = 3600.0,
    retries: int = 3,
    cost_sink=None,
    extra_body: dict | None = None,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
) -> Reply:
    """流式调用，返回 Reply。失败抛 LLMError 子类，绝不返回空 Reply。

    idle_timeout  连续多久没数据算卡死（秒）
    total_timeout 单次调用总时长兜底（秒）
    retries       总尝试次数（含首次）
    cost_sink     fn(provider, model, usage)，用于记账，异常会被吞掉
    tools         OpenAI 格式的工具定义；None = 完全不发该字段（行为与旧版一致）
    tool_choice   "auto" / "none" / {"type":"function",...}
    """
    if spec.name == "mock":
        return _mock_reply(messages, max_tokens or 0)

    _in_chars = sum(len(str(m.get("content") or "")) for m in messages)
    last: LLMError | None = None
    for attempt in range(max(1, retries)):
        attempt_start = time.monotonic()
        try:
            reply = _once(
                spec, model, messages,
                max_tokens=max_tokens, temperature=temperature,
                reasoning_effort=reasoning_effort,
                idle_timeout=idle_timeout, total_timeout=total_timeout,
                extra_body=extra_body,
                tools=tools, tool_choice=tool_choice,
            )
            # 空正文（且没调工具）算失败：原来直接 return，LLMEmpty 在 chat_text 才抛、
            # 不在重试循环里 = 零重试。现在纳入重试（并会走兜底）。
            if not (reply.content or "").strip() and not reply.tool_calls:
                raise LLMEmpty(
                    f"空正文 finish={reply.finish_reason or '-'} "
                    f"reasoning={len(reply.reasoning)}字",
                    provider=spec.name, model=model)
            if cost_sink:
                try:
                    cost_sink(spec.name, model, reply.usage)
                except Exception:
                    pass  # 记账失败不能影响主流程
            logger.info(
                "[llm] ✓ %s/%s 第%d/%d次 耗时=%.1fs 输入=%d字 max_tokens=%s 输出=%d字 "
                "reasoning=%d字 finish=%s",
                spec.name, model, attempt + 1, retries, time.monotonic() - attempt_start,
                _in_chars, max_tokens if max_tokens else "-",
                len(reply.content), len(reply.reasoning), reply.finish_reason or "-")
            return reply
        except LLMHTTPError as e:
            last = e
            logger.warning(
                "[llm] ✗ %s/%s 第%d/%d次失败 耗时=%.1fs 类型=%s %s",
                spec.name, model, attempt + 1, retries, time.monotonic() - attempt_start,
                type(e).__name__, str(e)[:150])
            # 4xx（429 除外）是配置/参数问题，重试没有意义
            if e.status is not None and 400 <= e.status < 500 and e.status != 429:
                raise
            if attempt == retries - 1:
                break
            wait = (45 * (attempt + 1) + random.randint(0, 10)
                    if e.status == 429 else 5 * (attempt + 1))
            time.sleep(wait)
        except (LLMTimeout, LLMEmpty, urllib.error.URLError, OSError) as e:
            last = e if isinstance(e, LLMError) else LLMError(
                f"{type(e).__name__}: {e}", provider=spec.name, model=model)
            logger.warning(
                "[llm] ✗ %s/%s 第%d/%d次失败 耗时=%.1fs 类型=%s %s",
                spec.name, model, attempt + 1, retries, time.monotonic() - attempt_start,
                type(e).__name__, str(e)[:150])
            if attempt == retries - 1:
                break
            time.sleep(5 * (attempt + 1))

    logger.error("[llm] 最终失败 %s/%s 共%d次 类型=%s 最后错误=%s",
                 spec.name, model, retries,
                 type(last).__name__ if last else "-",
                 (str(last)[:200] if last else "-"))
    try:
        try:
            from .health import bump
        except ImportError:
            from health import bump
        if isinstance(last, LLMTimeout):
            bump("timeout")
        elif isinstance(last, LLMEmpty):
            bump("empty")
        elif isinstance(last, LLMHTTPError):
            bump("http")
        else:
            bump("llm_other")
    except Exception:
        pass
    raise last or LLMError("unknown failure", provider=spec.name, model=model)


def chat_text(spec: ProviderSpec, model: str, messages: list[dict], **kw) -> str:
    """只要正文。空正文抛 LLMEmpty（可选 allow_empty=True 返回空串）。"""
    allow_empty = kw.pop("allow_empty", False)
    reply = chat(spec, model, messages, **kw)
    if not reply.content and not allow_empty:
        logger.error("[llm] 空正文 %s/%s finish=%s reasoning=%d字 usage=in%d/out%d",
                     spec.name, model, reply.finish_reason or "-",
                     len(reply.reasoning),
                     reply.usage.prompt_tokens, reply.usage.completion_tokens)
        raise LLMEmpty("模型返回空正文", provider=spec.name, model=model)
    return reply.content


def chat_chain(targets: list[tuple[ProviderSpec, str]], messages: list[dict], **kw) -> Reply:
    """按顺序尝试多条线路，全部失败才抛。targets = [(spec, model), ...]"""
    last: Exception | None = None
    for spec, model in targets:
        try:
            return chat(spec, model, messages, **kw)
        except Exception as e:
            last = e
            continue
    raise LLMError(f"全部线路失败: {last}")


# ── 单次调用（流式解析）─────────────────────────────────────────────

def _once(
    spec: ProviderSpec,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int | None,
    temperature: float,
    reasoning_effort: str | None,
    idle_timeout: float,
    total_timeout: float,
    extra_body: dict | None,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
) -> Reply:
    body: dict = {
        "model": model,
        "messages": messages,
        "stream": True,
        "temperature": spec.temperature if spec.temperature is not None else temperature,
    }
    if max_tokens:
        body[spec.max_tokens_key] = max_tokens
    # 工具：非空才发。None/[] 时 body 与旧版逐字节一致。
    if tools:
        body["tools"] = tools
    if tool_choice:
        body["tool_choice"] = tool_choice

    # 思考开关：不同厂商三套写法，别同时发
    if spec.thinking_style == "reasoning_effort":
        body["reasoning_effort"] = reasoning_effort or "high"
    elif spec.thinking_style == "thinking":
        body["thinking"] = {"type": "enabled" if reasoning_effort else "disabled"}
    elif spec.thinking_style == "auto" and reasoning_effort:
        body["reasoning_effort"] = reasoning_effort

    merged_extra = dict(spec.extra_body)
    if extra_body:
        merged_extra.update(extra_body)
    if merged_extra:
        # opencode-go 这类中转要求 thinking 走 extra_body
        body["extra_body"] = merged_extra

    headers = {
        "Authorization": "Bearer " + spec.api_key,
        "Content-Type": "application/json",
        "User-Agent": UA,
    }
    headers.update(spec.headers or {})

    req = urllib.request.Request(
        spec.url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
    )

    # SSL：优先用调用方给的 context（证书被重签的场景需要合并系统证书库）
    if spec.ssl_context is not None:
        ctx = spec.ssl_context
    elif not spec.verify_ssl:
        ctx = ssl._create_unverified_context()
    else:
        ctx = None

    # 代理：显式给了才用；disable_proxy 强制直连；都没设就交给 urllib 默认（环境变量/系统）
    if spec.proxy_url or spec.disable_proxy:
        if spec.proxy_url:
            handlers = [urllib.request.ProxyHandler(
                {"http": spec.proxy_url, "https": spec.proxy_url})]
        else:
            handlers = [urllib.request.ProxyHandler({})]   # 空 dict = 不走任何代理
        handlers.append(urllib.request.HTTPSHandler(context=ctx) if ctx
                        else urllib.request.HTTPSHandler())
        _opener = urllib.request.build_opener(*handlers)
        _open = lambda r, t: _opener.open(r, timeout=t)  # noqa: E731
    else:
        _open = lambda r, t: urllib.request.urlopen(r, timeout=t, context=ctx)  # noqa: E731

    start = time.monotonic()
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_acc: dict[int, dict] = {}
    usage = Usage()
    finish_reason = ""
    got_any = False
    raw_lines: list[str] = []

    try:
        with _open(req, idle_timeout) as resp:
            for raw in resp:
                if time.monotonic() - start > total_timeout:
                    raise LLMTimeout(
                        f"总时长超过 {total_timeout:.0f}s", provider=spec.name, model=model)
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                raw_lines.append(line)
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = _parse_usage(chunk["usage"])
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    content_parts.append(delta["content"])
                    got_any = True
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                    got_any = True
                if delta.get("tool_calls"):
                    _merge_tool_call_delta(tool_calls_acc, delta["tool_calls"])
                    got_any = True
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:500]
        logger.warning("[llm] 单次失败 provider=%s model=%s 耗时=%.1fs 类型=HTTPError status=%s body=%r",
                       spec.name, model, time.monotonic() - start, e.code, detail[:200])
        raise LLMHTTPError(
            f"HTTP {e.code} {spec.name}/{model}: {detail}",
            provider=spec.name, model=model, status=e.code, body=detail) from e
    except TimeoutError as e:
        logger.warning("[llm] 单次失败 provider=%s model=%s 耗时=%.1fs 类型=空闲超时 idle_timeout=%.0fs",
                       spec.name, model, time.monotonic() - start, idle_timeout)
        raise LLMTimeout(
            f"空闲超时（{idle_timeout:.0f}s 无数据）{spec.name}/{model}",
            provider=spec.name, model=model) from e

    # 服务端忽略 stream 参数、直接回整包 JSON 时的兜底
    if not got_any:
        whole = "\n".join(raw_lines)
        if whole:
            try:
                data = json.loads(whole)
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                _fallback_usage = _parse_usage(data.get("usage") or {})
                logger.debug(
                    "[llm] 单次完成 provider=%s model=%s 耗时=%.1fs finish=%s "
                    "content=%d字 reasoning=%d字 tool_calls=%d got_any=%s raw_lines=%d "
                    "usage=in%d/out%d/cache%d（整包JSON兜底）",
                    spec.name, model, time.monotonic() - start,
                    (choice.get("finish_reason") or "") or "-",
                    len(msg.get("content") or ""),
                    len(msg.get("reasoning_content") or ""),
                    len(msg.get("tool_calls") or []),
                    got_any, len(raw_lines),
                    _fallback_usage.prompt_tokens,
                    _fallback_usage.completion_tokens,
                    _fallback_usage.cache_hit_tokens)
                return Reply(
                    content=msg.get("content") or "",
                    reasoning=msg.get("reasoning_content") or "",
                    usage=_parse_usage(data.get("usage") or {}),
                    finish_reason=choice.get("finish_reason") or "",
                    tool_calls=msg.get("tool_calls") or [],
                )
            except Exception:
                pass

    logger.debug(
        "[llm] 单次完成 provider=%s model=%s 耗时=%.1fs finish=%s "
        "content=%d字 reasoning=%d字 tool_calls=%d got_any=%s raw_lines=%d "
        "usage=in%d/out%d/cache%d",
        spec.name, model, time.monotonic() - start, finish_reason or "-",
        sum(len(p) for p in content_parts),
        sum(len(p) for p in reasoning_parts),
        len(tool_calls_acc), got_any, len(raw_lines),
        usage.prompt_tokens, usage.completion_tokens, usage.cache_hit_tokens)
    return Reply(
        content="".join(content_parts),
        reasoning="".join(reasoning_parts),
        usage=usage,
        finish_reason=finish_reason,
        tool_calls=[tool_calls_acc[i] for i in sorted(tool_calls_acc)],
    )


# ── JSON 容错 ────────────────────────────────────────────────────────

def extract_json(text: str) -> dict | list:
    """从可能带 ```json 包裹、前后有多余话的文本里抠出 JSON。

    解析不出来抛 LLMJSONError——不要返回 {} 冒充成功。
    """
    if not text or not text.strip():
        raise LLMJSONError("空文本无法解析 JSON")
    s = text.strip()

    if s.startswith("```"):
        # ```json\n{...}\n```
        first_nl = s.find("\n")
        if first_nl != -1:
            s = s[first_nl + 1:]
        if s.endswith("```"):
            s = s[:-3]
        s = s.strip()

    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # 抠第一个 { 到最后一个 }（或 [ ]）
    for opener, closer in (("{", "}"), ("[", "]")):
        a, b = s.find(opener), s.rfind(closer)
        if a != -1 and b > a:
            try:
                return json.loads(s[a:b + 1])
            except json.JSONDecodeError:
                continue

    raise LLMJSONError(f"无法解析 JSON：{text[:200]!r}")


def chat_json(
    spec: ProviderSpec,
    model: str,
    messages: list[dict],
    *,
    retries: int = 2,
    **kw,
) -> dict | list:
    """要 JSON 的调用：解析失败会重试（模型偶发输出破损），最终仍失败抛 LLMJSONError。"""
    last: Exception | None = None
    for _ in range(max(1, retries)):
        reply = chat(spec, model, messages, **kw)
        try:
            return extract_json(reply.content)
        except LLMJSONError as e:
            last = e
            continue
    raise LLMJSONError(f"连续 {retries} 次无法解析 JSON：{last}")


# ── 内部工具 ─────────────────────────────────────────────────────────

def _merge_tool_call_delta(acc: dict[int, dict], delta_calls: list) -> None:
    """把流式 ``delta.tool_calls`` 按 index 归并成完整工具调用。

    id / name 一般只在首片下发，arguments 逐片拼接；也有中转每片都重发 index
    却不带 id。所以 id / type 只在非空时覆盖，name / arguments 一律累加。
    """
    for pos, tc in enumerate(delta_calls or []):
        if not isinstance(tc, dict):
            continue
        idx = tc.get("index")
        if idx is None:
            idx = pos
        slot = acc.setdefault(int(idx), {
            "id": "", "type": "function",
            "function": {"name": "", "arguments": ""},
        })
        if tc.get("id"):
            slot["id"] = tc["id"]
        if tc.get("type"):
            slot["type"] = tc["type"]
        fn = tc.get("function") or {}
        if fn.get("name"):
            slot["function"]["name"] += fn["name"]
        if fn.get("arguments"):
            slot["function"]["arguments"] += fn["arguments"]


def _parse_usage(u: dict) -> Usage:
    """兼容两种缓存字段：DeepSeek 用 prompt_cache_hit/miss_tokens，OpenAI 系在 details.cached_tokens。"""
    u = u or {}
    hit = u.get("prompt_cache_hit_tokens")
    miss = u.get("prompt_cache_miss_tokens")
    if hit is None:
        details = u.get("prompt_tokens_details") or {}
        hit = details.get("cached_tokens") or 0
        pt = u.get("prompt_tokens", 0) or 0
        miss = pt - int(hit) if pt and hit else 0
    return Usage(
        prompt_tokens=u.get("prompt_tokens", 0) or 0,
        completion_tokens=u.get("completion_tokens", 0) or 0,
        cache_hit_tokens=int(hit or 0),
        cache_miss_tokens=int(miss or 0),
    )


def _mock_reply(messages: list[dict], max_tokens: int) -> Reply:
    """无 key 环境跑通流程用。回一句确定性文本。"""
    tail = messages[-1]["content"] if messages else ""
    return Reply(content=f"[mock] {tail[:200]}",
                 usage=Usage(prompt_tokens=len(str(tail)) // 2, completion_tokens=8),
                 finish_reason="stop")
