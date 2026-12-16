"""Memoriae (白泽) — Hermes MemoryProvider plugin.

PostgreSQL + pgvector knowledge base.
"""

import logging
import json
import os
import threading
import time

from agent.memory_provider import MemoryProvider

logger = logging.getLogger(__name__)

# ── deferred imports (loaded in initialize) ──────────────────────────

_db_module = None
_config_module = None
_embedding_module = None
_extraction_module = None
_consolidation_module = None
_retrieval_module = None
_engine_module = None
_insight_module = None
_llm_module = None


def _lazy_import(name: str):
    """Import a module from this package on demand."""
    import importlib
    return importlib.import_module(f".{name}", __package__)


def _build_ssl_context():
    """证书校验用「certifi + 系统证书库」合并 context。

    部分企业网络的 HTTPS 扫描代理会把上游证书重签成它自己的根证书，
    certifi 自带根里没有它 → 默认 verify=True 直接 CERTIFICATE_VERIFY_FAILED。
    系统证书库里有该根证书，两者合并即可，校验强度不低于只用 certifi。
    """
    import ssl

    import certifi

    ctx = ssl.create_default_context(cafile=certifi.where())
    try:
        ctx.load_default_certs()  # Windows 上加载系统 ROOT/CA 存储
    except Exception:
        pass
    return ctx


def _resolve_proxy(base_url: str) -> str | None:
    """按 Hermes 的 http_proxy 白名单决定这个 base_url 走不走代理。

    返回三种值：
      - 代理地址（如 http://127.0.0.1:7890）→ 走代理
      - "direct" → 强制直连（白名单没命中 / 开关关掉了）
      - None     → 配置读不出来，交给 urllib 默认行为
    """
    try:
        import urllib.request

        import yaml

        candidates = [os.path.expanduser("~/.hermes/config.yaml")]
        _la = os.environ.get("LOCALAPPDATA", "")
        if _la:
            candidates.append(os.path.join(_la, "hermes", "config.yaml"))

        cfg = {}
        for path in candidates:
            if not os.path.exists(path):
                continue
            try:
                data = yaml.safe_load(open(path, encoding="utf-8")) or {}
            except Exception:
                continue
            section = data.get("http_proxy") or {}
            if section:
                cfg = section
                break

        if not cfg.get("enabled"):
            return "direct"

        whitelist = [d.strip() for d in str(cfg.get("whitelist", "")).split(",") if d.strip()]
        if whitelist and not any(base_url.rstrip("/").endswith(d) for d in whitelist):
            return "direct"

        url = (cfg.get("url") or "").strip()
        if url:
            return url
        proxies = urllib.request.getproxies()
        addr = proxies.get("https") or proxies.get("http")
        return addr or "direct"
    except Exception:
        logger.debug("解析 http_proxy 失败，交给 urllib 默认", exc_info=True)
        return None


def register(ctx):
    """Hermes plugin entry point."""
    ctx.register_memory_provider(MemoriaeMemoryProvider())


class MemoriaeMemoryProvider(MemoryProvider):
    """Memory provider backed by PostgreSQL + pgvector."""

    name = "memoriae"

    def __init__(self):
        self._pool = None   # MemoriaeDB instance
        self._config = None  # MemoriaeConfig
        self._engine = None  # MemoriaeEngine
        self._embedding = None
        self._llm_spec = None
        self._session_id: str = ""

    # ── lifecycle ───────────────────────────────────────────────────

    def is_available(self) -> bool:
        try:
            import psycopg2  # noqa: F401
            return True
        except ImportError:
            return False

    def initialize(self, session_id: str, **kwargs) -> None:
        global _db_module, _config_module, _embedding_module
        global _extraction_module, _consolidation_module, _retrieval_module
        global _engine_module, _insight_module, _llm_module

        # Lazy-load our package modules
        _config_module = _config_module or _lazy_import("config")
        _db_module = _db_module or _lazy_import("db")
        _embedding_module = _embedding_module or _lazy_import("embedding")
        _extraction_module = _extraction_module or _lazy_import("extraction")
        _consolidation_module = _consolidation_module or _lazy_import("consolidation")
        _retrieval_module = _retrieval_module or _lazy_import("retrieval")
        _engine_module = _engine_module or _lazy_import("memoriae")
        _insight_module = _insight_module or _lazy_import("insight")
        _llm_module = _llm_module or _lazy_import("llm")

        self._session_id = session_id

        # Config
        self._config = _config_module.get_config()

        # DB pool + schema
        self._pool = _db_module.MemoriaeDB(
            dsn=self._config.dsn,
            minconn=self._config.pool_min,
            maxconn=self._config.pool_max,
            connect_timeout=self._config.connect_timeout,
        )
        self._pool.ensure_schema()
        logger.info("Memoriae schema applied")

        # 启动自愈：上个进程被强杀时可能留下批锁（finally 没来得及跑）。
        # 不清的话要等 30 分钟的 stale 周期，这期间新批全被挡。
        try:
            self._pool.clear_stale_lock_from_previous_process()
        except Exception:
            logger.exception("清理遗留批锁失败（不影响启动）")

        # Embedding
        self._embedding = _embedding_module.ZhipuEmbedding(
            api_key=self._config.zhipu_api_key,
            timeout=self._config.embedding_timeout,
        )

        # LLM spec —— 统一走 llm：流式 + 空闲/总时长双闸 + 分级重试
        import uuid
        _proxy = _resolve_proxy(self._config.extraction_base_url)
        self._llm_spec = _llm_module.ProviderSpec(
            name="memoriae",
            base_url=self._config.extraction_base_url,
            api_key=self._config.extraction_api_key,
            # opencode-go 要求每个会话一个稳定 ID（缺头 400）
            headers={"x-opencode-session": str(uuid.uuid4())},
            # DeepSeek 系用 reasoning_effort；三套 thinking 写法由 ProviderSpec 收敛
            thinking_style="reasoning_effort",
            # 部分网络环境的 HTTPS 扫描会重签上游证书，只用 certifi 会校验失败
            ssl_context=_build_ssl_context(),
            # 白名单命中走代理；没命中/开关关闭则强制直连
            proxy_url=None if _proxy in (None, "direct") else _proxy,
            disable_proxy=(_proxy == "direct"),
        )
        logger.info(
            "Memoriae LLM: %s @ %s (proxy=%s)",
            self._config.extraction_model,
            self._config.extraction_base_url,
            _proxy or "urllib-default",
        )

        # 告警：LLM 失败 / 切兜底都推 alert_cmd
        self._llm_spec.alert_cmd = getattr(self._config, "alert_cmd", "")

        # 兜底通道：主模型重试用尽仍失败时自动切过去（配了 base_url + model 才启用）
        _fb_base = (getattr(self._config, "fallback_base_url", "") or "").strip()
        _fb_model = (getattr(self._config, "fallback_model", "") or "").strip()
        if _fb_base and _fb_model:
            _fb_proxy = _resolve_proxy(_fb_base)
            self._llm_spec.fallback = _llm_module.ProviderSpec(
                name="memoriae-fallback",
                base_url=_fb_base,
                api_key=getattr(self._config, "fallback_api_key", ""),
                headers={"x-opencode-session": str(uuid.uuid4())},
                thinking_style="reasoning_effort",
                ssl_context=_build_ssl_context(),
                proxy_url=None if _fb_proxy in (None, "direct") else _fb_proxy,
                disable_proxy=(_fb_proxy == "direct"),
            )
            self._llm_spec.fallback_model = _fb_model
            logger.info("Memoriae LLM 兜底: %s @ %s (proxy=%s)",
                        _fb_model, _fb_base, _fb_proxy or "urllib-default")
        else:
            logger.info("Memoriae LLM 未配兜底通道（fallback_base_url / fallback_model 空）")

        # Engine (ties everything together)
        self._engine = _engine_module.MemoriaeEngine(
            db=self._pool,
            config=self._config,
            embedding=self._embedding,
            llm_spec=self._llm_spec,
        )

        # Extractor
        extractor = _extraction_module.FactExtractor(
            spec=self._llm_spec,
            model=self._config.extraction_model,
            reasoning_effort=getattr(self._config, "reasoning_effort", "high"),
        )
        self._engine.init_extractor(extractor)

        # Consolidation engine
        consolidation = _consolidation_module.ConsolidationEngine(
            db=self._pool,
            embedding=self._embedding,
            llm_spec=self._llm_spec,
            llm_model=self._config.extraction_model,
            config=self._config,
        )
        self._engine.init_consolidation(consolidation)

        # TEMPR searcher
        searcher = _retrieval_module.TEMPRSearcher(
            db=self._pool,
            embedding=self._embedding,
            config=self._config,
        )
        self._engine.init_searcher(searcher)

        # Insight engine（归纳层，离线跑在 batch 之后的独立线程里）
        insight = _insight_module.InsightEngine(
            db=self._pool,
            embedding=self._embedding,
            llm_spec=self._llm_spec,
            llm_model=self._config.extraction_model,
            config=self._config,
        )
        self._engine.init_insight(insight)

        logger.info("Memoriae memory provider initialized")

    def shutdown(self):
        if self._engine:
            self._engine.shutdown()

    # ── turn hooks ──────────────────────────────────────────────────

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if not self._engine:
            return ""
        return self._engine.prefetch(query)

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        if not self._engine:
            return
        self._engine.sync_turn(user_content, assistant_content)

    # ── tools ───────────────────────────────────────────────────────

    def get_tool_schemas(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "memoriae_query",
                    "description": "搜索白泽知识库（支持语义/关键词/图谱多路检索）",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "搜索查询；留空时按 entity_type 列清单",
                            },
                            "time_range": {
                                "type": "string",
                                "enum": ["all", "day", "week", "month"],
                                "description": "时间范围过滤（默认 all）",
                            },
                            "entity_type": {
                                "type": "string",
                                "description": "只看某类实体的记忆（如 project、tool、person）；query 留空时列该类型的实体，两者都空则列出所有类型",
                            },
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "memoriae_submit",
                    "description": "提交内容给白泽知识库，白泽通过LLM抽取流程判断是否入库",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "content": {
                                "type": "string",
                                "description": "要提交给白泽的知识内容。短文（约 400 字以内，一句话偏好、约定、踩坑）直接写原文；长文（政策文件、调研报告等）请整篇提交，系统会自动切到文档模式并分批整理，耗时可能数分钟。不用自己抽事实、不用分段。",
                            },
                        },
                        "required": ["content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "memoriae_queue",
                    "description": "暂停/恢复/查看白泽的后台队列消化（待处理对话的抽取、整理、归纳）。暂停后新对话仍照常入队，但不会被消化，直到恢复。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": ["pause", "resume", "status"],
                                "description": "pause=暂停队列消化；resume=恢复；status=查看当前状态与待处理条数",
                            },
                        },
                        "required": ["action"],
                    },
                },
            },
        ]

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if tool_name == "memoriae_query" and self._engine:
            return self._engine.kb_query(
                args.get("query", ""),
                args.get("time_range", "all"),
                args.get("entity_type", ""),
            )
        if tool_name == "memoriae_queue":
            if not self._engine:
                return json.dumps({"ok": False, "message": "白泽未初始化"}, ensure_ascii=False)
            return self._engine.queue_control(args.get("action", "status"))
        if tool_name == "memoriae_submit":
            if not self._engine:
                return json.dumps({"ok": False, "message": "白泽未初始化"}, ensure_ascii=False)
            # 用 submit_with_status 拿结构化状态：只取一句话会把「部分入库」
            # 和「重复提交被拒」都包成 ok=true，调用方无法区分。
            fn = getattr(self._engine, "submit_with_status", None)
            if fn is None:      # 引擎是旧版本（热重载边界）：退回单值接口
                return json.dumps({"ok": True, "status": "unknown",
                                   "message": self._engine.submit(args.get("content", ""))},
                                  ensure_ascii=False)
            status, message = fn(args.get("content", ""))
            return json.dumps({"ok": status == "ok", "status": status, "message": message},
                              ensure_ascii=False)
        raise NotImplementedError(f"Unknown tool: {tool_name}")

    # ── session ─────────────────────────────────────────────────────

    def on_session_switch(self, new_session_id: str, **kwargs) -> None:
        """Reset dedup state when user switches session or /new."""
        self._session_id = new_session_id
        if self._engine:
            self._engine.reset_session()
