"""Memoriae configuration — reads from config.yaml or env vars."""

from dataclasses import dataclass, field
import logging
import os

logger = logging.getLogger(__name__)


def _as_bool(value, default: bool = False) -> bool:
    """宽松解析布尔值：兼容 yaml 里的 true/false 和字符串 "false"/"0"/"off"。

    单独拎出来是因为 from_yaml 的通用分支用 ``type(getattr(cfg, f))(raw)``，
    对 bool 字段会踩 ``bool("false") is True`` 的坑。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "yes", "on", "1", "y"):
        return True
    if text in ("false", "no", "off", "0", "n", ""):
        return False
    logger.warning("无法解析布尔值 %r，沿用默认 %s", value, default)
    return default


@dataclass
class MemoriaeConfig:
    # DB connection
    dsn: str = "postgresql://postgres@localhost:5432/memoriae_db"
    pool_min: int = 1
    pool_max: int = 3
    connect_timeout: int = 5

    # Embedding
    zhipu_api_key: str = ""
    embedding_timeout: int = 10
    embedding_max_retries: int = 2

    # Extraction (LLM)
    extraction_model: str = "deepseek-chat"
    extraction_base_url: str = "https://api.deepseek.com/v1"
    extraction_api_key: str = ""
    # 思考档位（DeepSeek 系 reasoning_effort：low/high/max）。
    # max 实测会随机想 8~22 万字撑爆 65536 输出预算 → 空正文；默认 high（官方默认档）。
    reasoning_effort: str = "high"
    # 兜底通道：主模型重试用尽仍失败时自动切过去（空 = 不启用）
    fallback_base_url: str = ""
    fallback_model: str = ""
    fallback_api_key: str = ""
    llm_timeout: int = 120
    llm_max_retries: int = 1

    # Prefetch / search
    enable_prefetch: bool = True
    # 默认 False：prefetch 有 8 秒硬预算，开 LLM 摘要一超时整轮注入作废。
    # 原来默认 True：yaml 读不到时会回落成开启，摘要一超时整轮注入就作废。
    prefetch_summarize: bool = False
    prefetch_distance_threshold: float = 0.4
    prefetch_limit: int = 3
    prefetch_max_chars: int = 400
    # 告警命令模板（可选）。末尾参数写 {text} 时替换为消息正文；留空则只记日志。
    # 例：alert_cmd: "curl -s -X POST https://example.com/alert -d {text}"
    alert_cmd: str = ""

    # 检索融合后的去重
    keyword_backend: str = "bm25"     # "bm25"=中文双字切分+BM25；"like"=旧的整句 LIKE（回退用）
    mmr_enabled: bool = True          # 注入前是否做 MMR 去重重排
    mmr_lambda: float = 0.65          # 0=最求多样，1=纯按相关度（等于不重排）

    # Consolidation
    enable_full_rebuild: bool = False
    consolidation_max_evidence: int = 50
    # 整理环节多轮工具循环：开着模型可以先查库核对再交卷；关掉就退回单次调用
    consolidate_loop_enabled: bool = True
    consolidate_loop_max_rounds: int = 30

    # Entity resolution
    entity_similarity_threshold: float = 0.1   # 写侧向量距离：低于它算同一实体（实际极严，等价不合并）
    entity_candidate_distance: float = 0.30    # fact 向量召回候选实体的距离门槛（实体名级实测 0.25，fact 文本更长取 0.30）
    entity_candidate_topk: int = 5             # 每条 fact 最多给 LLM 几个候选

    # 读侧图谱实体匹配（字面 + 向量混合）
    graph_entity_trigram: float = 0.15         # similarity(name, query) 的下限
    graph_entity_distance: float = 0.33        # query 向量 → 实体余弦距离的上限
    graph_entity_topk: int = 3                 # 向量路最多取几个实体

    # 归纳层
    insight_enabled: bool = True
    insight_min_new_observations: int = 20     # 水位之后新增观察达到这个数才调 LLM
    insight_min_group: int = 3                 # 同一实体至少几条观察才合成

    # kb_query
    graph_traversal_depth: int = 2
    kb_query_top_k: int = 5
    rrf_k: int = 60

    @classmethod
    def from_yaml(cls, yaml_path: str = "") -> "MemoriaeConfig":
        """Read from config.yaml (memory.memoriae section). Falls back to env/defaults."""
        cfg = cls()  # start with defaults

        # Try to read config.yaml
        import yaml
        paths = [yaml_path] if yaml_path else [
            os.path.expanduser("~/.hermes/config.yaml"),
            os.path.expanduser("~/.hermes/hermes-agent/config.yaml"),
        ]
        # Windows: Hermes home 在 AppData\Local\hermes（~/.hermes 下没有 config.yaml）
        _local = os.environ.get("LOCALAPPDATA", "")
        if _local:
            paths.append(os.path.join(_local, "hermes", "config.yaml"))
        raw = {}
        for p in paths:
            if not os.path.exists(p):
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            except Exception:
                logger.warning(f"读取 {p} 失败，跳过")
                continue
            section = data.get("memory", {}).get("memoriae", {}) or {}
            # 只有真的读到 memoriae 段才算命中；否则继续往后找
            # （候选路径可能存在但只有空壳，直接 break 会读不到真实配置）
            if section:
                raw = section
                break

        # Override from env
        if os.environ.get("MEMORIAE_DSN"):
            raw["dsn"] = os.environ["MEMORIAE_DSN"]

        # Apply non-empty values
        for field_name in [
            "dsn", "pool_min", "pool_max", "connect_timeout",
            "zhipu_api_key", "embedding_timeout", "embedding_max_retries",
            "extraction_model", "extraction_base_url", "extraction_api_key",
            "reasoning_effort",
            "fallback_base_url", "fallback_model", "fallback_api_key",
            "llm_timeout", "llm_max_retries",
            "enable_prefetch", "prefetch_summarize",
            "prefetch_distance_threshold", "prefetch_limit", "prefetch_max_chars",
            "alert_cmd",
            "enable_full_rebuild", "consolidation_max_evidence",
            "consolidate_loop_enabled", "consolidate_loop_max_rounds",
            "entity_similarity_threshold",
            "entity_candidate_distance", "entity_candidate_topk",
            "graph_entity_trigram", "graph_entity_distance", "graph_entity_topk",
            "insight_enabled", "insight_min_new_observations", "insight_min_group",
            "graph_traversal_depth", "kb_query_top_k", "rrf_k",
            "keyword_backend", "mmr_lambda",
        ]:
            if field_name in raw and raw[field_name] not in (None, ""):
                setattr(cfg, field_name, type(getattr(cfg, field_name))(raw[field_name]))

        # 布尔字段必须单独走这里：上面那句用 type(...)(raw)，而 bool("false")
        # 是 True —— yaml 里写 false 反而会把它打开。字符串按常见写法认。
        if "mmr_enabled" in raw and raw["mmr_enabled"] not in (None, ""):
            cfg.mmr_enabled = _as_bool(raw["mmr_enabled"], cfg.mmr_enabled)

        # Resolve API keys: read .env directly, then fallback to env var
        # 多个候选位置里可能有不含目标 key 的空壳文件，单取第一个存在的会拿不到
        # key —— 合并读全部候选。
        _env_candidates = [os.path.expanduser("~/.hermes/.env")]
        _local_appdata = os.environ.get("LOCALAPPDATA", "")
        if _local_appdata:
            _env_candidates.append(os.path.join(_local_appdata, "hermes", ".env"))
        _env_vars = {}
        for _p in _env_candidates:
            if not os.path.exists(_p):
                continue
            try:
                with open(_p, encoding="utf-8") as _f:
                    for _line in _f:
                        _line = _line.strip()
                        if _line and not _line.startswith("#") and "=" in _line:
                            _k, _v = _line.split("=", 1)
                            _env_vars[_k.strip()] = _v.strip().strip("\"'")
            except Exception:
                logger.warning(f"读取 {_p} 失败，跳过")
                continue
        cfg.zhipu_api_key = cfg.zhipu_api_key or _env_vars.get("ZHIPU_API_KEY", "") or os.environ.get("ZHIPU_API_KEY", "")
        # 提取模型走哪个端点就用哪家的 key（端点可在 opencode-go / DeepSeek 官方之间切，
        # key 不能写死，否则会把 A 家的 key 发到 B 家，直接 401）。
        def _env_key_for(base_url: str) -> str:
            _base = (base_url or "").lower()
            if "commandcode.ai" in _base:
                _key_names = ("COMMANDCODE_API_KEY",)
            elif "opencode.ai" in _base:
                _key_names = ("OPENCODE_GO_API_KEY", "DEEPSEEK_API_KEY")
            elif "deepseek.com" in _base:
                _key_names = ("DEEPSEEK_API_KEY", "OPENCODE_GO_API_KEY")
            else:
                _key_names = ("OPENCODE_GO_API_KEY", "DEEPSEEK_API_KEY")
            for _name in _key_names:
                _k = _env_vars.get(_name, "") or os.environ.get(_name, "")
                if _k:
                    return _k
            return ""

        cfg.extraction_api_key = cfg.extraction_api_key or _env_key_for(cfg.extraction_base_url)
        if cfg.fallback_base_url and not cfg.fallback_api_key:
            cfg.fallback_api_key = _env_key_for(cfg.fallback_base_url)

        return cfg


# Singleton
_config: MemoriaeConfig | None = None


def get_config() -> MemoriaeConfig:
    global _config
    if _config is None:
        _config = MemoriaeConfig.from_yaml()
    return _config


def get_dsn_dict() -> dict:
    """返回连接参数字典（运维脚本与测试复用）。

    来源与 MemoriaeConfig.from_yaml 一致：MEMORIAE_DSN 环境变量 >
    config.yaml 的 memory.memoriae.dsn > 默认值。可直接 **kwargs 给
    psycopg2.connect；未给出的字段由 libpq 按标准环境变量 / pgpass 补齐。
    """
    from psycopg2.extensions import parse_dsn

    return parse_dsn(get_config().dsn)
