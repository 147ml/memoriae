"""Insight engine — 把同一实体的一组观察离线合成「更高层的认识」。

设计要点：
- 离线跑（由 batch_process 结束后投递到独立线程），绝不进 prefetch 路径。
- 水位（kb_insight_state.last_observation_id）记录「归纳到第几条 observation.seq」，
  避免每批重复合成同一批观察、重复花 LLM 钱。
- 按实体分组，组内观察数达到门槛才合成；不够的组自然略过，不硬凑。
- 同一实体已有 insight 时原地更新，旧内容进 evolution（与 observation 同一口径）。
"""

import json
import logging
import os
import uuid
from collections import defaultdict
from datetime import datetime, timezone

try:
    from .llm import chat_text
except ImportError:  # 独立脚本加载（无包上下文）时走平铺导入
    from llm import chat_text

logger = logging.getLogger(__name__)

_INSIGHT_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "prompts", "insight.txt")

# 单组最多塞多少条观察给 LLM（防提示词无限膨胀）
_GROUP_OBS_LIMIT = 20
# 单次最多处理多少个实体组（防异常情况一次打太多 LLM 调用）
_MAX_GROUPS_PER_RUN = 10


class InsightEngine:
    """从 observations 归纳出 insights。"""

    def __init__(self, db, embedding, llm_spec, llm_model: str, config):
        self._db = db
        self._embedding = embedding
        self._llm_spec = llm_spec
        self._model = llm_model
        self._config = config
        self._prompt = open(_INSIGHT_PROMPT_PATH, encoding="utf-8").read()

    # ── 入口 ────────────────────────────────────────────────────────

    def maybe_run(self) -> int:
        """检查水位 → 够门槛就合成。返回本次写入/更新的 insight 条数。

        调用方负责 try/except（本方法内部也做了单组兜底，不会因一条失败中断整批）。
        """
        if not getattr(self._config, "insight_enabled", True):
            return 0

        watermark = self._read_watermark()
        rows = self._db.execute(
            """SELECT seq, id, content, entity_ids
               FROM kb_observations
               WHERE seq > %s AND content IS NOT NULL
               ORDER BY seq""",
            (watermark,),
        )
        if not rows:
            return 0

        min_new = int(getattr(self._config, "insight_min_new_observations", 20))
        if len(rows) < min_new:
            logger.debug(f"insight: 新增观察 {len(rows)} < 门槛 {min_new}，跳过")
            return 0

        new_watermark = max(int(r["seq"]) for r in rows)
        min_group = int(getattr(self._config, "insight_min_group", 3))

        # 按实体分组。同一个观察可能带多个实体，若原样放进每个组，
        # 会被重复送进 LLM 合成、重复付费。这里按「组大小降序」分配，
        # 每条观察只归入第一个（最大）组。
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            for eid in self._parse_uuid_array(r.get("entity_ids")):
                groups[eid].append(r)

        candidates: list[tuple[str, list[dict]]] = []
        used_obs: set[str] = set()
        for eid, lst in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            fresh = [o for o in lst if str(o["id"]) not in used_obs]
            if len(fresh) >= min_group:
                candidates.append((eid, fresh))
                used_obs.update(str(o["id"]) for o in fresh)
        candidates.sort(key=lambda x: -len(x[1]))
        all_candidates = candidates
        candidates = candidates[:_MAX_GROUPS_PER_RUN]

        if not candidates:
            logger.info(f"insight: 新增 {len(rows)} 条观察但没有实体组达到 {min_group} 条，仅推进水位")
            self._advance_watermark(new_watermark)
            return 0

        # 记录「没被完整处理」的最早 seq——水位只能停到它之前，
        # 否则失败的组 / 被上限截掉的组会永久跳过。
        cutoffs: list[int] = []

        # 被组数上限截掉的组
        for _eid, lst in all_candidates[_MAX_GROUPS_PER_RUN:]:
            cutoffs.append(min(int(o["seq"]) for o in lst))

        written = 0
        for eid, obs_list in candidates:
            # 组内被条数上限截掉的观察
            if len(obs_list) > _GROUP_OBS_LIMIT:
                cutoffs.append(min(int(o["seq"]) for o in obs_list[_GROUP_OBS_LIMIT:]))
            try:
                written += self._synthesize(eid, obs_list)
            except Exception:
                logger.exception(f"insight 合成失败（实体 {eid}，跳过该组）")
                cutoffs.append(min(int(o["seq"]) for o in obs_list))

        # 全部处理干净 → 推进到 new_watermark；否则停在最早未处理项之前
        target = new_watermark if not cutoffs else min(cutoffs) - 1
        self._advance_watermark(max(target, watermark))

        logger.info(f"insight: 处理 {len(candidates)} 组，写入/更新 {written} 条，水位 {max(target, watermark)}")
        return written

    # ── 水位 ────────────────────────────────────────────────────────

    def _read_watermark(self) -> int:
        rows = self._db.execute(
            "SELECT last_observation_id FROM kb_insight_state WHERE id = 1"
        )
        if not rows:
            return 0
        try:
            return int(rows[0]["last_observation_id"] or 0)
        except (TypeError, ValueError):
            return 0

    def _advance_watermark(self, seq: int) -> None:
        """条件推进水位：只前进不后退。并发两个归纳线程时不会互相覆盖或回退。"""
        self._db.execute(
            """UPDATE kb_insight_state
               SET last_observation_id = %s, last_run_at = NOW()
               WHERE id = 1 AND last_observation_id < %s""",
            (seq, seq),
        )

    # ── 合成 ────────────────────────────────────────────────────────

    def _synthesize(self, entity_id: str, obs_list: list[dict]) -> int:
        obs_list = obs_list[:_GROUP_OBS_LIMIT]
        lines = [f"{i}. {o['content']}" for i, o in enumerate(obs_list, 1)]
        prompt = self._prompt.replace("{observations_with_index}", "\n".join(lines))

        import time as _time

        data = None
        for attempt in range(2):
            try:
                raw = chat_text(
                    self._llm_spec, self._model,
                    [{"role": "user", "content": prompt}],
                    max_tokens=393216,
                    reasoning_effort=getattr(self._config, "reasoning_effort", "high"),
                )
                if not raw or not raw.strip():
                    raise ValueError("empty LLM response")
                raw = raw.strip()
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                    raw = raw.strip()
                data = json.loads(raw)
                break
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                if attempt < 1:
                    _time.sleep(2.0)
                    continue
                logger.warning(f"insight LLM 调用失败（实体 {entity_id}）: {e}")
                return 0

        insights = (data or {}).get("insights") or []
        if not isinstance(insights, list):
            logger.warning(f"insight 返回格式不对（实体 {entity_id}）")
            return 0

        written = 0
        for item in insights:
            if not isinstance(item, dict):
                continue
            text = (item.get("text") or "").strip()
            if not text:
                continue
            # source_obs_ids 是 1-based 序号，映射回真实 UUID
            src_ids = []
            for idx in (item.get("source_obs_ids") or []):
                try:
                    k = int(idx)
                except (TypeError, ValueError):
                    continue
                if 1 <= k <= len(obs_list):
                    src_ids.append(str(obs_list[k - 1]["id"]))
            if not src_ids:
                continue

            embedding = self._embedding.embed_one(text)
            entity_ids = self._parse_uuid_array([entity_id])
            self._upsert_insight(text, embedding, src_ids, entity_ids)
            written += 1
        return written

    def _upsert_insight(
        self,
        text: str,
        embedding: list[float],
        source_obs_ids: list[str],
        entity_ids: list[str],
    ) -> None:
        """同一实体已有 insight → 原地更新并留痕；否则新建。"""
        existing = []
        if entity_ids:
            existing = self._db.execute(
                """SELECT id, content, source_obs_ids FROM kb_insights
                   WHERE entity_ids && %s::uuid[]
                   ORDER BY updated_at DESC LIMIT 1""",
                (entity_ids,),
            )

        if existing:
            old = existing[0]
            # 证据链只增不减：新的来源合并进旧的，覆盖会丢掉历史出处
            old_sources = self._parse_uuid_array(old.get("source_obs_ids"))
            merged_sources = list(dict.fromkeys(old_sources + list(source_obs_ids)))
            history_entry = json.dumps([{
                "previous_content": old["content"],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }])
            self._db.execute(
                """UPDATE kb_insights
                   SET content = %s,
                       embedding = %s::vector,
                       source_obs_ids = %s::uuid[],
                       proof_count = %s,
                       evolution = COALESCE(evolution, '[]'::jsonb) || %s::jsonb,
                       updated_at = NOW()
                   WHERE id = %s""",
                (text, embedding, merged_sources, len(merged_sources),
                 history_entry, old["id"]),
            )
            return

        self._db.execute(
            """INSERT INTO kb_insights
               (bank_id, content, embedding, source_obs_ids, entity_ids, proof_count)
               VALUES ('default', %s, %s::vector, %s::uuid[], %s::uuid[], %s)""",
            (text, embedding, source_obs_ids, entity_ids, len(source_obs_ids)),
        )

    # ── 工具 ────────────────────────────────────────────────────────

    @staticmethod
    def _parse_uuid_array(raw) -> list[str]:
        """psycopg2 读 UUID[] 可能返回 '{uuid1,uuid2}' 字符串，统一成 list。"""
        if not raw:
            return []
        if isinstance(raw, str):
            cleaned = raw.strip("{}")
            return [u.strip() for u in cleaned.split(",") if u.strip()]
        out = []
        for u in raw:
            try:
                out.append(str(u))
            except Exception:
                continue
        return out
