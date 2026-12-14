"""TEMPR multi-strategy retriever for Memoriae knowledge base.

Search paths:
  1. Semantic (pgvector HNSW) over observations
  2. Keyword (中文双字切分 + BM25；可退回整句 LIKE)
  3. Graph traversal (entity co-occurrence, literal + vector hybrid)
  4. Insight (pgvector over kb_insights)
  5. Time filter

Results fused via Reciprocal Rank Fusion (RRF)，注入前可按 MMR 去重重排。
"""

from datetime import datetime, timedelta, timezone
import logging
import time

try:  # 包内导入
    from .bm25 import LexicalIndex
    from .lexical import mmr_select
except ImportError:  # 独立脚本/平铺导入
    from bm25 import LexicalIndex
    from lexical import mmr_select

logger = logging.getLogger(__name__)

# 关系一跳扩展的硬上限：每个实体最多 5 个邻居，扩展出来的观察不超过图谱路
# 单跳的 10 条量级（hop1/hop2 各自也是 LIMIT 10，总量口径保持一致）。
_RELATION_NEIGHBOR_PER_ENTITY = 5
_RELATION_EXPAND_LIMIT = 10


class TEMPRSearcher:
    """Multi-strategy search over kb_observations."""

    def __init__(self, db, embedding, config):
        self._db = db
        self._embedding = embedding
        self._config = config
        # 懒加载：构造时只建对象，第一次真正检索才去查库。
        # 构造发生在插件 initialize 里，那里不能承受一次表扫描。
        self._lexical_index = LexicalIndex(db, config)

    def search(self, query: str, time_range: str = "all",
               entity_type: str | None = None) -> list[dict]:
        """对外入口：自己算 query 向量再检索。"""
        query_emb = self._embedding.embed_one(query)
        return self.search_with_vector(query, query_emb, time_range, entity_type=entity_type)

    def search_with_vector(
        self,
        query: str,
        query_emb: list[float],
        time_range: str = "all",
        top_k: int | None = None,
        entity_type: str | None = None,
        mmr_limit: int | None = None,
    ) -> list[dict]:
        """用调用方已经算好的 query 向量检索，避免重复调 embedding API。

        prefetch 走这条：它每轮已经 embed 过一次，不能再 embed。
        top_k 由调用方决定（prefetch 要拿比注入条数更多的候选再截断）。
        entity_type 给了就只保留与该类型实体相关的观察。
        mmr_limit 给了且 config.mmr_enabled 时，RRF 之后按 MMR 重排并返回
        mmr_limit 条（调用方要去重窗口之后再重排，见 memoriae.prefetch）。

        注意：传了 mmr_limit 时不再套 top_k —— 重排结果就是最终条数。
        """
        t0 = time.monotonic()
        semantic = self._semantic_search(query_emb)
        keyword = self._keyword_search(query)
        graph = self._graph_traversal(query, query_emb)
        insights = self._insight_search(query_emb)
        logger.debug("[retrieval] 各路命中 向量=%d 字面=%d 关系=%d 洞察=%d",
                     len(semantic or []), len(keyword or []),
                     len(graph or []), len(insights or []))
        results = self._rrf_fusion(semantic, keyword, graph, insights)

        if entity_type:
            results = self._filter_by_type(results, entity_type)

        if time_range != "all":
            results = self._filter_by_time(results, time_range)

        if top_k is None:
            top_k = getattr(self._config, "kb_query_top_k", 5)

        # MMR 去重：放在 top_k 截断之前，候选池才是完整的 RRF 排序结果。
        # 调用方传了 mmr_limit 就必须自己去重窗口过滤后再调 —— 先截 3 条再
        # 被窗口挡掉 1 条就只剩 2 条，多样性选择必须在去重之后。
        if mmr_limit is not None and getattr(self._config, "mmr_enabled", True):
            results = mmr_select(
                results,
                limit=mmr_limit,
                lambda_mult=getattr(self._config, "mmr_lambda", 0.65),
                token_sets=self._lexical_index.token_set,
            )
        else:
            results = results[:top_k]

        logger.info("[retrieval] 检索完成 query=%d字 命中=%d条 耗时=%.0fms",
                    len(query or ""), len(results),
                    (time.monotonic() - t0) * 1000)
        return results

    def _filter_by_type(self, results: list[dict], entity_type: str) -> list[dict]:
        """只保留「涉及的实体里有这个类型」的观察。

        融合后再过滤：结果只有几十条，多一次查询可忽略；四路都统一生效，
        不必给每条检索 SQL 各加一遍 join。归纳条目（ins）没有实体信息，一并不保留。
        """
        try:
            ents = self._db.execute(
                """SELECT id FROM kb_entities
                   WHERE bank_id = 'default' AND entity_type = %s AND deleted_at IS NULL""",
                (entity_type,),
            )
            eids = [str(r["id"]) for r in ents]
            if not eids:
                return []
            obs_ids = [str(r["id"]) for r in results if r.get("source") == "obs"]
            if not obs_ids:
                return []
            hit = self._db.execute(
                """SELECT id FROM kb_observations
                   WHERE id = ANY(%s::uuid[]) AND entity_ids && %s::uuid[]""",
                (obs_ids, eids),
            )
            keep = {str(r["id"]) for r in hit}
            return [r for r in results
                    if r.get("source") == "obs" and str(r["id"]) in keep]
        except Exception:
            logger.exception("按类型过滤失败，退回不过滤")
            return results

    # ── search paths ─────────────────────────────────────────────────

    def _semantic_search(self, query_emb: list[float]) -> list[dict]:
        """HNSW cosine similarity search over observations."""
        threshold = self._config.prefetch_distance_threshold
        return self._db.execute(
            """SELECT id, content, 'observation' AS topic, 'obs' AS source, created_at,
                      (embedding <=> %s::vector) AS score
               FROM kb_observations WHERE embedding IS NOT NULL
                 AND embedding <=> %s::vector < %s
               ORDER BY score LIMIT 10""",
            (query_emb, query_emb, threshold),
        )

    def _keyword_search(self, query: str) -> list[dict]:
        """关键词路：默认走 BM25（中文双字切分），配置可退回整句 LIKE。

        整句 LIKE 对中文实际是死的（用户整条消息不会原样出现在观察里），
        保留它只是为了出问题时一行配置退回去：``keyword_backend: like``。
        """
        backend = (getattr(self._config, "keyword_backend", "bm25") or "bm25").lower()
        if backend == "like":
            return self._keyword_search_like(query)
        return self._lexical_index.search(query, limit=10)

    def _keyword_search_like(self, query: str) -> list[dict]:
        """旧实现（回退用）：整句 LIKE。中文整句命中率实测为 0，别当主路。"""
        like_pattern = f"%{query}%"
        return self._db.execute(
            """SELECT id, content, 'observation' AS topic, 'obs' AS source, created_at,
                      1.0 AS score
               FROM kb_observations WHERE content LIKE %s
               ORDER BY created_at DESC LIMIT 10""",
            (like_pattern,),
        )

    def _insight_search(self, query_emb: list[float]) -> list[dict]:
        """向量检索归纳层（kb_insights）。表不存在或出任何错都返回空，不影响其它路。"""
        try:
            threshold = getattr(self._config, "prefetch_distance_threshold", 0.35)
            return self._db.execute(
                """SELECT id, content, 'insight' AS topic, 'ins' AS source, created_at,
                          (embedding <=> %s::vector) AS score
                   FROM kb_insights
                   WHERE embedding IS NOT NULL
                     AND embedding <=> %s::vector < %s
                   ORDER BY score LIMIT 10""",
                (query_emb, query_emb, threshold),
            )
        except Exception:
            logger.exception("insight 检索失败，跳过该路")
            return []

    def _graph_traversal(self, query: str, query_emb: list[float] | None = None) -> list[dict]:
        """Find observations linked through shared entities (1-2 hops).

        实体匹配是混合式：字面 trigram（保稳定）+ query 向量近邻（补同义改写），
        两路取并集。向量复用调用方已算好的 query 向量，不额外调 API。
        """
        eids: list[str] = []

        # 1a) 字面路（实体名 + 别名）
        # 别名单独查一遍：实体被合并或改名后，老名字只留在别名表里，
        # 不查它就等于把合并后的入口丢了（查 Memoriae 摸不到白泽）。
        trigram_threshold = getattr(self._config, "graph_entity_trigram", 0.15)
        try:
            rows = self._db.execute(
                """SELECT id FROM kb_entities
                   WHERE similarity(name, %s) > %s
                     AND deleted_at IS NULL""",
                (query, trigram_threshold),
            )
            eids.extend(str(r["id"]) for r in rows)
            alias_rows = self._db.execute(
                """SELECT DISTINCT entity_id FROM kb_entity_alias
                   WHERE bank_id = 'default' AND invalidated_at IS NULL
                     AND (alias_name = %s OR similarity(alias_name, %s) > %s)""",
                (query, query, trigram_threshold),
            )
            eids.extend(str(r["entity_id"]) for r in alias_rows)
        except Exception:
            logger.exception("实体字面匹配失败，跳过该路")

        # 1b) 向量路（补充同义改写；复用现成 query 向量）
        if query_emb:
            try:
                v_threshold = getattr(self._config, "graph_entity_distance", 0.33)
                v_topk = getattr(self._config, "graph_entity_topk", 3)
                rows = self._db.execute(
                    """SELECT id, (embedding <=> %s::vector) AS distance
                       FROM kb_entities
                       WHERE embedding IS NOT NULL
                         AND deleted_at IS NULL
                         AND embedding <=> %s::vector < %s
                       ORDER BY distance LIMIT %s""",
                    (query_emb, query_emb, v_threshold, v_topk),
                )
                eids.extend(str(r["id"]) for r in rows)
            except Exception:
                logger.exception("实体向量匹配失败，跳过该路")

        eids = list(dict.fromkeys(eids))  # 去重保序
        if not eids:
            return []

        # 2. Hop 1: observations that have these entities
        obs = self._db.execute(
            """SELECT DISTINCT id, content, 'observation' AS topic, 'obs' AS source,
                      created_at, 0.5 AS score
               FROM kb_observations
               WHERE entity_ids IS NOT NULL AND entity_ids && %s::uuid[]
               ORDER BY created_at DESC LIMIT 10""",
            (eids,),
        )

        # 3. Hop 2: co-occurring entities → more observations
        if self._config.graph_traversal_depth >= 2 and obs:
            obs_ids = [o["id"] for o in obs]
            co_entities = self._db.execute(
                """SELECT DISTINCT unnest(entity_ids) AS eid
                   FROM kb_observations WHERE id = ANY(%s::uuid[])""",
                (obs_ids,),
            )
            co_eids = [ce["eid"] for ce in co_entities if ce["eid"] not in eids]
            if co_eids:
                hop2 = self._db.execute(
                    """SELECT DISTINCT id, content, 'observation' AS topic, 'obs' AS source,
                              created_at, 0.3 AS score
                       FROM kb_observations
                       WHERE entity_ids IS NOT NULL AND entity_ids && %s::uuid[]
                         AND id != ALL(%s::uuid[])
                       ORDER BY created_at DESC LIMIT 10""",
                    (co_eids, obs_ids),
                )
                obs = (obs or []) + (hop2 or [])

        # 4. 关系一跳：顺着 kb_relations 取候选实体的一跳邻居（source/target 双向），
        #    把邻居的观察也拉进候选池。只走一跳不递归，结果并进上面这份图谱结果，
        #    交给同一个 RRF——不新开一路、不单独占注入名额、不动融合权重。
        neighbor_eids = self._relation_neighbors(eids)
        neighbor_eids = [e for e in neighbor_eids if e not in eids]
        if neighbor_eids:
            known_ids = [o["id"] for o in obs] if obs else []
            rel_obs = self._db.execute(
                """SELECT DISTINCT id, content, 'observation' AS topic, 'obs' AS source,
                          created_at, 0.4 AS score
                   FROM kb_observations
                   WHERE entity_ids IS NOT NULL AND entity_ids && %s::uuid[]
                     AND id != ALL(%s::uuid[])
                   ORDER BY created_at DESC LIMIT %s""",
                (neighbor_eids, known_ids, _RELATION_EXPAND_LIMIT),
            )
            obs = (obs or []) + (rel_obs or [])

        return obs

    def _relation_neighbors(self, eids: list[str]) -> list[str]:
        """沿 kb_relations 取一跳邻居实体 id（source/target 双向）。

        每个实体最多 5 个邻居（LATERAL 里 LIMIT，避免大实体把名额吃光），整体再
        兜一个 LIMIT；只取 valid_until IS NULL 的有效边，跳过的过期边不进候选。
        两类查询都走 idx_relations_source / idx_relations_target，不是全表扫。
        出错只跳过本扩展，不影响图谱路的其它跳。
        """
        if not eids:
            return []
        try:
            rows = self._db.execute(
                """SELECT nb.eid
                   FROM unnest(%s::uuid[]) AS e(eid)
                   CROSS JOIN LATERAL (
                       SELECT r.source_id AS eid
                         FROM kb_relations r
                        WHERE r.target_id = e.eid AND r.valid_until IS NULL
                       UNION ALL
                       SELECT r.target_id AS eid
                         FROM kb_relations r
                        WHERE r.source_id = e.eid AND r.valid_until IS NULL
                       LIMIT %s
                   ) AS nb
                   LIMIT %s""",
                (eids, _RELATION_NEIGHBOR_PER_ENTITY, _RELATION_EXPAND_LIMIT * 2),
            )
            return [str(r["eid"]) for r in rows if r.get("eid")]
        except Exception:
            logger.exception("关系一跳查询失败，跳过该扩展")
            return []

    # ── RRF fusion ───────────────────────────────────────────────────

    def _rrf_fusion(self, *ranked_lists: list[dict]) -> list[dict]:
        """Reciprocal Rank Fusion — merge multiple ranked result lists."""
        k = self._config.rrf_k
        scores: dict[str, float] = {}
        for lst in ranked_lists:
            for rank, item in enumerate(lst):
                key = str(item["id"]) + str(item.get("source", "") or "")
                scores[key] = scores.get(key, 0) + 1.0 / (k + rank + 1)

        merged = []
        seen: set[str] = set()
        for lst in ranked_lists:
            for item in lst:
                key = str(item["id"]) + str(item.get("source", "") or "")
                if key not in seen:
                    seen.add(key)
                    merged.append({**item, "rrf_score": scores.get(key, 0)})
        merged.sort(key=lambda x: x["rrf_score"], reverse=True)
        return merged

    # ── time filter ──────────────────────────────────────────────────

    def _filter_by_time(self, results: list[dict], time_range: str) -> list[dict]:
        """Keep only results within the given time range."""
        now = datetime.now(timezone.utc)
        deltas = {
            "day": timedelta(days=1),
            "week": timedelta(days=7),
            "month": timedelta(days=30),
        }
        if time_range not in deltas:
            return results
        cutoff = now - deltas[time_range]
        return [r for r in results if r.get("created_at") and r["created_at"] >= cutoff]
