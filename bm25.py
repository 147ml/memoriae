# -*- coding: utf-8 -*-
"""字面检索：中文双字切分 + BM25，替换原来的整句 LIKE。

为什么要换：原来的 `_keyword_search` 拿用户整条消息做 `content LIKE '%整句%'`，
实测全库四个典型查询全部 0 命中 —— 这条路从上线起就没贡献过结果。
双字切分后同样四个查询能命中几十到几百条。

索引放在进程内存里，用 `COUNT(*)` + `MAX(seq)` 做签名：只有库里新增/删除了
观察才重建，平时每次检索只是一条毫秒级的签名查询。
"""

from collections import Counter
import logging
import math
import threading

try:  # 包内导入
    from . import lexical
except ImportError:  # 独立脚本/平铺导入
    import lexical

logger = logging.getLogger(__name__)

# BM25 标准参数（观察文本平均 170 字，长度惩罚不要太猛）
BM25_K1 = 1.2
BM25_B = 0.75

# 标识符加成上限：乘性，最多把 BM25 分放大到 2.5 倍。
# 选乘性而不是加性：加性常数会让「只命中一个标识符、BM25 只有 0.1 分」的文档
# 反超真正相关的文档；乘性只放大本来就在 BM25 候选池里的条目，排序骨架不变。
IDENT_BOOST_MAX = 1.5


def _doc_tokens(content: str) -> list[str]:
    """文档侧分词：归一 → 双字切分 → 去停用词。"""
    return [t for t in lexical.tokenize(lexical.normalize_text(content))
            if t not in lexical.STOP_TOKENS]


class LexicalIndex:
    """kb_observations 的进程内 BM25 索引。

    缓存结构：
      * ``_docs``   : list[(id, Counter, doc_len, created_at)]
      * ``_df``     : token → 出现该 token 的文档数
      * ``_avgdl``  : 平均文档长度（token 数）
      * ``_n``      : 文档数
      * ``_sig``    : (COUNT(*), MAX(seq)) 签名，用来判断要不要重建
      * ``_content``: doc_id → 原文（标识符加成要匹配原文，不存就得回查库）
      * ``_norm``   : doc_id → 归一化原文（标识符按原文子串匹配）
      * ``_tokens`` : doc_id → 去停用词后的 token 集合（给 MMR 复用）

    线程安全：所有读写都在同一把锁里。重建是整块替换引用，不会读到半成品。
    """

    def __init__(self, db, config):
        self._db = db
        self._config = config
        self._lock = threading.Lock()
        self._docs: list[tuple] = []
        self._df: dict[str, int] = {}
        self._avgdl: float = 0.0
        self._n: int = 0
        self._sig: tuple[int, int] | None = None
        self._content: dict[str, str] = {}
        self._norm: dict[str, str] = {}
        self._tokens: dict[str, frozenset] = {}

    # ── 索引构建 ────────────────────────────────────────────────────

    def _current_sig(self) -> tuple[int, int]:
        """轻量签名：条数 + 最大 seq。毫秒级，每次 search 都跑。"""
        rows = self._db.execute(
            "SELECT COUNT(*) AS n, COALESCE(MAX(seq),0) AS s FROM kb_observations"
        )
        if not rows:
            return (0, 0)
        row = rows[0]
        return (int(row.get("n") or 0), int(row.get("s") or 0))

    def _rebuild(self, sig: tuple[int, int]) -> None:
        """全量重建。调用方必须已持锁。"""
        rows = self._db.execute(
            """SELECT id, content, created_at FROM kb_observations
               WHERE content IS NOT NULL"""
        )
        docs: list[tuple] = []
        df: dict[str, int] = {}
        content_by_id: dict[str, str] = {}
        norm_by_id: dict[str, str] = {}
        tokens_by_id: dict[str, frozenset] = {}
        total_len = 0

        for row in rows or []:
            content = row.get("content") or ""
            norm = lexical.normalize_text(content)
            toks = [t for t in lexical.tokenize(norm) if t not in lexical.STOP_TOKENS]
            if not toks:
                continue
            counter = Counter(toks)
            doc_id = row.get("id")
            key = str(doc_id)
            docs.append((doc_id, counter, len(toks), row.get("created_at")))
            total_len += len(toks)
            for tok in counter:
                df[tok] = df.get(tok, 0) + 1
            content_by_id[key] = content
            norm_by_id[key] = norm
            tokens_by_id[key] = frozenset(counter)

        self._docs = docs
        self._df = df
        self._content = content_by_id
        self._norm = norm_by_id
        self._tokens = tokens_by_id
        self._n = len(docs)
        self._avgdl = (total_len / self._n) if self._n else 0.0
        self._sig = sig
        logger.info("[lexical] BM25 索引重建完成：%d 篇 / %d 个 token / 平均 %.1f token",
                    self._n, len(df), self._avgdl)

    def _ensure_index(self) -> None:
        """签名变了才重建。DB 抛异常直接往上抛，由 search() 兜底。"""
        sig = self._current_sig()
        if self._sig is not None and sig == self._sig:
            return
        self._rebuild(sig)

    # ── MMR 用的 token 缓存 ─────────────────────────────────────────

    def token_set(self, doc_id, content: str) -> set[str]:
        """取某条候选的去停用词 token 集合，命中缓存就直接返回。

        MMR 在 RRF 之后跑，候选基本都在索引里；索引里没有（insight 条目、
        或索引重建后残留的旧 id）才现场分词，不回写缓存 —— 一次重排只有
        几条，不值得为它扩缓存。
        """
        cached = self._tokens.get(str(doc_id))
        if cached is not None:
            return set(cached)
        return set(_doc_tokens(content or ""))

    # ── 检索 ────────────────────────────────────────────────────────

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """BM25 检索，返回结构和旧 `_keyword_search` 一致。

        任何异常（表不存在、DB 断、分词炸了）都返回 [] 并记日志：
        字面路是四路之一，它挂掉不能把整个检索拖下水。
        """
        try:
            try:
                limit = int(limit)
            except (TypeError, ValueError):
                limit = 10
            if limit <= 0:
                return []

            norm_q = lexical.normalize_text(query or "")
            q_tokens = [t for t in lexical.tokenize(norm_q)
                        if t not in lexical.STOP_TOKENS]
            q_ident = lexical.extract_identifiers(norm_q)

            with self._lock:
                self._ensure_index()
                if not self._n or not q_tokens:
                    return []
                docs, df, avgdl, n = self._docs, self._df, self._avgdl, self._n
                content_by_id = self._content
                norm_by_id = self._norm

                scored: list[tuple[float, int]] = []
                for idx, (doc_id, counter, doc_len, _created) in enumerate(docs):
                    score = 0.0
                    norm = BM25_K1 * (1.0 - BM25_B + BM25_B * doc_len / (avgdl or 1.0))
                    for tok in q_tokens:
                        tf = counter.get(tok)
                        if not tf:
                            continue
                        doc_freq = df.get(tok, 0)
                        # df=0 不会出现（同一份索引里 df ≥ tf ≥ 1），
                        # 不额外判空，公式自然给出正 idf。
                        idf = math.log(1.0 + (n - doc_freq + 0.5) / (doc_freq + 0.5))
                        score += idf * (tf * (BM25_K1 + 1.0)) / (tf + norm)
                    if score <= 0:
                        continue
                    if q_ident:
                        # 口径：标识符出现在文档**原文**里就算命中
                        # （子串包含，容忍 4.79 命中 4.79.5 这种前缀变体）。
                        # 命中比例 = 命中的标识符数 / 查询里的标识符数。
                        doc_norm = norm_by_id.get(str(doc_id), "")
                        hit = sum(1 for ident in q_ident if ident in doc_norm)
                        if hit:
                            # 命中比例 × 上限：全部命中时放大 1 + 1.5 = 2.5 倍
                            score *= 1.0 + IDENT_BOOST_MAX * (hit / len(q_ident))
                    scored.append((score, idx))

                if not scored:
                    return []

                scored.sort(key=lambda x: x[0], reverse=True)

                results = []
                for score, idx in scored[:limit]:
                    doc_id, _counter, _dl, created_at = docs[idx]
                    results.append({
                        "id": doc_id,
                        "content": content_by_id.get(str(doc_id), ""),
                        "topic": "observation",
                        "source": "obs",
                        "created_at": created_at,
                        "score": float(score),
                    })
                return results
        except Exception:
            logger.exception("BM25 字面检索失败，本路返回空")
            return []
