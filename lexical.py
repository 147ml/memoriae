# -*- coding: utf-8 -*-
"""中文词法工具：NFKC 归一、双字切分、标识符抽取、Jaccard 与 MMR 重排。

纯标准库实现（unicodedata / re），不引第三方包 —— 白泽是零依赖设计，
检索增强也不能破坏这条。

为什么不用 jieba：一是依赖，二是观察文本里塞满了版本号、路径、表名，
词典分词会把 `kb_observations`、`4.79.5` 切得更碎。双字 bigram 对中文
召回已经够用，标识符另走精确匹配加成（见 bm25.py）。
"""

import re
import unicodedata

# 汉字区间：扩展 A / 基本区 / 兼容区。区间外（含标点、假名、全角符号）
# 一律当分隔符处理。
_CJK_RANGES = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
)

# 词内连接符：只在「前一个字符是字母数字、后一个字符也是字母数字」时才
# 并入当前词。这样 `4.79.5`、`app.settings`、`kb_observations`、`d:/proj/x.py`
# 保持整词，而句末句号、逗号仍然是分隔符。
# （需求：`4.79` 是单个 token，纯按「标点即分隔」会切成 4 / 79，
#   所以这里对连接符做了上下文判断。）
_WORD_CONNECTORS = "._-/:\\"

# 停用词：建索引和查询时都过滤。中英混排，中文侧主要滤掉恰好成词的
# bigram（如「如何」「使用」）和单字段。
STOP_TOKENS: frozenset[str] = frozenset("""
的 了 是 在 我 有 和 就 不 人 都 一 上 也 很 到 说 要 去 你 会 着 没有
看 好 自己 这 那 这个 那个 我们 他们 什么 怎么 如何 以及 但是 因为
所以 如果 可以 需要 进行 使用 通过 对于 关于 还有 已经 目前 相关 内容
the a an and or but if then than that this these those is are was were
be been being of to in on at by for with from into as it its there here
what which who whom whose how why when where will would can could should
""".split())

# 标识符抽取。相比朴素写法改了三处，理由如下：
#   1. 单独加 `[a-z]:[/\\]...` 一条：参考式的路径分支 `[a-z0-9_.-]+/`
#      不含冒号，`D:/proj/x.py` 只能匹配到 `proj/x.py`，盘符会丢。
#   2. 去掉裸数字分支 `\d+(?:[.,]\d+)*`：普通数字几乎每篇观察都有，
#      区分度接近 0，还会把版本号/路径拆出重复片段；版本号单独一条已够。
#   3. 加「点分标识符」一条：`app.settings`、`api.deepseek.com` 这类在库里
#      很常见，参考式只覆盖了带 `-`/`_` 的词。
IDENT_RE = re.compile(
    r"[a-z]:[/\\][^\s，。；！？、,;）)】」\"'|]+"                 # c:\x\y.py / c:/x/y.py
    r"|(?:[a-z0-9_.-]+/)+[a-z0-9_.-]+"                          # 相对路径 a/b/c.py
    r"|(?<![a-z0-9_.-])v?\d+(?:\.\d+){1,3}(?![a-z0-9_.-])"      # 版本号 4.79.5 / v2.0
    r"|(?<![a-z0-9_-])[a-z][a-z0-9]*(?:[-_][a-z0-9]+)+"         # 连字符/下划线词
    r"(?![a-z0-9_-])"
    r"|(?<![a-z0-9_.-])[a-z][a-z0-9]*(?:\.[a-z][a-z0-9]*)+"     # 点分标识符 app.settings
    r"(?![a-z0-9_.-])"
)


def _is_cjk(ch: str) -> bool:
    """字符是否落在汉字区间。"""
    cp = ord(ch)
    for lo, hi in _CJK_RANGES:
        if lo <= cp <= hi:
            return True
    return False


def _is_word_char(ch: str) -> bool:
    """英文/数字段字符。NFKC 之后全角字母数字已经变成半角。"""
    return ch.isalnum() and not _is_cjk(ch)


def normalize_text(text: str | None) -> str:
    """NFKC 归一 + casefold + 去首尾空白。

    全角转半角（ＡＢＣ→abc、１２３→123）靠 NFKC；casefold 比 lower 更彻底
    （ß→ss、İ→i̇），对英文标识符大小写不敏感有用。
    """
    if not text:
        return ""
    return unicodedata.normalize("NFKC", str(text)).casefold().strip()


def tokenize(normalized: str) -> list[str]:
    """把已归一的文本切成 token 列表。

    规则：
      * 汉字连续段 → 相邻两字一个 bigram（"白泽恢复" → 白泽/泽恢/恢复）；
        整段只有一个字时保留该单字；
      * 英文/数字连续段 → 整词一个 token（"prefetch"、"4.79"）；
      * 其它字符（标点、空白）作分隔符，把两种缓冲区都 flush 掉。

    这里**不过滤停用词**：过滤交给调用方（建索引/查询两侧各做一次），
    这样测试分词规则时不会被停用词表干扰。
    """
    if not normalized:
        return []

    tokens: list[str] = []
    cjk_buf: list[str] = []
    word_buf: list[str] = []
    n = len(normalized)

    def flush_cjk() -> None:
        if not cjk_buf:
            return
        if len(cjk_buf) == 1:
            tokens.append(cjk_buf[0])
        else:
            for i in range(len(cjk_buf) - 1):
                tokens.append(cjk_buf[i] + cjk_buf[i + 1])
        cjk_buf.clear()

    def flush_word() -> None:
        if word_buf:
            tokens.append("".join(word_buf))
            word_buf.clear()

    for i, ch in enumerate(normalized):
        if _is_cjk(ch):
            flush_word()
            cjk_buf.append(ch)
        elif _is_word_char(ch):
            flush_cjk()
            word_buf.append(ch)
        elif (ch in _WORD_CONNECTORS and word_buf
              and i + 1 < n and _is_word_char(normalized[i + 1])):
            # 词内连接符：前后都得是字母数字才并入
            word_buf.append(ch)
        else:
            flush_cjk()
            flush_word()

    flush_cjk()
    flush_word()
    return tokens


def extract_identifiers(normalized: str) -> set[str]:
    """从已归一的文本里抽标识符（版本号 / 路径 / 点分名 / 连字符词）。

    返回小写集合（normalized 已经 casefold）。末尾的标点由正则字符类挡掉，
    再兜一次 rstrip，防止 `c:\\x\\y.py,` 这类粘连。
    """
    if not normalized:
        return set()
    out = set()
    for m in IDENT_RE.finditer(normalized):
        tok = m.group(0).strip("._-/:\\")
        if len(tok) >= 2:
            out.add(tok)
    return out


def jaccard(a: set, b: set) -> float:
    """集合 Jaccard：交集 / 并集。两个都空时返回 0.0（无相似性可言）。"""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if not inter:
        return 0.0
    return inter / len(a | b)


def _rel_score(item: dict, idx: int, total: int) -> float:
    """取候选的相关度分数。

    只认 RRF 融合后的 `rrf_score`：语义路的 `score` 是余弦距离（越小越近），
    混用会把排序反过来。prefetch 的合并列表没有分数，按名次折算（越靠前越高）。
    """
    val = item.get("rrf_score")
    if isinstance(val, (int, float)) and val > 0:
        return float(val)
    return float(total - idx)


def _tokens_of(item: dict, token_sets) -> set:
    """拿候选的 token 集合：优先用调用方给的缓存/回调，没有再自己分词。"""
    content = item.get("content") or ""
    doc_id = item.get("id")
    if callable(token_sets):
        try:
            got = token_sets(doc_id, content)
            if got is not None:
                return got
        except Exception:
            pass
    elif token_sets is not None:
        try:
            if doc_id in token_sets:
                return token_sets[doc_id]
            if str(doc_id) in token_sets:
                return token_sets[str(doc_id)]
        except Exception:
            pass
    return frozenset(t for t in tokenize(normalize_text(content))
                     if t not in STOP_TOKENS)


def mmr_select(candidates: list[dict], limit: int, lambda_mult: float = 0.65,
               token_sets=None) -> list[dict]:
    """Maximal Marginal Relevance 去重重排。

    MMR(d) = λ * norm_rel(d) - (1-λ) * max_{s∈已选} sim(d, s)

    * 第一条固定为分数最高的候选（锚点），避免多样性把最相关的那条挤掉；
    * norm_rel 用「本条分数 / 候选池最高分」，对池子大小不敏感；
    * sim 用双字 token 集合的 Jaccard（不用向量：候选里没有 embedding，
      且要求冷启动可跑）；
    * 候选数 ≤ limit 时原样返回（只补 mmr_rank），不做无意义重排。

    token_sets 可以是 Mapping（id → token 集合），也可以是
    callable(doc_id, content) -> set —— 后者用来复用 LexicalIndex 的缓存。
    返回的每项带 `mmr_rank`（从 1 开始）。
    """
    items = list(candidates or [])
    if not items:
        return []
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = len(items)
    if limit <= 0:
        return []
    if len(items) <= limit:
        return [{**it, "mmr_rank": i + 1} for i, it in enumerate(items)]

    try:
        lam = float(lambda_mult)
    except (TypeError, ValueError):
        lam = 0.65
    lam = min(1.0, max(0.0, lam))

    n = len(items)
    rel = [_rel_score(it, i, n) for i, it in enumerate(items)]
    max_rel = max(rel) or 1.0
    norm_rel = [r / max_rel for r in rel]
    sets = [_tokens_of(it, token_sets) for it in items]

    # max() 遇到并列返回第一个，正好是最靠前的候选
    first = max(range(n), key=lambda i: rel[i])
    selected = [first]
    remaining = set(range(n))
    remaining.discard(first)

    while len(selected) < limit and remaining:
        best_idx = -1
        best_val = None
        for i in remaining:
            sim = max((jaccard(sets[i], sets[j]) for j in selected), default=0.0)
            val = lam * norm_rel[i] - (1.0 - lam) * sim
            if best_val is None or val > best_val:
                best_idx, best_val = i, val
        selected.append(best_idx)
        remaining.discard(best_idx)

    return [{**items[i], "mmr_rank": rank + 1} for rank, i in enumerate(selected)]
