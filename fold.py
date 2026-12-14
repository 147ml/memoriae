"""实体归化规则层（纯函数，无 DB 依赖）。

本模块只做四件事：

    protected(name)        判定「永不归化」
    fold_pair(a, b)        配对判定 → case_only / guardable / protected / None
    fold_key(name)         归化键（仅 guardable 通道使用）
    idempotency_key(...)   实体写入级幂等键

所有判定对**原始字符串**求值，不依赖调用顺序。两处算子顺序是硬要求，改错会
静默出错（都有测试兜着，见 tests/test_fold_rules.py）：

1. `_strip_py()` 必须在分隔符归一**之前**执行。否则 ".py" 的点先被当作分隔符
   转成空格，"tool_v1.py" 会得到 fold_key="toolv1py"，永远匹配不上
   "tool_v1"。
2. `protected()` 里的数字分组判定对象是**剥掉 .py 之后的 core**，不是原串。
   否则 "tool_v1.py" 的 ".py" 点紧邻数字 3，会被误判成 protected。

为什么 B 案不剥离版本号：`v1`/`v2`、`2023`/`2024` 是实体身份的一部分。剥离会让
"Windows 10" 与 "Windows 11" 这类名字塌缩。不剥离时版本数字本身保留，`foo_v1`
与 `foo_v2` 的 fold_key 天然不同，不需要额外保护；真正要拦的是「抹平后会撞」的
形态（`v1.2` vs `v12`），见 _VERSION_COLLAPSE_PATTERNS。
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata

__all__ = [
    "CHANNEL_CASE_ONLY",
    "CHANNEL_GUARDABLE",
    "CHANNEL_PROTECTED",
    "protected",
    "fold_pair",
    "fold_key",
    "normalized_type",
    "idempotency_key",
]

CHANNEL_CASE_ONLY = "case_only"
CHANNEL_GUARDABLE = "guardable"
CHANNEL_PROTECTED = "protected"

# 会被「分隔符归一」抹掉的字符。数字分组保护看的就是这些字符是否紧邻数字。
_SEPARATORS = set(" \t\r\n\u3000-_.")
_WS_RE = re.compile(r"\s+")
_SEP_RE = re.compile(r"[._\-]+")

# 版本/编号形态：只保护「抹平后会和另一种写法碰撞」的形态。
# 裸前缀（v3 / _v3）不保护——B 案不剥离数字，不同版本不会互相碰撞。
_VERSION_COLLAPSE_PATTERNS = (
    re.compile(r"\d+\.\d+"),          # v1.2 / 1.2  → 抹平后与 v12 碰撞
    re.compile(r"[vV]\d+[-_.]\d+"),   # v1-2 / v1_2 → 抹平后与 v12 碰撞
    re.compile(r"R\d{4}[a-z]?"),      # R2024a 型号
)

_PURE_DIGITS_RE = re.compile(r"[0-9]+")


def _strip_py(name: str) -> str:
    """去掉尾部 `.py`。必须在分隔符归一之前调用（见模块 docstring 第 1 条）。

    尾部判定先做 NFKC——否则「全角点 + py」（`tool_v1．py`）认不出 .py，
    等到后面 NFKC 把全角点变成 "." 时，点已经被分隔符归一吃掉了。
    """
    s = name.strip()
    if len(s) > 3 and unicodedata.normalize("NFKC", s[-3:]).lower() == ".py":
        return s[:-3]
    return s


def _nfkc_changed_positions(s: str) -> set[int]:
    """逐字符做 NFKC，返回「会发生变化」的位置集合。

    多字符组合展开（如 ① → 1）无法在原文里安全定位，此时退化为「整名保护」，
    由调用方通过 `_nfkc_alignment_ok` 判断。
    """
    pos: set[int] = set()
    for i, ch in enumerate(s):
        n = unicodedata.normalize("NFKC", ch)
        if n != ch or len(n) != 1:
            pos.add(i)
    return pos


def _nfkc_alignment_ok(s: str) -> bool:
    """整串 NFKC 与逐字符 NFKC 拼接是否等长。

    不等长说明存在跨字符的组合/分解，无法把「变化位置」映射回原串，
    这时整名按 protected 处理（保守优先）。
    """
    whole = unicodedata.normalize("NFKC", s)
    per_char = "".join(unicodedata.normalize("NFKC", c) for c in s)
    return len(whole) == len(per_char)


def protected(name: str) -> bool:
    """该名字是否「永不归化」。

    判定顺序固定：长度 → 纯数字/KB 编号 → 数字分组 → 版本形态。
    任一命中即 protected，且不会被后续任何通道覆盖。
    """
    raw = (name or "").strip()
    if len(raw) < 2:
        return True

    # 纯数字 / KB 编号（去掉中部空格后判，防 "KB 5121794"）
    compact = raw.replace(" ", "")
    if _PURE_DIGITS_RE.fullmatch(raw) or re.fullmatch(r"[Kk][Bb][0-9]+", compact):
        return True

    # 数字分组保护：先把 .py 剥掉，再判「将被抹掉的字符」是否紧邻 ASCII 数字
    core = _strip_py(raw)
    if not _nfkc_alignment_ok(core):
        return True
    risky = {i for i, ch in enumerate(core) if ch in _SEPARATORS}
    risky |= _nfkc_changed_positions(core)
    # Cf 类（零宽空格 200B / 连接符 200D / BOM FEFF / bidi 控制符）会被
    # fold_key 整类剥掉，所以「Cf 紧邻数字」同样属于会塌缩的风险位。
    risky |= {i for i, ch in enumerate(core) if unicodedata.category(ch) == "Cf"}
    for pos in risky:
        for neighbour in (pos - 1, pos + 1):
            if 0 <= neighbour < len(core) and core[neighbour].isdigit():
                return True

    # 版本形态（只保护会碰撞的那几类）
    if any(p.search(core) for p in _VERSION_COLLAPSE_PATTERNS):
        return True

    return False


def fold_key(name: str) -> str:
    """归化键：NFKC → casefold → 去 Cf → 统一空白 → 去 .py → 分隔符归一 → 去空格。"""
    s = _strip_py(name or "")
    s = unicodedata.normalize("NFKC", s).casefold()
    s = unicodedata.normalize("NFKC", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    s = _WS_RE.sub(" ", s).strip()
    s = _SEP_RE.sub(" ", s)
    return s.replace(" ", "")


def fold_pair(name_a: str, name_b: str) -> str | None:
    """配对判定，全方案唯一入口。

    返回 CHANNEL_CASE_ONLY / CHANNEL_GUARDABLE / CHANNEL_PROTECTED / None。
    注意：返回 case_only 只代表「分类」，是否真的自动合并由状态机按 decision 决定。
    """
    a = (name_a or "").strip()
    b = (name_b or "").strip()
    if protected(a) or protected(b):
        return CHANNEL_PROTECTED
    if a.lower() == b.lower():
        return CHANNEL_CASE_ONLY
    if fold_key(a) == fold_key(b):
        return CHANNEL_GUARDABLE
    return None


# 类型占位符：consolidate 提示词明确要求「判不出类型时写 ?」，历史数据里还有
# unknown / n-a 这类写法。它们都不是真实类型，必须和空值一样归一到 other —
# 否则 "?" 会被当成一个独立类型参与「同名跨类型」比对，同名实体反被判成冲突。
_TYPE_PLACEHOLDERS = frozenset({"", "?", "unknown", "n/a"})


def normalized_type(entity_type: str | None) -> str:
    """entity_type 归一：小写 + 去边；空值与占位符一律归 'other'。

    为什么把 "?" 也算空值（本次改动）：提示词要模型判不出类型时写 "?"，旧实现
    只把空串归 'other'，"?" 于是变成了真实类型 → 同名实体被当成「跨类型」冲突，
    在 active 下不建不复用、实体位从 entity_ids 里消失。归一到 'other' 后这类
    实体在解析链里走「类型不可信」分支：跳过跨类型判定，直接按同名复用。
    """
    t = (entity_type or "").strip().lower()
    # 模型也常写 "??"/"？？" 这类纯问号 → 同样视作「判不出来」
    only_marks = bool(t) and set(t) <= {"?", "？"}
    return "other" if t in _TYPE_PLACEHOLDERS or only_marks else t


def idempotency_key(exec_id: str, raw_name: str, entity_type: str) -> str:
    """实体写入级幂等键。

    为什么用 JSON 而不是 `|` 拼接：朴素拼接下 ("a|b","tool") 与 ("a","b|tool")
    会得到同一个 sha256（实测碰撞成立）。JSON 序列化无歧义。

    为什么用 raw_name 而不是 fold_key：fold_key 会删分隔符，不同实体可能被压成
    同一个键；raw_name 与批内缓存、同名精确查询同粒度。
    """
    payload = json.dumps(
        [str(exec_id or ""), (raw_name or "").strip(), normalized_type(entity_type)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
