"""白泽运行期健康计数（进程内，不落库）。

用途：让「这周白泽失败了几次、主要是哪类」能被一行日志回答，
而不是靠 grep 散落在各模块的失败行。

设计：纯内存 Counter，进程重启清零。不做持久化、不做告警、不阻塞主流程——
任何异常都吞掉，绝不因为统计失败影响入库。
"""

from collections import Counter
import logging

logger = logging.getLogger(__name__)

_COUNTER: Counter = Counter()


def bump(kind: str, n: int = 1) -> None:
    """累加一次失败计数。kind 如 timeout / empty / json / http / embed / consolidate。"""
    try:
        _COUNTER[kind] += n
    except Exception:
        pass


def snapshot() -> dict:
    """当前计数快照（副本）。"""
    try:
        return dict(_COUNTER)
    except Exception:
        return {}


def log_snapshot(prefix: str = "[health]") -> None:
    """打一行累计统计。空计数打 nothing 一行，方便确认它真的在跑。"""
    try:
        snap = snapshot()
        if not snap:
            logger.info("%s 累计失败 无", prefix)
        else:
            detail = " ".join(f"{k}={v}" for k, v in sorted(snap.items()))
            logger.info("%s 累计失败 %s", prefix, detail)
    except Exception:
        pass


def reset() -> None:
    """清零（测试用）。"""
    try:
        _COUNTER.clear()
    except Exception:
        pass
