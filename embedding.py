"""Zhipu embedding-3 API wrapper — 768-dimensional vectors."""

import logging
import os
from itertools import islice

logger = logging.getLogger(__name__)


def _chunk(iterable, size):
    """Yield successive chunks from an iterable."""
    it = iter(iterable)
    while batch := list(islice(it, size)):
        yield batch


class ZhipuEmbedding:
    """Call Zhipu embedding-3 API. Returns 768-dim float vectors.
    限速：每次调用间隔 ≥1 秒，失败最多重试 3 次后报错。
    """

    API_URL = "https://open.bigmodel.cn/api/paas/v4/embeddings"
    MODEL = "embedding-3"
    DIMENSIONS = 768
    RATE_LIMIT_SEC = 1.0       # 两次调用最小间隔
    MAX_RETRIES = 3            # 单个 batch 最大重试次数

    def __init__(self, api_key: str = "", timeout: int = 10):
        self._api_key = api_key or os.environ.get("ZHIPU_API_KEY", "")
        if not self._api_key:
            logger.error("ZHIPU_API_KEY 未设置，embedding 将不可用")
        self._timeout = timeout
        self._last_call = 0.0
        self._lock = __import__('threading').Lock()

    def _throttle(self):
        """确保距上次调用 ≥ RATE_LIMIT_SEC。线程安全。"""
        import time as _time
        with self._lock:
            now = _time.monotonic()
            wait = self.RATE_LIMIT_SEC - (now - self._last_call)
            if wait > 0:
                _time.sleep(wait)
            self._last_call = _time.monotonic()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts. Batches into 32 at a time (API limit). 限速 1 秒/批。"""
        import time as _time
        t0 = _time.monotonic()
        if not texts:
            return []
        results = []
        for batch in _chunk(texts, 32):
            self._throttle()
            results.extend(self._call_api(batch))
        logger.info(
            "[embed] 批量完成 共%d条 分%d批 耗时=%.1fs 维度=%d",
            len(texts), (len(texts) + 31) // 32,
            _time.monotonic() - t0, self.DIMENSIONS,
        )
        return results

    def embed_one(self, text: str) -> list[float]:
        """Embed a single text. 限速 1 秒/次。"""
        if not text or not text.strip():
            return [0.0] * self.DIMENSIONS
        self._throttle()
        return self._call_api([text])[0]

    def _call_api(self, batch: list[str]) -> list[list[float]]:
        """Single API call. 失败重试最多 MAX_RETRIES 次。"""
        import requests
        import time as _time

        # 白名单外强制直连（智谱国内直连即可）
        _session = requests.Session()
        _session.trust_env = False

        last_err = None
        _t0 = _time.monotonic()
        for attempt in range(self.MAX_RETRIES + 1):
            _attempt_t0 = _time.monotonic()
            try:
                resp = _session.post(
                    self.API_URL,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={
                        "model": self.MODEL,
                        "input": batch,
                        "dimensions": self.DIMENSIONS,
                    },
                    timeout=self._timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                result = [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])]
                logger.debug("[embed] 批完成 %d条 耗时=%.1fs",
                             len(batch), _time.monotonic() - _attempt_t0)
                return result
            except Exception as e:
                last_err = e
                logger.warning(
                    "[embed] 第%d/%d次失败 批大小=%d 耗时=%.1fs 类型=%s %s",
                    attempt + 1, self.MAX_RETRIES + 1, len(batch),
                    _time.monotonic() - _attempt_t0, type(e).__name__, str(e)[:150])
                if attempt < self.MAX_RETRIES:
                    _time.sleep(2.0 * (attempt + 1))  # 递增等待：2s / 4s / 6s
                    continue
        logger.error(
            "[embed] 连续失败%d次 批大小=%d 总耗时=%.1fs 首条=%d字 最后错误=%s: %s",
            self.MAX_RETRIES + 1, len(batch), _time.monotonic() - _t0,
            len(batch[0]) if batch else 0,
            type(last_err).__name__, str(last_err)[:200])
        try:
            from .health import bump
        except ImportError:
            from health import bump
        bump("embed")
        raise last_err
