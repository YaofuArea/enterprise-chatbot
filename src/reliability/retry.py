"""
统一 Retry 策略

把原来散落在各处的重试逻辑收到一处管理：
  llm_retry       — LLM 调用：指数退避，重试限流和连接错误
  embedding_retry — Embedding API：同上
  db_retry        — 数据库操作：快速重试，不退避

使用方式：
    @llm_retry
    def call_llm(...): ...
"""
import logging
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    wait_fixed,
    retry_if_exception_type,
    before_sleep_log,
    RetryError,
)

logger = logging.getLogger(__name__)

# 需要重试的异常类型
_NETWORK_ERRORS = (ConnectionError, TimeoutError, OSError)

try:
    from litellm.exceptions import RateLimitError, APIConnectionError, ServiceUnavailableError
    _LLM_RETRY_ON = (RateLimitError, APIConnectionError, ServiceUnavailableError, *_NETWORK_ERRORS)
except ImportError:
    _LLM_RETRY_ON = _NETWORK_ERRORS


# ── LLM 重试：指数退避，最多 3 次 ──────────────────────────────────

llm_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception_type(_LLM_RETRY_ON),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)

# ── Embedding 重试：指数退避，最多 3 次 ────────────────────────────

embedding_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((*_NETWORK_ERRORS, Exception)),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)

# ── DB 重试：固定 1 秒间隔，最多 2 次（连接抖动场景）──────────────

db_retry = retry(
    stop=stop_after_attempt(2),
    wait=wait_fixed(1),
    retry=retry_if_exception_type(_NETWORK_ERRORS),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
