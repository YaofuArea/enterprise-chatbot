"""
Circuit Breaker（熔断器）

三个断路器保护三类外部依赖：
  llm_breaker       — LLM API（Claude / LiteLLM）
  embedding_breaker — Voyage AI Embedding API
  db_breaker        — PostgreSQL

状态机：
  CLOSED（正常）→ 连续失败 N 次 → OPEN（熔断，快速失败）
  OPEN → 等待 reset_timeout → HALF-OPEN（探测）→ 成功则 CLOSED，失败则 OPEN
"""
import logging
import pybreaker

logger = logging.getLogger(__name__)


class _BreakerListener(pybreaker.CircuitBreakerListener):
    """记录状态变化到日志 + Langfuse（可选）。"""

    def state_change(self, cb, old_state, new_state):
        msg = f"[CircuitBreaker:{cb.name}] {old_state} → {new_state}"
        if new_state.name == "open":
            logger.error(msg + " — CIRCUIT OPEN, fast-failing requests")
        elif new_state.name == "closed":
            logger.info(msg + " — CIRCUIT CLOSED, service recovered")
        else:
            logger.warning(msg)

    def failure(self, cb, exc):
        logger.warning(f"[CircuitBreaker:{cb.name}] failure #{cb.fail_counter}: {exc}")


_listener = _BreakerListener()

# ── 三个断路器 ────────────────────────────────────────────────────

llm_breaker = pybreaker.CircuitBreaker(
    fail_max=5,           # 连续失败 5 次后熔断
    reset_timeout=30,     # 30 秒后进入 HALF-OPEN 探测
    name="llm",
    listeners=[_listener],
)

embedding_breaker = pybreaker.CircuitBreaker(
    fail_max=3,
    reset_timeout=20,
    name="embedding",
    listeners=[_listener],
)

db_breaker = pybreaker.CircuitBreaker(
    fail_max=3,
    reset_timeout=10,
    name="database",
    listeners=[_listener],
)


def get_breaker_status() -> dict:
    """供 /health 接口展示当前熔断器状态。"""
    def _state(cb: pybreaker.CircuitBreaker) -> dict:
        return {
            "state":        cb.current_state,
            "fail_count":   cb.fail_counter,
            "fail_max":     cb.fail_max,
            "reset_timeout": cb.reset_timeout,
        }
    return {
        "llm":       _state(llm_breaker),
        "embedding": _state(embedding_breaker),
        "database":  _state(db_breaker),
    }
