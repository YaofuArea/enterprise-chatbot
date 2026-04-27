"""Langfuse 可观测性封装 — Tracing、Token 监控、异常报警"""
import logging
import functools
from typing import Any, Callable

from src.config import settings

logger = logging.getLogger(__name__)

# 懒加载 Langfuse 客户端（Key 未配置时降级为 NoOp）
_langfuse = None


def get_langfuse():
    global _langfuse
    if _langfuse is None:
        if not settings.langfuse_secret_key or settings.langfuse_secret_key == "your_langfuse_secret_key":
            logger.warning("Langfuse keys not configured, tracing disabled")
            _langfuse = _NoOpLangfuse()
        else:
            from langfuse import Langfuse
            _langfuse = Langfuse(
                secret_key=settings.langfuse_secret_key,
                public_key=settings.langfuse_public_key,
                host=settings.langfuse_host,
            )
    return _langfuse


def trace_chat(
    session_id: str,
    user_id: str,
    user_message: str,
    result: dict[str, Any],
) -> None:
    """记录一次完整的对话 trace。"""
    lf = get_langfuse()
    trace = lf.trace(
        name="chat",
        session_id=session_id,
        user_id=user_id,
        input=user_message,
        output=result.get("answer", ""),
        metadata={
            "intent": result.get("intent"),
            "sources": result.get("sources", []),
        },
    )

    # 记录 Token 用量
    usage = result.get("usage", {})
    if usage:
        trace.update(
            usage={
                "input": usage.get("input_tokens", 0),
                "output": usage.get("output_tokens", 0),
                "cache_read": usage.get("cache_read_input_tokens", 0),
                "cache_creation": usage.get("cache_creation_input_tokens", 0),
            }
        )

    lf.flush()


def trace_ingestion(document_source: str, chunk_count: int) -> None:
    """记录文档入库事件。"""
    lf = get_langfuse()
    lf.event(
        name="document_ingested",
        metadata={"source": document_source, "chunk_count": chunk_count},
    )
    lf.flush()


def score_trace(trace_id: str, score: float, comment: str = "") -> None:
    """飞轮评分：把 LLM 打分写回 Langfuse。"""
    lf = get_langfuse()
    lf.score(
        trace_id=trace_id,
        name="llm_auto_eval",
        value=score,
        comment=comment,
    )
    lf.flush()


# ── NoOp 降级实现（Langfuse 未配置时不报错）────────────────────

class _NoOpTrace:
    def update(self, **kwargs): pass
    def span(self, **kwargs): return _NoOpSpan()

class _NoOpSpan:
    def end(self, **kwargs): pass

class _NoOpLangfuse:
    def trace(self, **kwargs): return _NoOpTrace()
    def event(self, **kwargs): pass
    def score(self, **kwargs): pass
    def span(self, **kwargs): return _NoOpSpan()
    def flush(self): pass
