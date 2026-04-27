"""
Redis Streams 消息队列（Kafka-style）

替代 FastAPI BackgroundTasks，实现真正的异步解耦：
  - 任务持久化到 Redis，服务重启不丢失
  - Worker 独立进程消费，可横向扩展
  - 失败自动重试，超限进 Dead Letter Stream

两条 Stream：
  chatbot:stream:eval   — 飞轮评分任务
  chatbot:stream:trace  — Langfuse Trace 任务
"""
import json
import logging
from typing import Any

from src.cache.redis_cache import get_client

logger = logging.getLogger(__name__)

EVAL_STREAM    = "chatbot:stream:eval"
TRACE_STREAM   = "chatbot:stream:trace"
DEAD_STREAM    = "chatbot:stream:dead"     # 多次失败的任务
EVAL_GROUP     = "eval-workers"
TRACE_GROUP    = "trace-workers"
MAX_LEN        = 10_000                   # Stream 最大条数（超出自动裁剪）


def _ensure_groups() -> None:
    """启动时创建 Consumer Group（幂等，已存在则忽略）。"""
    client = get_client()
    for stream, group in [
        (EVAL_STREAM,  EVAL_GROUP),
        (TRACE_STREAM, TRACE_GROUP),
    ]:
        try:
            client.xgroup_create(stream, group, id="0", mkstream=True)
            logger.info(f"Created consumer group: {group} on {stream}")
        except Exception as e:
            if "BUSYGROUP" not in str(e):
                logger.warning(f"xgroup_create warning: {e}")


_ensure_groups()


# ── Producer：发布事件 ─────────────────────────────────────────────

def publish_eval(
    session_id: str,
    user_id: str,
    question: str,
    answer: str,
    intent: str = "",
    context: str = "",
) -> None:
    """把飞轮评分任务发到 Redis Stream。"""
    try:
        get_client().xadd(
            EVAL_STREAM,
            {
                "session_id": session_id,
                "user_id":    user_id,
                "question":   question[:2000],
                "answer":     answer[:2000],
                "intent":     intent,
                "context":    context[:1000],
            },
            maxlen=MAX_LEN,
            approximate=True,
        )
        logger.debug(f"[Stream] Published eval event for session={session_id}")
    except Exception as e:
        logger.error(f"[Stream] Failed to publish eval event: {e}")


def publish_trace(
    session_id: str,
    user_id: str,
    message: str,
    result: dict[str, Any],
) -> None:
    """把 Langfuse Trace 任务发到 Redis Stream。"""
    try:
        get_client().xadd(
            TRACE_STREAM,
            {
                "session_id": session_id,
                "user_id":    user_id,
                "message":    message[:500],
                "result":     json.dumps(result, ensure_ascii=False)[:2000],
            },
            maxlen=MAX_LEN,
            approximate=True,
        )
        logger.debug(f"[Stream] Published trace event for session={session_id}")
    except Exception as e:
        logger.error(f"[Stream] Failed to publish trace event: {e}")


def publish_dead(stream_name: str, event_data: dict, error: str) -> None:
    """失败超限的任务转入 Dead Letter Stream。"""
    try:
        get_client().xadd(
            DEAD_STREAM,
            {"origin_stream": stream_name, "data": json.dumps(event_data), "error": error[:500]},
            maxlen=1000,
        )
    except Exception as e:
        logger.error(f"[Stream] Failed to publish dead letter: {e}")


# ── Consumer 辅助 ──────────────────────────────────────────────────

def read_group(stream: str, group: str, consumer: str, count: int = 10, block_ms: int = 2000):
    """从 Consumer Group 读取未处理消息。"""
    client = get_client()
    results = client.xreadgroup(
        groupname=group,
        consumername=consumer,
        streams={stream: ">"},   # ">" 表示只读未分配的新消息
        count=count,
        block=block_ms,
    )
    return results or []


def ack(stream: str, group: str, message_id: str) -> None:
    get_client().xack(stream, group, message_id)


def get_stream_info() -> dict:
    """供 /health 接口展示 Stream 状态。"""
    client = get_client()
    info = {}
    for stream in (EVAL_STREAM, TRACE_STREAM, DEAD_STREAM):
        try:
            length = client.xlen(stream)
            info[stream] = {"length": length}
        except Exception:
            info[stream] = {"length": "unavailable"}
    return info
