"""
Event Worker — 独立进程，消费 Redis Streams

启动方式：
    python -m src.events.worker          # 同时启动两个消费线程
    python -m src.events.worker eval     # 只启动评分 Worker
    python -m src.events.worker trace    # 只启动 Trace Worker

Docker Compose 中作为独立服务运行（见 docker-compose.yml）。

特性：
  - 每条消息最多重试 3 次，超限转 Dead Letter Stream
  - 优雅退出（SIGTERM / SIGINT）
  - 处理耗时记录到日志
"""
import json
import logging
import signal
import sys
import threading
import time
from typing import Callable

from src.events.stream import (
    EVAL_STREAM, TRACE_STREAM,
    EVAL_GROUP, TRACE_GROUP,
    read_group, ack, publish_dead,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
)
logger = logging.getLogger("worker")

_running = True
MAX_RETRIES = 3


# ── 消息处理器 ────────────────────────────────────────────────────

def handle_eval(data: dict) -> None:
    """处理飞轮评分任务。"""
    from src.flywheel.evaluator import evaluate_conversation
    evaluate_conversation(
        session_id=data.get("session_id", ""),
        user_id=data.get("user_id", ""),
        question=data.get("question", ""),
        answer=data.get("answer", ""),
        context=data.get("context", ""),
    )
    logger.info(f"[EvalWorker] Scored session={data.get('session_id')}")


def handle_trace(data: dict) -> None:
    """处理 Langfuse Trace 任务。"""
    from src.observability.tracer import trace_chat
    result = json.loads(data.get("result", "{}"))
    trace_chat(
        session_id=data.get("session_id", ""),
        user_id=data.get("user_id", ""),
        user_message=data.get("message", ""),
        result=result,
    )
    logger.debug(f"[TraceWorker] Traced session={data.get('session_id')}")


# ── 消费循环 ──────────────────────────────────────────────────────

def consume_loop(
    stream: str,
    group: str,
    consumer_name: str,
    handler: Callable[[dict], None],
) -> None:
    """
    通用消费循环：
      读取 → 处理 → ACK
      失败重试，超限转 Dead Letter
    """
    retry_counts: dict[str, int] = {}
    logger.info(f"[Worker] Starting consumer: {consumer_name} on {stream}")

    while _running:
        try:
            messages = read_group(stream, group, consumer_name, count=10, block_ms=2000)

            for _stream_name, entries in messages:
                for msg_id, fields in entries:
                    msg_id_str = msg_id.decode() if isinstance(msg_id, bytes) else msg_id
                    data = {
                        k.decode() if isinstance(k, bytes) else k:
                        v.decode() if isinstance(v, bytes) else v
                        for k, v in fields.items()
                    }

                    retries = retry_counts.get(msg_id_str, 0)
                    try:
                        t0 = time.monotonic()
                        handler(data)
                        elapsed = time.monotonic() - t0

                        ack(stream, group, msg_id_str)
                        retry_counts.pop(msg_id_str, None)
                        logger.info(
                            f"[Worker:{consumer_name}] ACK {msg_id_str} "
                            f"elapsed={elapsed:.2f}s"
                        )

                    except Exception as e:
                        retries += 1
                        retry_counts[msg_id_str] = retries
                        logger.warning(
                            f"[Worker:{consumer_name}] FAIL {msg_id_str} "
                            f"attempt={retries}/{MAX_RETRIES} error={e}"
                        )

                        if retries >= MAX_RETRIES:
                            logger.error(
                                f"[Worker:{consumer_name}] DEAD {msg_id_str} "
                                f"after {MAX_RETRIES} retries"
                            )
                            publish_dead(stream, data, str(e))
                            ack(stream, group, msg_id_str)   # ACK 掉，不再重试
                            retry_counts.pop(msg_id_str, None)

        except Exception as e:
            if _running:
                logger.error(f"[Worker:{consumer_name}] Loop error: {e}, retrying in 5s")
                time.sleep(5)

    logger.info(f"[Worker] {consumer_name} stopped")


# ── 优雅退出 ──────────────────────────────────────────────────────

def _handle_signal(signum, frame):
    global _running
    logger.info(f"Received signal {signum}, shutting down workers...")
    _running = False


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT,  _handle_signal)


# ── 启动入口 ──────────────────────────────────────────────────────

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    threads = []

    if mode in ("all", "eval"):
        t = threading.Thread(
            target=consume_loop,
            args=(EVAL_STREAM, EVAL_GROUP, "eval-worker-1", handle_eval),
            daemon=True,
            name="eval-worker",
        )
        threads.append(t)

    if mode in ("all", "trace"):
        t = threading.Thread(
            target=consume_loop,
            args=(TRACE_STREAM, TRACE_GROUP, "trace-worker-1", handle_trace),
            daemon=True,
            name="trace-worker",
        )
        threads.append(t)

    for t in threads:
        t.start()

    logger.info(f"Worker started in mode={mode}, threads={[t.name for t in threads]}")

    # 主线程等待，直到收到退出信号
    while _running:
        time.sleep(1)

    for t in threads:
        t.join(timeout=10)

    logger.info("All workers stopped")


if __name__ == "__main__":
    main()
