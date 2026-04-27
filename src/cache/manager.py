"""
三级缓存管理器

L1 Redis      精确匹配，~1ms，TTL 5分钟
L2 Semantic   向量相似，~10ms，TTL 1小时
L3 Prompt     Anthropic 内置，省 Token，已在 gateway.py 中配置

调用顺序：L1 → L2 → L3（透传给 LLM）→ 写回 L1 + L2
"""
import logging
from typing import Any

from src.cache import redis_cache, semantic_cache

logger = logging.getLogger(__name__)


def get_cached(query: str) -> dict | None:
    """
    按优先级查三级缓存。
    命中时在结果里标注 cache_level 供 Langfuse 追踪。
    """
    # L1: Redis 精确命中（最快）
    result = redis_cache.get(query)
    if result:
        result["cache_level"] = "L1_redis"
        logger.info(f"Cache L1 HIT | query={query[:50]}")
        return result

    # L2: 语义相似命中
    result = semantic_cache.get(query)
    if result:
        result["cache_level"] = "L2_semantic"
        # 语义命中也写回 L1，下次同问题更快
        redis_cache.set(query, result)
        logger.info(f"Cache L2 HIT | query={query[:50]}")
        return result

    # L3 由 gateway.py 的 cache_system=True 自动处理（Prompt Cache）
    logger.debug(f"Cache MISS (will hit LLM + L3 Prompt Cache) | query={query[:50]}")
    return None


def set_cache(query: str, result: dict[str, Any]) -> None:
    """LLM 返回结果后同时写入 L1 + L2。"""
    # 只缓存有效回答
    if not result.get("answer"):
        return

    cache_payload = {
        "answer":  result["answer"],
        "intent":  result.get("intent", ""),
        "sources": result.get("sources", []),
    }

    redis_cache.set(query, cache_payload)
    semantic_cache.set(query, result)


def get_stats() -> dict[str, Any]:
    """简单统计（供 /health 或监控使用）。"""
    try:
        from src.cache.redis_cache import get_client
        client = get_client()
        redis_info = client.info("stats")
        l1_hits   = redis_info.get("keyspace_hits", 0)
        l1_misses = redis_info.get("keyspace_misses", 0)
        total     = l1_hits + l1_misses
        l1_rate   = round(l1_hits / total, 3) if total else 0
    except Exception:
        l1_hits = l1_misses = l1_rate = "unavailable"

    from src.database.connection import get_cursor
    try:
        with get_cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) AS total, SUM(hit_count) AS hits FROM semantic_cache WHERE expires_at > NOW()"
            )
            row = cur.fetchone()
            l2_entries = row["total"]
            l2_hits    = row["hits"] or 0
    except Exception:
        l2_entries = l2_hits = "unavailable"

    return {
        "L1_redis":    {"hits": l1_hits, "misses": l1_misses, "hit_rate": l1_rate},
        "L2_semantic": {"active_entries": l2_entries, "total_hits": l2_hits},
        "L3_prompt":   "managed by Anthropic (see Langfuse usage.cache_read_input_tokens)",
    }
