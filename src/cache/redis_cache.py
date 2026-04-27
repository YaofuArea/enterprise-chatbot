"""L1 Redis 精确缓存 — 相同问题直接返回，TTL 5 分钟"""
import hashlib
import json
import logging
from functools import lru_cache
from typing import Any

import redis

from src.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_client() -> redis.Redis:
    return redis.from_url(settings.redis_url, decode_responses=True)


def _key(query: str, intent_hint: str = "") -> str:
    raw = f"{query.strip().lower()}|{intent_hint}"
    return "chatbot:l1:" + hashlib.sha256(raw.encode()).hexdigest()


def get(query: str, intent_hint: str = "") -> dict | None:
    """精确匹配查 Redis。命中返回缓存结果，未命中返回 None。"""
    try:
        client = get_client()
        data = client.get(_key(query, intent_hint))
        if data:
            logger.debug(f"[L1 Redis HIT] query={query[:40]}")
            return json.loads(data)
    except Exception as e:
        logger.warning(f"Redis get failed: {e}")
    return None


def set(query: str, result: dict[str, Any], intent_hint: str = "") -> None:
    """写入 Redis，TTL = settings.redis_ttl_seconds。"""
    try:
        client = get_client()
        client.setex(
            _key(query, intent_hint),
            settings.redis_ttl_seconds,
            json.dumps(result, ensure_ascii=False),
        )
        logger.debug(f"[L1 Redis SET] query={query[:40]} ttl={settings.redis_ttl_seconds}s")
    except Exception as e:
        logger.warning(f"Redis set failed: {e}")


def invalidate(query: str, intent_hint: str = "") -> None:
    try:
        get_client().delete(_key(query, intent_hint))
    except Exception as e:
        logger.warning(f"Redis delete failed: {e}")
