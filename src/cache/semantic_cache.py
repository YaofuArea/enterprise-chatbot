"""
L2 Semantic Cache — 语义相似缓存
相似度 > threshold（默认 0.92）的问题复用已有答案，TTL 1 小时

原理：
  入库时：把问题向量化，存入 semantic_cache 表
  查询时：把新问题向量化，用 pgvector 找最近邻
          如果最近邻的余弦相似度 > 阈值 且未过期 → 命中
"""
import json
import logging
from datetime import datetime, timedelta
from typing import Any

from src.config import settings
from src.database.connection import get_cursor
from src.embeddings.local_embedder import embed_text

logger = logging.getLogger(__name__)


def get(query: str) -> dict | None:
    """
    语义检索缓存。
    返回命中的缓存结果，或 None。
    """
    q_vec = embed_text(query)
    now   = datetime.utcnow()

    with get_cursor() as cur:
        cur.execute(
            """
            SELECT id, answer, intent, metadata,
                   1 - (query_embedding <=> %(vec)s::vector) AS similarity
            FROM   semantic_cache
            WHERE  expires_at > %(now)s
            ORDER  BY query_embedding <=> %(vec)s::vector
            LIMIT  1
            """,
            {"vec": str(q_vec), "now": now},
        )
        row = cur.fetchone()

    if not row:
        return None

    similarity = float(row["similarity"])
    if similarity < settings.semantic_cache_threshold:
        logger.debug(f"[L2 Semantic MISS] similarity={similarity:.3f} < {settings.semantic_cache_threshold}")
        return None

    # 命中 → 更新 hit_count
    with get_cursor() as cur:
        cur.execute(
            "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = %(id)s",
            {"id": row["id"]},
        )

    logger.info(f"[L2 Semantic HIT] similarity={similarity:.3f} query={query[:40]}")
    return {
        "answer":   row["answer"],
        "intent":   row["intent"],
        "sources":  row["metadata"].get("sources", []) if row["metadata"] else [],
        "cache":    "semantic",
        "similarity": round(similarity, 4),
    }


def set(query: str, result: dict[str, Any]) -> None:
    """把一条成功的对话结果写入语义缓存。只缓存 RAG 和 chat，不缓存 SQL（数据动态）。"""
    intent = result.get("intent", "")
    if intent == "sql":
        return   # SQL 结果实时性强，不缓存

    q_vec    = embed_text(query)
    expires  = datetime.utcnow() + timedelta(seconds=settings.semantic_cache_ttl_seconds)
    metadata = {"sources": result.get("sources", [])}

    with get_cursor() as cur:
        cur.execute(
            """
            INSERT INTO semantic_cache
                (query_text, query_embedding, answer, intent, metadata, expires_at)
            VALUES
                (%(query)s, %(vec)s::vector, %(answer)s, %(intent)s, %(meta)s::jsonb, %(exp)s)
            """,
            {
                "query":  query,
                "vec":    str(q_vec),
                "answer": result.get("answer", ""),
                "intent": intent,
                "meta":   json.dumps(metadata, ensure_ascii=False),
                "exp":    expires,
            },
        )
    logger.debug(f"[L2 Semantic SET] intent={intent} query={query[:40]}")


def cleanup_expired() -> int:
    """清理过期条目（可定期调用）。"""
    with get_cursor() as cur:
        cur.execute("DELETE FROM semantic_cache WHERE expires_at < NOW()")
        count = cur.rowcount
    if count:
        logger.info(f"Semantic cache: cleaned {count} expired entries")
    return count
