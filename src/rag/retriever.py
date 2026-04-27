"""混合检索 — 向量（本地）+ 向量（API）+ 全文关键词，RRF 三路融合"""
import logging
from typing import Any

from src.database.connection import get_cursor
from src.database.models import RetrievedChunk
from src.embeddings import local_embedder, api_embedder

logger = logging.getLogger(__name__)

RRF_K = 60          # RRF 公式中的常数，经验值
TOP_K = 20          # 每路召回数量
FINAL_TOP_K = 5     # 最终返回给 LLM 的数量


def retrieve(
    query: str,
    top_k: int = FINAL_TOP_K,
    metadata_filter: dict[str, Any] | None = None,
) -> list[RetrievedChunk]:
    """
    三路混合检索：
      A: 本地模型向量检索
      B: Voyage AI 向量检索
      C: PostgreSQL 全文检索
    RRF 融合后返回 top_k 条。
    """
    # 生成双向量（查询时用 'query' 类型提升准确率）
    q_local = local_embedder.embed_text(query)
    q_api = api_embedder.embed_query(query)

    filter_clause, filter_params = _build_filter(metadata_filter)

    with get_cursor() as cur:
        cur.execute(
            _hybrid_sql(filter_clause),
            {
                "q_local": str(q_local),
                "q_api": str(q_api),
                "q_text": query,
                "top_k": TOP_K,
                "rrf_k": RRF_K,
                "final_k": top_k,
                **filter_params,
            },
        )
        rows = cur.fetchall()

    results = [
        RetrievedChunk(
            id=row["id"],
            content=row["content"],
            metadata=row["metadata"],
            rrf_score=float(row["rrf_score"]),
        )
        for row in rows
    ]

    logger.debug(f"Retrieved {len(results)} chunks for query: {query[:50]}...")
    return results


def _hybrid_sql(filter_clause: str) -> str:
    return f"""
    WITH
    -- 路 A: 本地模型向量检索
    vec_local AS (
        SELECT id,
               ROW_NUMBER() OVER (ORDER BY embedding_local <=> %(q_local)s::vector) AS rank
        FROM   documents
        {filter_clause}
        ORDER  BY embedding_local <=> %(q_local)s::vector
        LIMIT  %(top_k)s
    ),
    -- 路 B: Voyage API 向量检索
    vec_api AS (
        SELECT id,
               ROW_NUMBER() OVER (ORDER BY embedding_api <=> %(q_api)s::vector) AS rank
        FROM   documents
        {filter_clause}
        ORDER  BY embedding_api <=> %(q_api)s::vector
        LIMIT  %(top_k)s
    ),
    -- 路 C: 全文关键词检索
    fts AS (
        SELECT id,
               ROW_NUMBER() OVER (
                   ORDER BY ts_rank(ts_content, plainto_tsquery('simple', %(q_text)s)) DESC
               ) AS rank
        FROM   documents
        WHERE  ts_content @@ plainto_tsquery('simple', %(q_text)s)
        {("AND " + filter_clause.replace("WHERE", "").strip()) if filter_clause else ""}
        ORDER  BY ts_rank(ts_content, plainto_tsquery('simple', %(q_text)s)) DESC
        LIMIT  %(top_k)s
    ),
    -- RRF 三路融合
    combined AS (
        SELECT
            COALESCE(a.id, b.id, c.id) AS id,
            COALESCE(1.0 / (%(rrf_k)s + a.rank), 0) +
            COALESCE(1.0 / (%(rrf_k)s + b.rank), 0) +
            COALESCE(1.0 / (%(rrf_k)s + c.rank), 0) AS rrf_score
        FROM      vec_local a
        FULL JOIN vec_api   b ON a.id = b.id
        FULL JOIN fts       c ON COALESCE(a.id, b.id) = c.id
    )
    SELECT d.id, d.content, d.metadata, c.rrf_score
    FROM   combined c
    JOIN   documents d ON d.id = c.id
    ORDER  BY c.rrf_score DESC
    LIMIT  %(final_k)s
    """


def _build_filter(metadata_filter: dict[str, Any] | None) -> tuple[str, dict]:
    """把 metadata 过滤条件转成 SQL WHERE 子句。"""
    if not metadata_filter:
        return "", {}

    clauses, params = [], {}
    for i, (key, value) in enumerate(metadata_filter.items()):
        param_name = f"mf_{i}"
        clauses.append(f"metadata ->> '{key}' = %({param_name})s")
        params[param_name] = str(value)

    return "WHERE " + " AND ".join(clauses), params
