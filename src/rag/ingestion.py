"""文档入库 Pipeline — 切片 → 双向量化 → 写入 PostgreSQL"""
import re
import logging
from typing import Any

from src.database.connection import get_cursor
from src.database.models import DocumentChunk
from src.embeddings import local_embedder, api_embedder

logger = logging.getLogger(__name__)

# 默认切片配置
CHUNK_SIZE = 512        # 字符数
CHUNK_OVERLAP = 64


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """按句子边界切片，保留 overlap 字符的上下文重叠。"""
    # 按中英文句子结尾拆分
    sentences = re.split(r'(?<=[。！？.!?])\s*', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks, current, current_len = [], [], 0
    for sentence in sentences:
        slen = len(sentence)
        if current_len + slen > chunk_size and current:
            chunks.append("".join(current))
            # 保留最后 overlap 个字符的句子作为重叠
            overlap_text, overlap_len = [], 0
            for s in reversed(current):
                if overlap_len + len(s) > overlap:
                    break
                overlap_text.insert(0, s)
                overlap_len += len(s)
            current, current_len = overlap_text, overlap_len
        current.append(sentence)
        current_len += slen

    if current:
        chunks.append("".join(current))

    return chunks


def ingest_document(
    content: str,
    metadata: dict[str, Any] | None = None,
    chunk_size: int = CHUNK_SIZE,
) -> list[int]:
    """
    将一篇文档切片、双向量化后写入数据库。
    返回写入的文档行 ID 列表。
    """
    metadata = metadata or {}
    chunks = split_text(content, chunk_size=chunk_size)

    if not chunks:
        logger.warning("Document produced no chunks, skipping")
        return []

    logger.info(f"Ingesting {len(chunks)} chunks for document: {metadata.get('source', 'unknown')}")

    # 批量生成双向量
    local_embeddings = local_embedder.embed_texts(chunks)
    api_embeddings = api_embedder.embed_texts(chunks, input_type="document")

    doc_chunks = [
        DocumentChunk(
            content=chunk,
            metadata={**metadata, "chunk_index": i, "total_chunks": len(chunks)},
            embedding_local=local_embeddings[i],
            embedding_api=api_embeddings[i],
        )
        for i, chunk in enumerate(chunks)
    ]

    return _insert_chunks(doc_chunks)


def _insert_chunks(chunks: list[DocumentChunk]) -> list[int]:
    """批量写入，同时生成全文检索索引。"""
    ids = []
    with get_cursor() as cur:
        for chunk in chunks:
            cur.execute(
                """
                INSERT INTO documents (content, metadata, embedding_local, embedding_api, ts_content)
                VALUES (
                    %(content)s,
                    %(metadata)s,
                    %(embedding_local)s::vector,
                    %(embedding_api)s::vector,
                    to_tsvector('simple', %(content)s)
                )
                RETURNING id
                """,
                {
                    "content": chunk.content,
                    "metadata": psycopg2_json(chunk.metadata),
                    "embedding_local": str(chunk.embedding_local),
                    "embedding_api": str(chunk.embedding_api),
                },
            )
            row = cur.fetchone()
            ids.append(row["id"])

    logger.info(f"Inserted {len(ids)} chunks into documents table")
    return ids


def psycopg2_json(data: dict) -> str:
    import json
    return json.dumps(data, ensure_ascii=False)
