"""本地 Embedding 模型 — BAAI/bge-m3 (1024 维，中英双语)"""
from sentence_transformers import SentenceTransformer
import numpy as np
import logging

from src.config import settings

logger = logging.getLogger(__name__)

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """懒加载，首次调用时下载并缓存模型。"""
    global _model
    if _model is None:
        logger.info(f"Loading local embedding model: {settings.local_embed_model}")
        _model = SentenceTransformer(
            settings.local_embed_model,
            device=settings.local_embed_device,
        )
        logger.info("Local embedding model loaded")
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """批量生成本地向量，返回 list[list[float]]。"""
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,  # 余弦相似度需要归一化
        show_progress_bar=False,
    )
    return embeddings.tolist()


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]
