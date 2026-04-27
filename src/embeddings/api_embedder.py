"""API Embedding — Voyage AI (voyage-multilingual-2, 1024 维)"""
import voyageai
import logging
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import settings

logger = logging.getLogger(__name__)

_client: voyageai.Client | None = None


def get_client() -> voyageai.Client:
    global _client
    if _client is None:
        _client = voyageai.Client(api_key=settings.voyage_api_key)
    return _client


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
def embed_texts(texts: list[str], input_type: str = "document") -> list[list[float]]:
    """
    批量生成 Voyage AI 向量。
    input_type: 'document'（入库）| 'query'（查询时）
    """
    client = get_client()
    result = client.embed(
        texts,
        model=settings.voyage_model,
        input_type=input_type,
    )
    return [e for e in result.embeddings]


def embed_text(text: str, input_type: str = "document") -> list[float]:
    return embed_texts([text], input_type=input_type)[0]


def embed_query(query: str) -> list[float]:
    """查询时用 'query' 类型，检索准确率更高。"""
    return embed_text(query, input_type="query")
