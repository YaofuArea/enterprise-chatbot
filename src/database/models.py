from pydantic import BaseModel, Field
from typing import Any
from datetime import datetime


# ── 文档（知识库）────────────────────────────────────────────

class DocumentCreate(BaseModel):
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    id: int
    content: str
    metadata: dict[str, Any]
    created_at: datetime

    class Config:
        from_attributes = True


class DocumentChunk(BaseModel):
    """文档切片，入库前的单元。"""
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding_local: list[float] | None = None
    embedding_api: list[float] | None = None


# ── 对话历史 ──────────────────────────────────────────────────

class ConversationMessage(BaseModel):
    session_id: str
    user_id: str
    role: str           # 'user' | 'assistant'
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationRecord(ConversationMessage):
    id: int
    created_at: datetime


# ── 审计日志 ──────────────────────────────────────────────────

class AuditLog(BaseModel):
    user_id: str
    query_type: str     # 'text_to_sql' | 'rag' | 'agent'
    user_input: str
    generated_sql: str | None = None
    result_summary: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── 检索结果 ──────────────────────────────────────────────────

class RetrievedChunk(BaseModel):
    """混合检索返回的单条结果。"""
    id: int
    content: str
    metadata: dict[str, Any]
    rrf_score: float    # RRF 融合后的排名分
