-- 启用 pgvector 插件
CREATE EXTENSION IF NOT EXISTS vector;

-- 创建 Langfuse 数据库（与主库共用 Postgres 实例）
CREATE DATABASE langfuse_db;

-- ============================================================
-- 知识库文档表（RAG 核心）
-- ============================================================
CREATE TABLE IF NOT EXISTS documents (
    id              BIGSERIAL PRIMARY KEY,
    content         TEXT        NOT NULL,
    metadata        JSONB       NOT NULL DEFAULT '{}',

    -- 双向量字段
    embedding_local VECTOR(1024),   -- bge-m3 (1024 维)
    embedding_api   VECTOR(1024),   -- voyage-multilingual-2 (1024 维)

    -- 全文检索（中英文）
    ts_content      TSVECTOR,

    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 向量索引（HNSW，查询速度快）
CREATE INDEX IF NOT EXISTS idx_doc_embed_local
    ON documents USING hnsw (embedding_local vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_doc_embed_api
    ON documents USING hnsw (embedding_api vector_cosine_ops);

-- 全文索引
CREATE INDEX IF NOT EXISTS idx_doc_ts
    ON documents USING GIN (ts_content);

-- metadata 索引（按来源、分类过滤）
CREATE INDEX IF NOT EXISTS idx_doc_metadata
    ON documents USING GIN (metadata);

-- ============================================================
-- 对话历史表
-- ============================================================
CREATE TABLE IF NOT EXISTS conversations (
    id          BIGSERIAL PRIMARY KEY,
    session_id  TEXT        NOT NULL,
    user_id     TEXT        NOT NULL,
    role        TEXT        NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT        NOT NULL,
    metadata    JSONB       NOT NULL DEFAULT '{}',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_conv_session ON conversations (session_id);
CREATE INDEX IF NOT EXISTS idx_conv_user    ON conversations (user_id);

-- ============================================================
-- 审计日志表（Text-to-SQL 查询记录）
-- ============================================================
CREATE TABLE IF NOT EXISTS audit_logs (
    id              BIGSERIAL PRIMARY KEY,
    user_id         TEXT        NOT NULL,
    query_type      TEXT        NOT NULL,   -- 'text_to_sql' | 'rag' | 'agent'
    user_input      TEXT        NOT NULL,
    generated_sql   TEXT,                   -- Text-to-SQL 专用
    result_summary  TEXT,
    metadata        JSONB       NOT NULL DEFAULT '{}',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_user ON audit_logs (user_id);
CREATE INDEX IF NOT EXISTS idx_audit_type ON audit_logs (query_type);

-- ============================================================
-- 数据飞轮：对话评分表
-- ============================================================
CREATE TABLE IF NOT EXISTS conversation_evals (
    id              BIGSERIAL PRIMARY KEY,
    conversation_id BIGINT      REFERENCES conversations(id),
    session_id      TEXT        NOT NULL,
    score           FLOAT,                  -- LLM 自动打分 0~1
    dimensions      JSONB       NOT NULL DEFAULT '{}',  -- 各维度分数
    feedback        TEXT,                   -- 人工标注反馈
    status          TEXT        NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'scored', 'annotated')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_eval_status ON conversation_evals (status);
CREATE INDEX IF NOT EXISTS idx_eval_score  ON conversation_evals (score);

-- ============================================================
-- L2 Semantic Cache（语义缓存）
-- ============================================================
CREATE TABLE IF NOT EXISTS semantic_cache (
    id              BIGSERIAL PRIMARY KEY,
    query_text      TEXT        NOT NULL,
    query_embedding VECTOR(1024),               -- bge-m3 向量
    answer          TEXT        NOT NULL,
    intent          TEXT,                       -- 'rag' | 'chat'
    metadata        JSONB       NOT NULL DEFAULT '{}',
    hit_count       INT         NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at      TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_scache_embed
    ON semantic_cache USING hnsw (query_embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_scache_expires
    ON semantic_cache (expires_at);

-- ============================================================
-- Iteration：Prompt 改进建议表
-- ============================================================
CREATE TABLE IF NOT EXISTS prompt_improvement_suggestions (
    id                   BIGSERIAL PRIMARY KEY,
    node_name            TEXT        NOT NULL,   -- 'rag' | 'sql' | 'chat' | 'router'
    main_failure         TEXT        NOT NULL,   -- 'accuracy' | 'helpfulness' | 'safety'
    avg_score            FLOAT,
    sample_count         INT,
    failure_pattern      TEXT,
    root_cause           TEXT,
    current_prompt       TEXT,
    suggested_prompt     TEXT,
    expected_improvement TEXT,
    status               TEXT        NOT NULL DEFAULT 'pending'
                         CHECK (status IN ('pending', 'approved', 'rejected')),
    created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_suggestion_status ON prompt_improvement_suggestions (status);

-- ============================================================
-- 自动更新 updated_at
-- ============================================================
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_documents_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();
