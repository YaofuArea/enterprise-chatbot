from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # Claude (Anthropic)
    anthropic_api_key: str
    claude_model: str = "claude-opus-4-7"

    # Voyage AI Embedding
    voyage_api_key: str
    voyage_model: str = "voyage-multilingual-2"

    # 本地 Embedding
    local_embed_model: str = "BAAI/bge-m3"
    local_embed_device: str = "cpu"

    # PostgreSQL
    database_url: str
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "chatbot"
    postgres_password: str = "chatbot123"
    postgres_db: str = "chatbot_db"

    # Langfuse
    langfuse_secret_key: str = ""
    langfuse_public_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    # 应用
    app_env: str = "development"
    app_port: int = 8000
    log_level: str = "INFO"

    # Redis（L1 缓存）
    redis_url: str = "redis://localhost:6379/0"
    redis_ttl_seconds: int = 300           # L1 精确缓存 TTL：5 分钟

    # Semantic Cache（L2）
    semantic_cache_ttl_seconds: int = 3600  # L2 语义缓存 TTL：1 小时
    semantic_cache_threshold: float = 0.92  # 余弦相似度阈值，超过则命中

    # 飞轮评估阈值
    eval_score_threshold: float = 0.7

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
