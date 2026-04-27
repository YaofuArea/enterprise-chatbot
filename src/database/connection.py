import psycopg2
import psycopg2.pool
import psycopg2.extras
from contextlib import contextmanager
from typing import Generator
import logging

from src.config import settings

logger = logging.getLogger(__name__)

# 线程安全的连接池，minconn=2, maxconn=20
_pool: psycopg2.pool.ThreadedConnectionPool | None = None


def get_pool() -> psycopg2.pool.ThreadedConnectionPool:
    global _pool
    if _pool is None:
        _pool = psycopg2.pool.ThreadedConnectionPool(
            minconn=2,
            maxconn=20,
            dsn=settings.database_url,
        )
        logger.info("Database connection pool created")
    return _pool


def close_pool() -> None:
    global _pool
    if _pool:
        _pool.closeall()
        _pool = None
        logger.info("Database connection pool closed")


@contextmanager
def get_conn() -> Generator:
    """从连接池借一个连接，用完自动归还。"""
    pool = get_pool()
    conn = pool.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn)


@contextmanager
def get_cursor(cursor_factory=psycopg2.extras.RealDictCursor):
    """直接获取游标，结果以字典形式返回。"""
    with get_conn() as conn:
        cursor = conn.cursor(cursor_factory=cursor_factory)
        try:
            yield cursor
        finally:
            cursor.close()


def check_connection() -> bool:
    """健康检查：确认数据库可连通。"""
    try:
        with get_cursor() as cur:
            cur.execute("SELECT 1")
        return True
    except Exception as e:
        logger.error(f"Database connection check failed: {e}")
        return False
