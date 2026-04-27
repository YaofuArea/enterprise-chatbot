"""Text-to-SQL — 自然语言 → SQL → 执行 → 结果，带权限控制和审计"""
import json
import logging
from typing import Any

from src.llm.gateway import chat
from src.database.connection import get_cursor
from src.database.models import AuditLog
from src.text_to_sql.permissions import UserPermission, inject_row_filter, check_table_access

logger = logging.getLogger(__name__)

# 数据库 Schema 描述（告诉 Claude 有哪些表和字段）
DB_SCHEMA = """
数据库包含以下业务表：

transactions (交易记录)
  - id BIGINT
  - user_id TEXT
  - amount DECIMAL
  - currency TEXT
  - type TEXT ('deposit'|'withdrawal'|'transfer')
  - status TEXT ('pending'|'completed'|'failed')
  - created_at TIMESTAMPTZ

accounts (账户信息)
  - id BIGINT
  - user_id TEXT
  - balance DECIMAL
  - currency TEXT
  - account_type TEXT ('savings'|'checking')
  - created_at TIMESTAMPTZ
"""

SYSTEM_PROMPT = f"""你是一个专业的数据库查询助手。
根据用户的自然语言问题，生成对应的 PostgreSQL SQL 查询语句。

规则：
1. 只生成 SELECT 语句，禁止 INSERT/UPDATE/DELETE/DROP 等修改操作
2. 只使用以下数据库 Schema 中的表和字段
3. 始终添加 LIMIT 子句（最大 1000）
4. 直接返回 SQL，不要加 markdown 代码块，不要解释

{DB_SCHEMA}
"""


def text_to_sql(
    user_query: str,
    permission: UserPermission,
    tracer=None,
) -> dict[str, Any]:
    """
    将自然语言转成 SQL，执行后返回结果，全程记录审计日志。

    返回：
    {
        "sql": str,
        "results": list[dict],
        "row_count": int,
        "error": str | None,
    }
    """
    # Step 1: LLM 生成 SQL（Gateway 自动 trace 到 Langfuse）
    result = chat(
        messages=[{"role": "user", "content": user_query}],
        system=SYSTEM_PROMPT,
        max_tokens=1024,
        session_id=permission.user_id,
        span_name="text_to_sql_generation",
        cache_system=True,
    )
    generated_sql = result["content"].strip()

    # Step 2: 权限校验 — 表级访问控制
    allowed, reason = check_table_access(generated_sql, permission)
    if not allowed:
        _write_audit(permission.user_id, user_query, generated_sql, error=reason)
        return {"sql": generated_sql, "results": [], "row_count": 0, "error": reason}

    # Step 3: 注入行级过滤（普通用户只看自己的数据）
    safe_sql = inject_row_filter(generated_sql, permission)

    # Step 4: 执行 SQL
    try:
        results = _execute_sql(safe_sql)
        _write_audit(permission.user_id, user_query, safe_sql, result_summary=f"{len(results)} rows")
        return {
            "sql": safe_sql,
            "results": results,
            "row_count": len(results),
            "error": None,
        }
    except Exception as e:
        error_msg = str(e)
        logger.error(f"SQL execution failed: {error_msg}")
        _write_audit(permission.user_id, user_query, safe_sql, error=error_msg)
        return {"sql": safe_sql, "results": [], "row_count": 0, "error": error_msg}


def _execute_sql(sql: str) -> list[dict]:
    """执行只读 SQL，结果转为字典列表。"""
    with get_cursor() as cur:
        cur.execute(sql)
        rows = cur.fetchall()
        return [dict(row) for row in rows]


def _write_audit(
    user_id: str,
    user_input: str,
    generated_sql: str,
    result_summary: str | None = None,
    error: str | None = None,
) -> None:
    log = AuditLog(
        user_id=user_id,
        query_type="text_to_sql",
        user_input=user_input,
        generated_sql=generated_sql,
        result_summary=result_summary or error,
        metadata={"error": error} if error else {},
    )
    try:
        with get_cursor() as cur:
            cur.execute(
                """
                INSERT INTO audit_logs
                    (user_id, query_type, user_input, generated_sql, result_summary, metadata)
                VALUES
                    (%(user_id)s, %(query_type)s, %(user_input)s,
                     %(generated_sql)s, %(result_summary)s, %(metadata)s::jsonb)
                """,
                {
                    "user_id": log.user_id,
                    "query_type": log.query_type,
                    "user_input": log.user_input,
                    "generated_sql": log.generated_sql,
                    "result_summary": log.result_summary,
                    "metadata": json.dumps(log.metadata),
                },
            )
    except Exception as e:
        logger.error(f"Failed to write audit log: {e}")
