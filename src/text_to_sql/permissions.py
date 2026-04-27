"""行级权限管理 — 确保用户只能查询自己有权限的数据"""
from dataclasses import dataclass
from typing import Any


@dataclass
class UserPermission:
    user_id: str
    role: str           # 'user' | 'manager' | 'admin'
    allowed_tables: list[str]
    row_filter: dict[str, Any]   # 注入到 SQL 的行级过滤条件


# 简单的角色权限表（生产环境从数据库/LDAP 读取）
ROLE_TABLE_ACCESS: dict[str, list[str]] = {
    "user":    ["transactions", "accounts"],
    "manager": ["transactions", "accounts", "reports"],
    "admin":   ["transactions", "accounts", "reports", "users"],
}


def get_user_permission(user_id: str, role: str = "user") -> UserPermission:
    return UserPermission(
        user_id=user_id,
        role=role,
        allowed_tables=ROLE_TABLE_ACCESS.get(role, []),
        row_filter={"user_id": user_id} if role == "user" else {},
    )


def inject_row_filter(sql: str, permission: UserPermission) -> str:
    """
    在 SQL 的 WHERE 子句中注入行级过滤条件。
    manager/admin 不做行级过滤，只做表级。
    """
    if not permission.row_filter:
        return sql

    filter_parts = [
        f"{col} = '{val}'"
        for col, val in permission.row_filter.items()
    ]
    filter_clause = " AND ".join(filter_parts)

    sql_upper = sql.upper()
    if "WHERE" in sql_upper:
        # 在已有 WHERE 后追加
        where_pos = sql_upper.index("WHERE") + len("WHERE")
        return sql[:where_pos] + f" {filter_clause} AND" + sql[where_pos:]
    else:
        # 在 FROM 子句后注入 WHERE
        return sql + f" WHERE {filter_clause}"


def check_table_access(sql: str, permission: UserPermission) -> tuple[bool, str]:
    """
    检查 SQL 是否只访问用户有权限的表。
    返回 (allowed: bool, reason: str)
    """
    sql_lower = sql.lower()
    for table in _extract_tables(sql_lower):
        if table not in permission.allowed_tables:
            return False, f"Access denied: table '{table}' is not accessible for role '{permission.role}'"
    return True, "ok"


def _extract_tables(sql: str) -> list[str]:
    """粗略提取 SQL 中的表名（FROM 和 JOIN 后面的词）。"""
    import re
    tables = re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', sql)
    return list(set(tables))
