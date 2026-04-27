"""
四个专职子 Agent，每个只加载自己需要的 Skill
  QueryAgent      → RAG 文档检索问答
  DataAgent       → Text-to-SQL 数据查询
  ComplianceAgent → 合规风险独立检测（不依赖主流程）
  ActionAgent     → 主动推送 + 账户操作（全新能力）
"""
import json
import logging
from typing import Any

from src.llm.gateway import chat
from src.skills.registry import registry
from src.rag.retriever import retrieve
from src.text_to_sql.executor import text_to_sql
from src.text_to_sql.permissions import get_user_permission

logger = logging.getLogger(__name__)


# ── Query Agent ───────────────────────────────────────────────────

class QueryAgent:
    """只加载 RAG Skill，专注文档检索与知识问答。"""

    def __init__(self):
        self.skill = registry.load("rag")   # 动态加载，只拿需要的

    def run(self, query: str, session_id: str = "") -> dict[str, Any]:
        chunks  = retrieve(query, top_k=5)
        context = "\n\n---\n\n".join(
            f"[来源: {c.metadata.get('source', '未知')}]\n{c.content}"
            for c in chunks
        )

        # System Prompt = Skill 定义的基础 Prompt + 本次检索到的 Context
        # 两者分开，基础 Prompt 可被 Prompt Cache 缓存
        system_with_context = (
            f"{self.skill.system_prompt}\n\n"
            f"当前检索到的知识库内容：\n{context}"
        )

        result = chat(
            messages=[{"role": "user", "content": query}],
            system=system_with_context,
            max_tokens=2048,
            session_id=session_id,
            span_name="query_agent",
            cache_system=True,
        )

        sources = list(dict.fromkeys(
            c.metadata.get("source") for c in chunks if c.metadata.get("source")
        ))
        return {
            "answer":           result["content"],
            "sources":          sources,
            "retrieved_chunks": [c.model_dump() for c in chunks],
            "usage":            result["usage"],
            "agent":            "query_agent",
        }


# ── Data Agent ────────────────────────────────────────────────────

class DataAgent:
    """只加载 SQL Skill，专注数据查询与分析。"""

    def __init__(self):
        self.skill = registry.load("sql")

    def run(self, query: str, user_id: str, user_role: str, session_id: str = "") -> dict[str, Any]:
        permission = get_user_permission(user_id, user_role)
        sql_result = text_to_sql(query, permission)

        if sql_result["error"]:
            answer = f"查询出错：{sql_result['error']}"
        elif not sql_result["results"]:
            answer = "未找到符合条件的数据。"
        else:
            data_str = json.dumps(sql_result["results"][:20], ensure_ascii=False, indent=2)
            summary  = chat(
                messages=[{
                    "role": "user",
                    "content": (
                        f"用户问题：{query}\n\n"
                        f"查询结果（共 {sql_result['row_count']} 条）：\n{data_str}\n\n"
                        "请用简洁友好的语言总结这些数据，回答用户的问题。"
                    ),
                }],
                system=self.skill.system_prompt,
                max_tokens=1024,
                session_id=session_id,
                span_name="data_agent",
                cache_system=True,
            )
            answer = summary["content"]

        return {
            "answer":     answer,
            "sql_result": sql_result,
            "agent":      "data_agent",
        }


# ── Compliance Agent ──────────────────────────────────────────────

class ComplianceAgent:
    """
    独立合规检测 Agent — 不依赖 Guardrail 模型，用 LLM 做细粒度风险分析。
    可单独对对话全程做事后合规审查。
    """

    def __init__(self):
        self.skill = registry.load("compliance")

    def check(self, text: str, session_id: str = "") -> dict[str, Any]:
        result = chat(
            messages=[{
                "role": "user",
                "content": (
                    f"请对以下文本进行合规检查：\n\n{text}\n\n"
                    "以 JSON 格式返回：\n"
                    '{"risk_level": "none|low|medium|high", '
                    '"risk_type": "风险类别或null", '
                    '"confidence": 0.0, '
                    '"explanation": "简短说明"}'
                ),
            }],
            system=self.skill.system_prompt,
            model="anthropic/claude-haiku-4-5",   # 合规检查用轻量模型
            max_tokens=256,
            session_id=session_id,
            span_name="compliance_agent",
            cache_system=True,
        )

        try:
            data = json.loads(result["content"])
        except json.JSONDecodeError:
            data = {"risk_level": "none", "risk_type": None, "confidence": 0.0, "explanation": "parse_error"}

        is_compliant = data.get("risk_level", "none") in ("none", "low")
        logger.info(
            f"[ComplianceAgent] risk={data.get('risk_level')} "
            f"type={data.get('risk_type')} confidence={data.get('confidence')}"
        )
        return {**data, "is_compliant": is_compliant}


# ── Action Agent ──────────────────────────────────────────────────

class ActionAgent:
    """
    主动服务 Agent（新能力）。
    根据用户账户状态主动生成建议，或执行用户授权的账户操作。
    """

    def __init__(self):
        self.skill = registry.load("action")

    def suggest(self, user_id: str, session_id: str = "") -> dict[str, Any]:
        """
        主动分析用户账户，生成个性化建议推送。
        （实际查询走 DataAgent，这里只做建议生成）
        """
        # 拉取账户摘要（简化版，生产环境调 DataAgent）
        account_summary = self._get_account_summary(user_id)

        result = chat(
            messages=[{
                "role": "user",
                "content": (
                    f"用户 {user_id} 的账户摘要：\n{account_summary}\n\n"
                    "请根据账户状况生成 1-3 条主动服务建议，以 JSON 数组返回：\n"
                    '[{"type": "建议类型", "title": "标题", "message": "具体内容", "priority": "high|medium|low"}]'
                ),
            }],
            system=self.skill.system_prompt,
            max_tokens=512,
            session_id=session_id,
            span_name="action_agent_suggest",
            cache_system=True,
        )

        try:
            suggestions = json.loads(result["content"])
        except json.JSONDecodeError:
            suggestions = []

        logger.info(f"[ActionAgent] Generated {len(suggestions)} suggestions for user={user_id}")
        return {"suggestions": suggestions, "user_id": user_id, "agent": "action_agent"}

    def execute(self, user_id: str, action_type: str, params: dict, session_id: str = "") -> dict[str, Any]:
        """
        执行用户授权的操作（转账、设置提醒等）。
        所有操作执行前必须有明确的用户确认（在 API 层校验）。
        """
        result = chat(
            messages=[{
                "role": "user",
                "content": (
                    f"用户 {user_id} 请求执行操作：{action_type}\n"
                    f"操作参数：{json.dumps(params, ensure_ascii=False)}\n\n"
                    "请确认操作合理性并生成执行摘要，以 JSON 返回：\n"
                    '{"feasible": true, "summary": "操作说明", "warnings": []}'
                ),
            }],
            system=self.skill.system_prompt,
            max_tokens=256,
            session_id=session_id,
            span_name="action_agent_execute",
        )

        try:
            data = json.loads(result["content"])
        except json.JSONDecodeError:
            data = {"feasible": False, "summary": "执行失败", "warnings": ["解析错误"]}

        return {**data, "action_type": action_type, "user_id": user_id, "agent": "action_agent"}

    def _get_account_summary(self, user_id: str) -> str:
        """从数据库拉取账户摘要（简化实现）。"""
        from src.database.connection import get_cursor
        try:
            with get_cursor() as cur:
                cur.execute(
                    "SELECT balance, currency, account_type FROM accounts WHERE user_id = %(uid)s LIMIT 3",
                    {"uid": user_id},
                )
                rows = cur.fetchall()
                if rows:
                    return "\n".join(
                        f"账户类型={r['account_type']} 余额={r['balance']}{r['currency']}"
                        for r in rows
                    )
        except Exception:
            pass
        return "账户信息暂时无法获取"
