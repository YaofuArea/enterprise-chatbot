"""
Main Agent — 统一入口，路由到专职子 Agent

职责：
  1. 接收用户输入
  2. 判断意图（路由）
  3. 委托给对应子 Agent
  4. Compliance Agent 独立并行检查输出
  5. 返回结构化结果
"""
import logging
from typing import Any

from src.llm.gateway import chat
from src.skills.registry import registry
from src.agent.sub_agents import QueryAgent, DataAgent, ComplianceAgent, ActionAgent

logger = logging.getLogger(__name__)

ROUTER_PROMPT = """你是智能客服路由器。根据用户问题，判断应该调用哪个 Agent：

- "rag"    知识库问答（产品、政策、流程、操作指引）
- "sql"    数据查询（余额、交易记录、账单）
- "action" 主动操作（设置提醒、推送建议、执行操作）
- "chat"   闲聊、问候、简单对话

只回复一个单词。"""


class MainAgent:
    """
    主 Agent：路由 + 编排。
    自身不执行业务逻辑，只加载 Router 能力，其余按需委托子 Agent。
    """

    def __init__(self):
        # Main Agent 只加载 chat skill 用于兜底回复
        self.chat_skill  = registry.load("chat")

        # 子 Agent 按需实例化（懒加载思路：首次调用时初始化）
        self._query_agent      = None
        self._data_agent       = None
        self._compliance_agent = None
        self._action_agent     = None

    # ── 懒加载子 Agent ──────────────────────────────────────────────

    @property
    def query_agent(self) -> QueryAgent:
        if not self._query_agent:
            self._query_agent = QueryAgent()
        return self._query_agent

    @property
    def data_agent(self) -> DataAgent:
        if not self._data_agent:
            self._data_agent = DataAgent()
        return self._data_agent

    @property
    def compliance_agent(self) -> ComplianceAgent:
        if not self._compliance_agent:
            self._compliance_agent = ComplianceAgent()
        return self._compliance_agent

    @property
    def action_agent(self) -> ActionAgent:
        if not self._action_agent:
            self._action_agent = ActionAgent()
        return self._action_agent

    # ── 主入口 ──────────────────────────────────────────────────────

    def run(
        self,
        user_message: str,
        history: list[dict] | None = None,
        user_id: str = "anonymous",
        user_role: str = "user",
        session_id: str = "",
    ) -> dict[str, Any]:

        # Step 1: 路由意图（Main Agent 唯一的 LLM 调用）
        intent = self._route(user_message, session_id)
        logger.info(f"[MainAgent] intent={intent} user={user_id} session={session_id}")

        messages = (history or []) + [{"role": "user", "content": user_message}]

        # Step 2: 委托给专职子 Agent
        if intent == "rag":
            result = self.query_agent.run(user_message, session_id)

        elif intent == "sql":
            result = self.data_agent.run(user_message, user_id, user_role, session_id)

        elif intent == "action":
            result = self.action_agent.suggest(user_id, session_id)
            # 把建议转成自然语言回复
            if result["suggestions"]:
                items = "\n".join(
                    f"• [{s['type']}] {s['title']}：{s['message']}"
                    for s in result["suggestions"]
                )
                result["answer"] = f"根据您的账户情况，我有以下建议：\n{items}"
            else:
                result["answer"] = "暂时没有需要提醒您的事项。"

        else:  # chat 兜底
            chat_result = chat(
                messages=messages,
                system=self.chat_skill.system_prompt,
                max_tokens=512,
                session_id=session_id,
                span_name="chat_agent",
                cache_system=True,
            )
            result = {"answer": chat_result["content"], "agent": "chat_agent"}

        # Step 3: Compliance Agent 独立检查输出（不影响响应速度，可改为异步）
        answer = result.get("answer", "")
        compliance = self.compliance_agent.check(answer, session_id)
        if not compliance["is_compliant"] and compliance.get("risk_level") == "high":
            logger.warning(f"[ComplianceAgent] HIGH RISK OUTPUT blocked. risk={compliance['risk_type']}")
            result["answer"] = "抱歉，该回答涉及合规风险，已被拦截。请联系人工客服。"
            result["compliance_blocked"] = True

        return {
            "answer":     result.get("answer", ""),
            "intent":     intent,
            "sources":    result.get("sources", []),
            "sql_result": result.get("sql_result", {}),
            "usage":      result.get("usage", {}),
            "agent":      result.get("agent", intent),
            "compliance": compliance,
        }

    def _route(self, user_message: str, session_id: str) -> str:
        result = chat(
            messages=[{"role": "user", "content": user_message}],
            system=ROUTER_PROMPT,
            max_tokens=10,
            session_id=session_id,
            span_name="main_agent_router",
            cache_system=True,
        )
        intent = result["content"].strip().lower()
        return intent if intent in ("rag", "sql", "action", "chat") else "rag"


# 全局单例
main_agent = MainAgent()
