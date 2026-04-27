"""LangGraph 主编排图"""
import logging
from typing import TypedDict, Any
from langgraph.graph import StateGraph, END

from src.agent.nodes import route_node, rag_node, sql_node, chat_node
from src.guardrail.checker import check_input, check_output, BLOCKED_RESPONSE
from src.cache.manager import get_cached, set_cache

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    # 输入
    messages: list[dict]        # 对话历史 [{"role": "user"|"assistant", "content": str}]
    user_id: str
    user_role: str
    session_id: str

    # Guardrail
    guardrail_blocked: bool

    # 路由
    intent: str                 # 'rag' | 'sql' | 'chat' | 'blocked'

    # 输出
    answer: str
    sources: list[str]
    retrieved_chunks: list[dict]
    sql_result: dict[str, Any]
    usage: dict[str, Any]


def guardrail_input_node(state: AgentState) -> AgentState:
    """输入 Guardrail：拦截不安全的用户输入。"""
    user_message = state["messages"][-1]["content"]
    is_safe, blocked_msg = check_input(user_message)
    if not is_safe:
        return {**state, "guardrail_blocked": True, "answer": blocked_msg, "intent": "blocked"}
    return {**state, "guardrail_blocked": False}


def guardrail_output_node(state: AgentState) -> AgentState:
    """输出 Guardrail：防止 LLM 被诱导输出不安全内容。"""
    is_safe, final_answer = check_output(state["answer"])
    return {**state, "answer": final_answer}


def _after_input_guardrail(state: AgentState) -> str:
    return "end" if state.get("guardrail_blocked") else "router"


def _route_decision(state: AgentState) -> str:
    return state.get("intent", "rag")


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # 注册所有节点
    graph.add_node("guardrail_input",  guardrail_input_node)
    graph.add_node("router",           route_node)
    graph.add_node("rag",              rag_node)
    graph.add_node("sql",              sql_node)
    graph.add_node("chat",             chat_node)
    graph.add_node("guardrail_output", guardrail_output_node)

    # 入口 → 输入 Guardrail
    graph.set_entry_point("guardrail_input")

    # 输入 Guardrail → 路由（安全）或 直接结束（被拦截）
    graph.add_conditional_edges(
        "guardrail_input",
        _after_input_guardrail,
        {"router": "router", "end": END},
    )

    # 路由 → 三条执行路径
    graph.add_conditional_edges(
        "router",
        _route_decision,
        {"rag": "rag", "sql": "sql", "chat": "chat"},
    )

    # 所有执行节点 → 输出 Guardrail → 结束
    for node in ("rag", "sql", "chat"):
        graph.add_edge(node, "guardrail_output")
    graph.add_edge("guardrail_output", END)

    return graph.compile()


# 单例：应用启动时编译一次
chatbot_graph = build_graph()


def run_chat(
    user_message: str,
    history: list[dict] | None = None,
    user_id: str = "anonymous",
    user_role: str = "user",
    session_id: str = "",
) -> dict[str, Any]:
    """
    对外统一入口。
    流程：三级缓存 → Guardrail(输入) → MainAgent 编排 → Guardrail(输出) → 写缓存
    """
    from src.guardrail.checker import check_input, check_output, BLOCKED_RESPONSE
    from src.agent.main_agent import main_agent

    # ── L1 / L2 缓存（SQL 不缓存，实时数据）───────────────────────
    cached = get_cached(user_message)
    if cached:
        logger.info(f"Cache {cached.get('cache_level')} served | session={session_id}")
        return {**cached, "cache_level": cached.get("cache_level")}

    # ── 输入 Guardrail（Fine-tuned 模型）─────────────────────────
    is_safe, blocked_msg = check_input(user_message)
    if not is_safe:
        return {
            "answer": blocked_msg, "intent": "blocked",
            "sources": [], "sql_result": {}, "usage": {}, "cache_level": "none",
        }

    # ── MainAgent 编排多子 Agent（L3 Prompt Cache 在 gateway 内自动生效）
    result = main_agent.run(
        user_message=user_message,
        history=history,
        user_id=user_id,
        user_role=user_role,
        session_id=session_id,
    )

    # ── 输出 Guardrail
    _, result["answer"] = check_output(result["answer"])

    result["cache_level"] = "none"

    # ── 写回 L1 + L2（被拦截的不缓存）
    if result.get("intent") not in ("blocked",) and not result.get("compliance_blocked"):
        set_cache(user_message, result)

    return result
