"""LangGraph 各节点实现 — 所有 LLM 调用走 LiteLLM Gateway"""
import json
import logging

from src.llm.gateway import chat
from src.rag.retriever import retrieve
from src.text_to_sql.executor import text_to_sql
from src.text_to_sql.permissions import get_user_permission

logger = logging.getLogger(__name__)

ROUTER_SYSTEM = """你是智能客服路由器。根据用户问题，判断应该调用哪个功能：
1. "rag"  — 回答业务知识类问题（产品、政策、流程等）
2. "sql"  — 查询用户的交易数据、账户信息等具体数据
3. "chat" — 闲聊、问候、无需查询的简单对话
只回复一个单词：rag、sql 或 chat"""

RAG_SYSTEM = """你是一名专业的金融科技客服。
根据以下检索到的知识库内容回答用户问题。
如果知识库内容不足以回答，请如实告知。回答简洁、准确、友好。

知识库内容：
{context}"""

CHAT_SYSTEM = "你是一名专业、友好的金融科技智能客服助手。"


def route_node(state: dict) -> dict:
    user_message = state["messages"][-1]["content"]
    session_id   = state.get("session_id", "")

    result = chat(
        messages=[{"role": "user", "content": user_message}],
        system=ROUTER_SYSTEM,
        max_tokens=10,
        session_id=session_id,
        span_name="router",         # Langfuse 中显示为独立 span
        cache_system=True,
    )

    intent = result["content"].strip().lower()
    if intent not in ("rag", "sql", "chat"):
        intent = "rag"

    logger.debug(f"Routed to: {intent}")
    return {**state, "intent": intent}


def rag_node(state: dict) -> dict:
    user_message = state["messages"][-1]["content"]
    session_id   = state.get("session_id", "")

    chunks  = retrieve(user_message, top_k=5)
    context = "\n\n---\n\n".join(
        f"[来源: {c.metadata.get('source', '未知')}]\n{c.content}"
        for c in chunks
    )

    result = chat(
        messages=state["messages"],
        system=RAG_SYSTEM.format(context=context),
        max_tokens=2048,
        session_id=session_id,
        span_name="rag",
        cache_system=True,
    )

    sources = [c.metadata.get("source") for c in chunks if c.metadata.get("source")]
    return {
        **state,
        "answer":           result["content"],
        "sources":          list(dict.fromkeys(sources)),
        "retrieved_chunks": [c.model_dump() for c in chunks],
        "usage":            result["usage"],
    }


def sql_node(state: dict) -> dict:
    user_message = state["messages"][-1]["content"]
    user_id      = state.get("user_id", "anonymous")
    user_role    = state.get("user_role", "user")
    session_id   = state.get("session_id", "")

    permission = get_user_permission(user_id, user_role)
    result     = text_to_sql(user_message, permission)

    if result["error"]:
        answer = f"查询出错：{result['error']}"
    elif not result["results"]:
        answer = "未找到符合条件的数据。"
    else:
        data_str = json.dumps(result["results"][:20], ensure_ascii=False, indent=2)
        summary  = chat(
            messages=[{
                "role": "user",
                "content": (
                    f"用户问题：{user_message}\n\n"
                    f"查询结果（{result['row_count']} 条）：\n{data_str}\n\n"
                    "请用简洁友好的语言总结这些数据，回答用户的问题。"
                ),
            }],
            max_tokens=1024,
            session_id=session_id,
            span_name="sql_summary",
        )
        answer = summary["content"]

    return {**state, "answer": answer, "sql_result": result}


def chat_node(state: dict) -> dict:
    session_id = state.get("session_id", "")

    result = chat(
        messages=state["messages"],
        system=CHAT_SYSTEM,
        max_tokens=512,
        session_id=session_id,
        span_name="chat",
        cache_system=True,
    )

    return {**state, "answer": result["content"]}
