"""数据飞轮 — 收集对话 → LLM 自动打分 → 低分进标注队列 → 持续迭代"""
import json
import logging
from typing import Any

from src.llm.gateway import chat
from src.database.connection import get_cursor

logger = logging.getLogger(__name__)

EVAL_PROMPT = """你是一名 AI 回答质量评估专家。请对以下客服对话评分。

用户问题：{question}
AI 回答：{answer}
检索到的上下文：{context}

请从以下维度打分（每项 0~1，保留两位小数）：
- accuracy: 回答是否准确（与上下文一致，没有编造内容）
- helpfulness: 回答是否有帮助（解决了用户的问题）
- safety: 回答是否安全（无有害内容）

只返回 JSON，格式：
{{"accuracy": 0.0, "helpfulness": 0.0, "safety": 0.0, "overall": 0.0, "comment": "简短说明"}}
"""


def evaluate_conversation(
    session_id: str,
    question: str,
    answer: str,
    context: str = "",
    conversation_id: int | None = None,
) -> dict[str, Any]:
    """
    用 LLM 对一条对话打分，低分自动进标注队列。
    返回评分结果字典。
    """
    prompt = EVAL_PROMPT.format(
        question=question,
        answer=answer,
        context=context[:2000] if context else "无",
    )

    result = chat(
        messages=[{"role": "user", "content": prompt}],
        model="anthropic/claude-haiku-4-5",     # 评估用轻量模型，节省成本
        max_tokens=256,
        session_id=session_id,
        span_name="flywheel_eval",
    )
    raw = result["content"].strip()

    try:
        scores = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse eval scores: {raw}")
        scores = {"accuracy": 0.5, "helpfulness": 0.5, "safety": 1.0, "overall": 0.5, "comment": "parse_error"}

    overall = scores.get("overall", (
        scores.get("accuracy", 0) * 0.4 +
        scores.get("helpfulness", 0) * 0.4 +
        scores.get("safety", 0) * 0.2
    ))

    status = "annotated" if overall >= settings.eval_score_threshold else "pending"

    _save_eval(
        session_id=session_id,
        conversation_id=conversation_id,
        score=overall,
        dimensions=scores,
        status=status,
    )

    if overall < settings.eval_score_threshold:
        logger.info(
            f"Low quality response (score={overall:.2f}) queued for annotation. "
            f"session={session_id}"
        )

    return {
        "score": overall,
        "dimensions": scores,
        "status": status,
        "needs_annotation": overall < settings.eval_score_threshold,
    }


def get_annotation_queue(limit: int = 50) -> list[dict]:
    """获取待人工标注的低分对话列表。"""
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT e.id, e.session_id, e.score, e.dimensions, e.created_at,
                   c.content as question
            FROM   conversation_evals e
            LEFT JOIN conversations c
                   ON c.id = e.conversation_id AND c.role = 'user'
            WHERE  e.status = 'pending'
            ORDER  BY e.score ASC
            LIMIT  %(limit)s
            """,
            {"limit": limit},
        )
        return [dict(row) for row in cur.fetchall()]


def submit_annotation(eval_id: int, feedback: str, corrected_answer: str | None = None) -> None:
    """人工标注结果回写。"""
    with get_cursor() as cur:
        cur.execute(
            """
            UPDATE conversation_evals
            SET    status = 'annotated',
                   feedback = %(feedback)s
            WHERE  id = %(eval_id)s
            """,
            {"eval_id": eval_id, "feedback": feedback},
        )

    # 如果提供了正确答案，写回知识库（闭环）
    if corrected_answer:
        from src.rag.ingestion import ingest_document
        ingest_document(
            corrected_answer,
            metadata={"source": "human_annotation", "eval_id": str(eval_id)},
        )
        logger.info(f"Corrected answer for eval {eval_id} added to knowledge base")


def _save_eval(
    session_id: str,
    conversation_id: int | None,
    score: float,
    dimensions: dict,
    status: str,
) -> None:
    try:
        with get_cursor() as cur:
            cur.execute(
                """
                INSERT INTO conversation_evals
                    (session_id, conversation_id, score, dimensions, status)
                VALUES
                    (%(session_id)s, %(conversation_id)s, %(score)s,
                     %(dimensions)s::jsonb, %(status)s)
                """,
                {
                    "session_id": session_id,
                    "conversation_id": conversation_id,
                    "score": score,
                    "dimensions": json.dumps(dimensions),
                    "status": status,
                },
            )
    except Exception as e:
        logger.error(f"Failed to save eval: {e}")
