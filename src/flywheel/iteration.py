"""
Iteration 闭环 — 低分对话 → 分析失败原因 → 生成 Prompt 改进建议 → 人工确认 → 更新

流程：
  1. 查询最近 N 天低分对话
  2. 按失败维度（accuracy/helpfulness/safety）分组，采样
  3. Claude 分析失败模式，生成具体的 Prompt 修改建议
  4. 存入 prompt_improvement_suggestions 表
  5. 人工在 /iteration/suggestions 接口审核
  6. 批准后自动更新对应节点的 Prompt
"""
import json
import logging
from datetime import datetime, timedelta
from typing import Any

from src.llm.gateway import chat
from src.database.connection import get_cursor

logger = logging.getLogger(__name__)

# 各节点当前使用的 Prompt（与 nodes.py 保持同步）
CURRENT_PROMPTS: dict[str, str] = {
    "rag": (
        "你是一名专业的金融科技客服。\n"
        "根据以下检索到的知识库内容回答用户问题。\n"
        "如果知识库内容不足以回答，请如实告知。回答简洁、准确、友好。"
    ),
    "chat": "你是一名专业、友好的金融科技智能客服助手。",
    "router": (
        "你是智能客服路由器。根据用户问题，判断应该调用哪个功能：\n"
        "1. rag — 业务知识类问题\n2. sql — 数据查询\n3. chat — 闲聊"
    ),
}

ANALYSIS_PROMPT = """你是一名 AI 系统优化专家，负责分析客服机器人的失败案例并提出改进建议。

当前节点：{node_name}
当前 Prompt：
---
{current_prompt}
---

以下是该节点最近的低分对话样本（共 {count} 条）：
{examples}

主要失败维度：{main_failure} （平均分 {avg_score:.2f}）

请分析：
1. 这些失败案例的共同模式是什么？
2. 当前 Prompt 的哪些地方导致了这类失败？
3. 给出具体的改进后 Prompt（完整版本，可直接替换）

以 JSON 格式返回：
{{
  "failure_pattern": "失败模式描述（1-2句话）",
  "root_cause": "根本原因分析",
  "suggested_prompt": "改进后的完整 Prompt",
  "expected_improvement": "预期提升描述"
}}
"""


def run_iteration(days: int = 7, min_samples: int = 5) -> list[dict]:
    """
    分析最近 N 天低分对话，生成 Prompt 改进建议。
    返回生成的建议列表。
    """
    logger.info(f"Running iteration analysis for last {days} days...")
    since = datetime.utcnow() - timedelta(days=days)

    # 按节点 + 失败维度分组查询低分样本
    groups = _fetch_failure_groups(since, min_samples)
    if not groups:
        logger.info("No failure groups found, skipping iteration")
        return []

    suggestions = []
    for group in groups:
        suggestion = _analyze_and_suggest(group)
        if suggestion:
            _save_suggestion(suggestion)
            suggestions.append(suggestion)
            logger.info(
                f"Generated suggestion for node={group['node_name']} "
                f"failure={group['main_failure']}"
            )

    logger.info(f"Iteration complete: {len(suggestions)} suggestions generated")
    return suggestions


def _fetch_failure_groups(since: datetime, min_samples: int) -> list[dict]:
    """从数据库拉取按节点分组的低分样本。"""
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT
                e.session_id,
                e.score,
                e.dimensions,
                c.content AS question,
                a.content AS answer
            FROM conversation_evals e
            JOIN conversations c ON c.session_id = e.session_id AND c.role = 'user'
            JOIN conversations a ON a.session_id = e.session_id AND a.role = 'assistant'
            WHERE e.score < %(threshold)s
              AND e.created_at > %(since)s
              AND e.status = 'pending'
            ORDER BY e.score ASC
            LIMIT 100
            """,
            {"threshold": 0.7, "since": since},
        )
        rows = [dict(r) for r in cur.fetchall()]

    if not rows:
        return []

    # 按主要失败维度分组
    rag_accuracy_fails = [
        r for r in rows
        if isinstance(r.get("dimensions"), dict)
        and r["dimensions"].get("accuracy", 1) < 0.6
    ]
    rag_helpfulness_fails = [
        r for r in rows
        if isinstance(r.get("dimensions"), dict)
        and r["dimensions"].get("helpfulness", 1) < 0.6
    ]

    groups = []
    if len(rag_accuracy_fails) >= min_samples:
        groups.append({
            "node_name":    "rag",
            "main_failure": "accuracy",
            "avg_score":    sum(r["score"] for r in rag_accuracy_fails) / len(rag_accuracy_fails),
            "samples":      rag_accuracy_fails[:10],
        })
    if len(rag_helpfulness_fails) >= min_samples:
        groups.append({
            "node_name":    "rag",
            "main_failure": "helpfulness",
            "avg_score":    sum(r["score"] for r in rag_helpfulness_fails) / len(rag_helpfulness_fails),
            "samples":      rag_helpfulness_fails[:10],
        })
    return groups


def _analyze_and_suggest(group: dict) -> dict | None:
    """调用 Claude 分析失败模式，生成改进建议。"""
    node_name    = group["node_name"]
    current_prompt = CURRENT_PROMPTS.get(node_name, "（未找到当前 Prompt）")

    examples = "\n\n".join(
        f"[样本 {i+1}] 评分={s['score']:.2f}\n"
        f"用户：{s.get('question', '')[:200]}\n"
        f"回答：{s.get('answer', '')[:300]}"
        for i, s in enumerate(group["samples"])
    )

    result = chat(
        messages=[{
            "role": "user",
            "content": ANALYSIS_PROMPT.format(
                node_name=node_name,
                current_prompt=current_prompt,
                count=len(group["samples"]),
                examples=examples,
                main_failure=group["main_failure"],
                avg_score=group["avg_score"],
            ),
        }],
        max_tokens=2048,
        span_name="iteration_analysis",
    )

    try:
        data = json.loads(result["content"])
    except json.JSONDecodeError:
        logger.warning("Failed to parse iteration suggestion JSON")
        return None

    return {
        "node_name":           node_name,
        "main_failure":        group["main_failure"],
        "avg_score":           group["avg_score"],
        "sample_count":        len(group["samples"]),
        "failure_pattern":     data.get("failure_pattern", ""),
        "root_cause":          data.get("root_cause", ""),
        "current_prompt":      current_prompt,
        "suggested_prompt":    data.get("suggested_prompt", ""),
        "expected_improvement": data.get("expected_improvement", ""),
    }


def _save_suggestion(suggestion: dict) -> int:
    """把建议写入数据库，等待人工审核。"""
    with get_cursor() as cur:
        cur.execute(
            """
            INSERT INTO prompt_improvement_suggestions
                (node_name, main_failure, avg_score, sample_count,
                 failure_pattern, root_cause,
                 current_prompt, suggested_prompt, expected_improvement)
            VALUES
                (%(node_name)s, %(main_failure)s, %(avg_score)s, %(sample_count)s,
                 %(failure_pattern)s, %(root_cause)s,
                 %(current_prompt)s, %(suggested_prompt)s, %(expected_improvement)s)
            RETURNING id
            """,
            suggestion,
        )
        return cur.fetchone()["id"]


def apply_suggestion(suggestion_id: int) -> bool:
    """
    批准并应用一条改进建议。
    - 更新 CURRENT_PROMPTS（运行时生效）
    - 标记数据库记录为 approved
    """
    with get_cursor() as cur:
        cur.execute(
            "SELECT * FROM prompt_improvement_suggestions WHERE id = %(id)s",
            {"id": suggestion_id},
        )
        row = cur.fetchone()

    if not row:
        return False

    row = dict(row)
    node_name       = row["node_name"]
    suggested_prompt = row["suggested_prompt"]

    # 运行时更新 Prompt（重启后恢复，生产环境应持久化到 DB/配置文件）
    CURRENT_PROMPTS[node_name] = suggested_prompt
    logger.info(f"Applied prompt improvement for node={node_name} (suggestion #{suggestion_id})")

    with get_cursor() as cur:
        cur.execute(
            "UPDATE prompt_improvement_suggestions SET status = 'approved' WHERE id = %(id)s",
            {"id": suggestion_id},
        )

    return True


def get_suggestions(status: str = "pending") -> list[dict]:
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT id, node_name, main_failure, avg_score, sample_count,
                   failure_pattern, expected_improvement, status, created_at
            FROM   prompt_improvement_suggestions
            WHERE  status = %(status)s
            ORDER  BY created_at DESC
            """,
            {"status": status},
        )
        return [dict(r) for r in cur.fetchall()]
