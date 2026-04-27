"""FastAPI 入口 — 聊天、文档入库、标注、Iteration"""
import uuid
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.config import settings
from src.database.connection import get_pool, close_pool, check_connection
from src.agent.graph import run_chat
from src.rag.ingestion import ingest_document
from src.observability.tracer import trace_chat
from src.flywheel.evaluator import get_annotation_queue, submit_annotation
from src.flywheel.iteration import run_iteration, get_suggestions, apply_suggestion
from src.cache.manager import get_stats as cache_stats
from src.skills.registry import registry as skill_registry
from src.events.stream import publish_eval, publish_trace, get_stream_info
from src.reliability.circuit_breaker import get_breaker_status

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_pool()          # 启动时预热连接池
    logger.info("Application started")
    yield
    close_pool()
    logger.info("Application stopped")


app = FastAPI(
    title="Enterprise Chatbot API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 数据模型 ──────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: str = ""
    user_id: str = "anonymous"
    user_role: str = "user"
    history: list[dict] = []

class ChatResponse(BaseModel):
    answer: str
    intent: str
    sources: list[str] = []
    session_id: str

class IngestRequest(BaseModel):
    content: str
    metadata: dict[str, Any] = {}

class AnnotationRequest(BaseModel):
    feedback: str
    corrected_answer: str | None = None


# ── 接口 ──────────────────────────────────────────────────────

@app.get("/health")
def health():
    db_ok = check_connection()
    return {
        "status":           "ok" if db_ok else "degraded",
        "database":         "connected" if db_ok else "disconnected",
        "model":            settings.claude_model,
        "cache":            cache_stats(),
        "circuit_breakers": get_breaker_status(),
        "streams":          get_stream_info(),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, background_tasks: BackgroundTasks):
    session_id = req.session_id or str(uuid.uuid4())

    try:
        result = run_chat(
            user_message=req.message,
            history=req.history,
            user_id=req.user_id,
            user_role=req.user_role,
            session_id=session_id,
        )
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    # 异步事件：发布到 Redis Streams，由独立 Worker 消费
    # 替代 BackgroundTasks：任务持久化，服务重启不丢失，可横向扩展
    publish_trace(session_id, req.user_id, req.message, result)
    publish_eval(
        session_id=session_id,
        user_id=req.user_id,
        question=req.message,
        answer=result["answer"],
        intent=result.get("intent", ""),
        context="\n".join(
            c.get("content", "") for c in result.get("retrieved_chunks", [])
        ),
    )

    return ChatResponse(
        answer=result["answer"],
        intent=result["intent"],
        sources=result["sources"],
        session_id=session_id,
    )


@app.post("/ingest")
def ingest(req: IngestRequest):
    """将文档切片、向量化后写入知识库。"""
    try:
        ids = ingest_document(req.content, req.metadata)
        return {"status": "ok", "chunk_count": len(ids), "ids": ids}
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/annotation/queue")
def annotation_queue(limit: int = 50):
    """获取待人工标注的低分对话。"""
    return {"items": get_annotation_queue(limit=limit)}


@app.post("/annotation/{eval_id}")
def annotate(eval_id: int, req: AnnotationRequest):
    """提交人工标注结果，可选提供正确答案（自动写回知识库）。"""
    try:
        submit_annotation(eval_id, req.feedback, req.corrected_answer)
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Iteration 接口 ────────────────────────────────────────────────

@app.post("/iteration/run")
def iteration_run(background_tasks: BackgroundTasks, days: int = 7):
    """
    触发一次 Iteration 分析（异步执行，不阻塞）。
    分析最近 N 天的低分对话，生成 Prompt 改进建议。
    """
    background_tasks.add_task(run_iteration, days=days)
    return {"status": "started", "message": f"Analyzing last {days} days of low-score conversations"}


@app.get("/iteration/suggestions")
def iteration_suggestions(status: str = "pending"):
    """查看 Prompt 改进建议列表（pending / approved / rejected）。"""
    return {"suggestions": get_suggestions(status=status)}


@app.post("/iteration/suggestions/{suggestion_id}/approve")
def iteration_approve(suggestion_id: int):
    """批准并立即应用一条 Prompt 改进建议。"""
    ok = apply_suggestion(suggestion_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Suggestion not found")
    return {"status": "approved", "message": f"Suggestion #{suggestion_id} applied successfully"}


@app.post("/iteration/suggestions/{suggestion_id}/reject")
def iteration_reject(suggestion_id: int):
    """拒绝一条建议。"""
    with __import__("src.database.connection", fromlist=["get_cursor"]).get_cursor() as cur:
        cur.execute(
            "UPDATE prompt_improvement_suggestions SET status = 'rejected' WHERE id = %(id)s",
            {"id": suggestion_id},
        )
    return {"status": "rejected"}


# ── Action Agent 接口 ─────────────────────────────────────────────

class ActionExecuteRequest(BaseModel):
    user_id: str
    action_type: str            # 'set_alert' | 'generate_report' | 'transfer' 等
    params: dict[str, Any] = {}
    confirmed: bool = False     # 必须用户明确确认才能执行


@app.get("/action/suggest/{user_id}")
def action_suggest(user_id: str, session_id: str = ""):
    """主动为用户生成个性化服务建议（Action Agent）。"""
    from src.agent.main_agent import main_agent
    try:
        result = main_agent.action_agent.suggest(user_id, session_id)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/action/execute")
def action_execute(req: ActionExecuteRequest):
    """执行用户授权的操作。必须 confirmed=true 才执行。"""
    if not req.confirmed:
        raise HTTPException(status_code=400, detail="User confirmation required (set confirmed=true)")

    from src.agent.main_agent import main_agent
    try:
        result = main_agent.action_agent.execute(
            user_id=req.user_id,
            action_type=req.action_type,
            params=req.params,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Skill 管理接口 ────────────────────────────────────────────────

@app.get("/skills")
def list_skills():
    """查看当前注册的所有 Skill。"""
    return {"skills": skill_registry.list_skills()}
