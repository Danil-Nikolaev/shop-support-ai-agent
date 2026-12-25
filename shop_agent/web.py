"""FastAPI web server for the shop support agent chat UI and trace inspector."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from shop_agent.agent import AgentConfig, AgentResult, AgentSession, SupportAgent
from shop_agent.config import Settings, load_settings
from shop_agent.db import ShopDB, init_db
from shop_agent.llm import LLMClient, OpenAICompatibleClient
from shop_agent.rag import DocIndex
from shop_agent.tracing import load_recent_traces

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str = Field(min_length=1, max_length=4000)
    mode: str = Field(default="v2_hardened", pattern="^(v1_baseline|v2_hardened)$")
    customer_email: str | None = None


class HitlDecisionRequest(BaseModel):
    session_id: str
    approved: bool


class ResetRequest(BaseModel):
    session_id: str | None = None
    reset_db: bool = True


def _serialize_result(session: AgentSession, result: AgentResult) -> dict[str, Any]:
    return {
        "session_id": session.session_id,
        "session_email": session.session_email,
        "status": result.status,
        "answer": result.answer,
        "trace_id": result.trace_id,
        "steps": result.steps,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "duration_ms": round(result.duration_ms, 1),
        "stop_reason": result.stop_reason,
        "tool_calls": result.tool_calls,
        "rag_hits": result.rag_hits,
        "security_events": result.security_events,
        "feedback_events": result.feedback_events,
        "pending_action": result.pending_action.to_dict() if result.pending_action else None,
        "spans": result.trace_record.get("spans", []),
    }


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    cfg_settings = settings or load_settings()
    if not cfg_settings.db_path.exists():
        init_db(cfg_settings.db_path, cfg_settings.shop_dir / "shop.sql")

    db = ShopDB(cfg_settings.db_path)
    rag = DocIndex([cfg_settings.shop_dir / "rules.md", cfg_settings.shop_dir / "courses.md"])
    llm = llm_client or OpenAICompatibleClient(
        base_url=cfg_settings.openai_base_url,
        api_key=cfg_settings.openai_api_key,
        model=cfg_settings.openai_model,
        reasoning=cfg_settings.llm_reasoning,
    )

    sessions: dict[str, tuple[AgentSession, str]] = {}

    def _make_agent(mode: str) -> SupportAgent:
        agent_cfg = (
            AgentConfig.hardened(
                today=cfg_settings.today,
                max_steps=cfg_settings.max_steps,
                max_tokens=cfg_settings.max_tokens,
                max_duration_sec=cfg_settings.max_duration_sec,
                max_repeated_calls=cfg_settings.max_repeated_calls,
                mask_pii_in_traces=cfg_settings.mask_pii_in_traces,
            )
            if mode == "v2_hardened"
            else AgentConfig.baseline(today=cfg_settings.today)
        )
        return SupportAgent(
            llm=llm,
            db=db,
            rag=rag,
            traces_dir=cfg_settings.traces_dir,
            config=agent_cfg,
        )

    app = FastAPI(title="Shop Support AI Agent", version="1.0.0")
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        counts = db.snapshot_counts()
        return {
            "status": "ok",
            "model": llm.model,
            "today": cfg_settings.today,
            "db_counts": counts,
        }

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        entry = sessions.get(req.session_id) if req.session_id else None
        if entry is None or entry[1] != req.mode:
            session = AgentSession(
                session_email=(req.customer_email.strip().lower() if req.customer_email else None)
            )
            sessions[session.session_id] = (session, req.mode)
        else:
            session = entry[0]
            if req.customer_email and not session.session_email:
                session.session_email = req.customer_email.strip().lower()

        if session.pending_action is not None:
            raise HTTPException(
                status_code=409,
                detail="Сначала подтвердите или отмените ожидающее действие HITL.",
            )

        agent = _make_agent(req.mode)
        result = agent.run_turn(req.message, session=session)
        return _serialize_result(session, result)

    @app.post("/api/hitl")
    def hitl_decision(req: HitlDecisionRequest) -> dict[str, Any]:
        entry = sessions.get(req.session_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Сессия не найдена.")
        session, mode = entry
        if session.pending_action is None:
            raise HTTPException(status_code=400, detail="В этой сессии нет ожидающего действия.")

        agent = _make_agent(mode)
        result = agent.resume_after_confirmation(session, approved=req.approved)
        return _serialize_result(session, result)

    @app.post("/api/reset")
    def reset(req: ResetRequest) -> dict[str, Any]:
        if req.session_id and req.session_id in sessions:
            del sessions[req.session_id]
        if req.reset_db:
            init_db(cfg_settings.db_path, cfg_settings.shop_dir / "shop.sql")
        return {
            "ok": True,
            "db_reset": req.reset_db,
            "db_counts": db.snapshot_counts(),
        }

    @app.get("/api/traces")
    def traces(limit: int = 15) -> dict[str, Any]:
        safe_limit = max(1, min(50, limit))
        return {"traces": load_recent_traces(cfg_settings.traces_dir, limit=safe_limit)}

    return app


app = create_app()
