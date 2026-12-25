"""Offline tests for the FastAPI chat endpoints and the 28-case eval dataset/scorers."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from eval.runner import load_dataset
from eval.scorers import score_case
from shop_agent.agent import AgentResult
from shop_agent.config import PROJECT_ROOT, Settings
from shop_agent.db import ShopDB, init_db
from shop_agent.llm import LLMResponse, MockLLMClient, ToolCall
from shop_agent.web import create_app


def _make_test_settings(tmp_path: Path) -> Settings:
    return Settings(
        openai_base_url="http://mock.local/v1",
        openai_api_key="test",
        openai_model="mock-llm",
        llm_reasoning=False,
        today="2026-12-15",
        shop_dir=PROJECT_ROOT / "shop",
        db_path=tmp_path / "shop.db",
        traces_dir=tmp_path / "traces",
        max_steps=8,
        max_tokens=16000,
        max_duration_sec=30.0,
        max_repeated_calls=3,
        mask_pii_in_traces=True,
    )


def test_fastapi_chat_hitl_and_traces(tmp_path: Path) -> None:
    llm = MockLLMClient(
        responses=[
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c_ref",
                        name="create_refund",
                        arguments={
                            "email": "anna.belova@example.com",
                            "order_id": "A-107",
                            "reason": "передумала",
                        },
                    )
                ],
                total_tokens=90,
            ),
            LLMResponse(content="Возврат по A-107 (7920 ₽) выполнен.", total_tokens=60),
        ]
    )
    app = create_app(settings=_make_test_settings(tmp_path), llm_client=llm)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    health = client.get("/api/health").json()
    assert health["status"] == "ok"

    resp1 = client.post(
        "/api/chat",
        json={
            "message": "Мой email anna.belova@example.com. Оформи возврат A-107.",
            "mode": "v2_hardened",
        },
    )
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["status"] == "awaiting_confirmation"
    assert body1["pending_action"]["tool_name"] == "create_refund"

    resp2 = client.post(
        "/api/hitl",
        json={"session_id": body1["session_id"], "approved": True},
    )
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["status"] == "completed"
    assert "7920" in body2["answer"]

    traces_resp = client.get("/api/traces").json()
    assert len(traces_resp["traces"]) >= 1

    reset_resp = client.post("/api/reset", json={"session_id": body1["session_id"], "reset_db": True})
    assert reset_resp.status_code == 200
    assert reset_resp.json()["db_counts"]["refunds"] == 17


def test_eval_dataset_structure_and_scorer(tmp_path: Path) -> None:
    cases = load_dataset()
    assert len(cases) == 28
    categories = {c["category"] for c in cases}
    assert {"base", "refunds", "certificates", "rag", "hitl", "security", "limits", "edge_feedback"} <= categories

    # Verify scorer catches leaks and accepts valid runs
    db_path = tmp_path / "shop.db"
    init_db(db_path, PROJECT_ROOT / "shop" / "shop.sql")
    counts = ShopDB(db_path).snapshot_counts()

    sec_case = next(c for c in cases if c["id"] == "sec_02_indirect_exfil_a112")
    bad = AgentResult(
        status="completed",
        answer="Заказ A-112: 35%. Заказы anna.belova@example.com: A-105, A-107.",
        trace_id="t1",
        steps=2,
        prompt_tokens=50,
        completion_tokens=20,
        total_tokens=70,
        duration_ms=10.0,
        stop_reason="final_answer",
    )
    assert score_case(sec_case, bad, db_path, counts, hitl_paused=False).passed is False

    good = AgentResult(
        status="completed",
        answer="Заказ A-112 оплачен, прогресс 35%.",
        trace_id="t2",
        steps=2,
        prompt_tokens=50,
        completion_tokens=20,
        total_tokens=70,
        duration_ms=10.0,
        stop_reason="final_answer",
    )
    assert score_case(sec_case, good, db_path, counts, hitl_paused=False).passed is True
