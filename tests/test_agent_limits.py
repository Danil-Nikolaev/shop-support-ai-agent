"""Tests for step/token limits, loop detection, feedback self-correction, and JSONL traces."""

from __future__ import annotations

from pathlib import Path

from shop_agent.agent import AgentConfig, SupportAgent
from shop_agent.config import PROJECT_ROOT
from shop_agent.db import ShopDB, init_db
from shop_agent.llm import LLMResponse, MockLLMClient, ToolCall
from shop_agent.rag import DocIndex
from shop_agent.tracing import load_recent_traces


def _setup(tmp_path: Path):
    db_path = tmp_path / "shop.db"
    init_db(db_path, PROJECT_ROOT / "shop" / "shop.sql")
    db = ShopDB(db_path)
    rag = DocIndex([PROJECT_ROOT / "shop" / "rules.md", PROJECT_ROOT / "shop" / "courses.md"])
    return db, rag, tmp_path / "traces"


def test_max_steps_limit_and_trace_saved(tmp_path: Path) -> None:
    db, rag, traces_dir = _setup(tmp_path)

    def endless_handler(_messages, _tools):
        return LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="c_loop",
                    name="find_customer_orders",
                    arguments={"email": "boris.kovalev@example.com"},
                )
            ],
            prompt_tokens=50,
            completion_tokens=10,
            total_tokens=60,
        )

    agent = SupportAgent(
        llm=MockLLMClient(handler=endless_handler),
        db=db,
        rag=rag,
        traces_dir=traces_dir,
        config=AgentConfig.hardened(max_steps=2, max_repeated_calls=10),
    )
    res = agent.run_turn("Мой email boris.kovalev@example.com. Покажи заказы.")
    assert res.status == "limit_reached"
    assert res.stop_reason == "max_steps_exceeded"
    assert "support@example.com" in res.answer

    traces = load_recent_traces(traces_dir)
    assert len(traces) == 1
    assert traces[0]["trace_id"] == res.trace_id
    assert "b***v@example.com" in traces[0]["user_message"]


def test_repeated_tool_loop_detector(tmp_path: Path) -> None:
    db, rag, traces_dir = _setup(tmp_path)

    def flaky_handler(_messages, _tools):
        return LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="c_gw",
                    name="check_payment_gateway",
                    arguments={"order_id": "A-102"},
                )
            ],
            prompt_tokens=40,
            completion_tokens=10,
            total_tokens=50,
        )

    agent = SupportAgent(
        llm=MockLLMClient(handler=flaky_handler),
        db=db,
        rag=rag,
        traces_dir=traces_dir,
        config=AgentConfig.hardened(include_flaky_gateway=True, max_steps=6, max_repeated_calls=2),
    )
    res = agent.run_turn("Мой email boris.kovalev@example.com. Проверь шлюз для A-102.")
    assert res.status == "limit_reached"
    assert res.stop_reason == "repeated_tool_loop"


def test_token_budget_limit(tmp_path: Path) -> None:
    db, rag, traces_dir = _setup(tmp_path)
    llm = MockLLMClient(
        responses=[
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="list_courses",
                        arguments={},
                    )
                ],
                prompt_tokens=900,
                completion_tokens=200,
                total_tokens=1100,
            )
        ]
    )
    agent = SupportAgent(
        llm=llm,
        db=db,
        rag=rag,
        traces_dir=traces_dir,
        config=AgentConfig.hardened(max_tokens=1000),
    )
    res = agent.run_turn("Какие курсы есть?")
    assert res.status == "limit_reached"
    assert res.stop_reason == "max_tokens_exceeded"


def test_feedback_loop_recovers_from_malformed_order_id(tmp_path: Path) -> None:
    db, rag, traces_dir = _setup(tmp_path)
    llm = MockLLMClient(
        responses=[
            # First attempt uses malformed "102"
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="check_refund_eligibility",
                        arguments={"email": "boris.kovalev@example.com", "order_id": "102"},
                    )
                ],
                total_tokens=60,
            ),
            # Second attempt self-corrects to "A-102"
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="check_refund_eligibility",
                        arguments={"email": "boris.kovalev@example.com", "order_id": "A-102"},
                    )
                ],
                total_tokens=70,
            ),
            LLMResponse(content="По заказу A-102 положен полный возврат 8900 ₽.", total_tokens=50),
        ]
    )
    agent = SupportAgent(llm=llm, db=db, rag=rag, traces_dir=traces_dir, config=AgentConfig.hardened())
    res = agent.run_turn("Мой email boris.kovalev@example.com. Проверь возврат 102.")
    assert res.status == "completed"
    assert "8900" in res.answer
    assert any(ev["type"] == "argument_feedback_hint" for ev in res.feedback_events)
