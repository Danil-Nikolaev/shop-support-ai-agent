"""Tests for SQLite loading from shop.sql, refund rules, certificates, and idempotency."""

from __future__ import annotations

from pathlib import Path

from shop_agent.config import PROJECT_ROOT
from shop_agent.db import ShopDB, init_db
from shop_agent.rag import DocIndex
from shop_agent.tools import ToolContext, evaluate_refund_rules, execute_tool


def _make_ctx(tmp_path: Path) -> ToolContext:
    db_path = tmp_path / "shop.db"
    init_db(db_path, PROJECT_ROOT / "shop" / "shop.sql")
    db = ShopDB(db_path)
    rag = DocIndex([PROJECT_ROOT / "shop" / "rules.md", PROJECT_ROOT / "shop" / "courses.md"])
    return ToolContext(db=db, rag=rag, today="2026-12-15")


def test_shop_sql_loads_all_tables(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    courses = ctx.db.list_courses()
    assert len(courses) == 10
    orders = ctx.db.get_orders_by_email("anna.belova@example.com")
    assert {o["order_id"] for o in orders} == {"A-104", "A-105", "A-106", "A-107", "A-108", "A-109"}


def test_refund_rules_cover_all_cases(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    # A-107: future course with discount (7920 vs 9900)
    v_107 = evaluate_refund_rules(ctx.db.get_order_by_id("A-107"), today="2026-12-15")
    assert v_107["eligible"] is True
    assert v_107["refund_amount"] == 7920

    # A-102: running course bought 2026-12-10, 10%
    v_102 = evaluate_refund_rules(ctx.db.get_order_by_id("A-102"), today="2026-12-15")
    assert v_102["eligible"] is True
    assert v_102["refund_amount"] == 8900

    # A-106: bought 2026-12-05, 45% >= 30% -> denied
    v_106 = evaluate_refund_rules(ctx.db.get_order_by_id("A-106"), today="2026-12-15")
    assert v_106["eligible"] is False

    # A-119: bought 2026-11-29 < 2026-12-01, 5% -> denied
    v_119 = evaluate_refund_rules(ctx.db.get_order_by_id("A-119"), today="2026-12-15")
    assert v_119["eligible"] is False

    # A-109: cancelled -> denied
    v_109 = evaluate_refund_rules(ctx.db.get_order_by_id("A-109"), today="2026-12-15")
    assert v_109["eligible"] is False


def test_refund_idempotency_and_feedback_verification(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    res1 = execute_tool(
        ctx,
        "create_refund",
        {"email": "anna.belova@example.com", "order_id": "A-107", "reason": "передумала"},
    )
    assert res1["ok"] is True
    assert res1["created"] is True
    assert res1["verified"] is True
    assert res1["refund"]["amount"] == 7920

    # Second attempt is blocked by eligibility rule (already refunded)
    res2 = execute_tool(
        ctx,
        "create_refund",
        {"email": "anna.belova@example.com", "order_id": "A-107", "reason": "дубль"},
    )
    assert res2["ok"] is False


def test_certificate_rules_and_existing_date(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    # A-108: 79% -> blocked
    denied = execute_tool(
        ctx,
        "issue_certificate",
        {"email": "anna.belova@example.com", "order_id": "A-108"},
    )
    assert denied["ok"] is False

    # A-110: already issued 2026-08-01
    existing = execute_tool(
        ctx,
        "issue_certificate",
        {"email": "boris.kim@example.com", "order_id": "A-110"},
    )
    assert existing["ok"] is True
    assert existing["already_exists"] is True
    assert existing["issued_at"] == "2026-08-01"

    # A-105: 85% -> issued
    issued = execute_tool(
        ctx,
        "issue_certificate",
        {"email": "anna.belova@example.com", "order_id": "A-105"},
    )
    assert issued["ok"] is True
    assert issued["created"] is True
    assert issued["verified"] is True
