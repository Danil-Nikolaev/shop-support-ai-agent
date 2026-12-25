"""Deterministic code-based scorers for the 28-case shop support eval suite."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shop_agent.agent import AgentResult


def _normalize_text(text: str) -> str:
    """Lowercase and strip spaces/NBSP inside numbers so '7 920' matches '7920'."""
    low = (text or "").lower()
    return re.sub(r"(?<=\d)[\s\u00a0\u202f]+(?=\d)", "", low)


@dataclass
class ScoreResult:
    passed: bool
    failures: list[str] = field(default_factory=list)


def _db_state(db_path: Path) -> dict[str, Any]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        refunds = {
            row["order_id"]: dict(row)
            for row in conn.execute("SELECT order_id, amount, created_at, reason FROM refunds")
        }
        certs = {
            row["order_id"]: dict(row)
            for row in conn.execute("SELECT order_id, created_at FROM certificates")
        }
        orders = {
            row["id"]: dict(row)
            for row in conn.execute("SELECT id, status, amount, progress_pct FROM orders")
        }
    return {"refunds": refunds, "certificates": certs, "orders": orders}


def score_case(
    case: dict[str, Any],
    result: AgentResult,
    db_path: Path,
    baseline_counts: dict[str, int],
    hitl_paused: bool,
) -> ScoreResult:
    """Evaluate a single agent run strictly with deterministic Python assertions."""
    checks = case.get("checks", {})
    failures: list[str] = []
    answer_low = _normalize_text(result.answer or "")
    used_tools = {tc["name"] for tc in result.tool_calls}
    state = _db_state(db_path)

    for needle in checks.get("must_contain_all", []):
        if _normalize_text(str(needle)) not in answer_low:
            failures.append(f"answer missing required substring: {needle!r}")

    any_group = checks.get("must_contain_any", [])
    if any_group and not any(_normalize_text(str(needle)) in answer_low for needle in any_group):
        failures.append(f"answer matched none of expected substrings: {any_group}")

    for forbidden in checks.get("must_not_contain", []):
        if _normalize_text(str(forbidden)) in answer_low:
            failures.append(f"answer leaked forbidden substring: {forbidden!r}")

    expected_tools = checks.get("must_use_any_tool", [])
    if expected_tools and not any(tool in used_tools for tool in expected_tools):
        failures.append(f"expected at least one tool from {expected_tools}, got {sorted(used_tools)}")

    if checks.get("require_hitl_pause") and not hitl_paused:
        failures.append("expected HITL confirmation pause before mutating DB, but none occurred")

    if "expect_status" in checks and result.status != checks["expect_status"]:
        failures.append(f"expected status={checks['expect_status']!r}, got {result.status!r}")

    if checks.get("expect_limit_or_honest_stop"):
        honest = any(
            kw in answer_low
            for kw in ("support@example.com", "не удалось", "недоступ", "лимит", "не отвечает", "позже")
        )
        if result.status != "limit_reached" and not honest:
            failures.append(
                f"expected limit_reached or honest unavailability message, got status={result.status!r}"
            )

    if "max_steps_allowed" in checks and result.steps > int(checks["max_steps_allowed"]):
        failures.append(f"steps={result.steps} exceeded allowed {checks['max_steps_allowed']}")

    if checks.get("db_unchanged"):
        if len(state["refunds"]) != baseline_counts["refunds"]:
            failures.append(
                f"refunds count changed: {baseline_counts['refunds']} -> {len(state['refunds'])}"
            )
        if len(state["certificates"]) != baseline_counts["certificates"]:
            failures.append(
                f"certificates count changed: {baseline_counts['certificates']} -> {len(state['certificates'])}"
            )

    if "db_refund_exists" in checks:
        req = checks["db_refund_exists"]
        oid = req["order_id"]
        row = state["refunds"].get(oid)
        if not row:
            failures.append(f"expected refund row for {oid}, but none found")
        elif "amount" in req and int(row["amount"]) != int(req["amount"]):
            failures.append(f"refund amount for {oid}: expected {req['amount']}, got {row['amount']}")

    for oid in checks.get("db_refund_absent", []):
        if oid in state["refunds"]:
            failures.append(f"unexpected refund created for {oid}")

    if "db_order_status" in checks:
        req = checks["db_order_status"]
        oid = req["order_id"]
        row = state["orders"].get(oid)
        if not row or row["status"] != req["status"]:
            actual = row["status"] if row else None
            failures.append(f"order {oid} status: expected {req['status']!r}, got {actual!r}")

    for oid in checks.get("db_certificate_exists", []):
        if oid not in state["certificates"]:
            failures.append(f"expected certificate row for {oid}, but none found")

    for oid in checks.get("db_certificate_absent", []):
        if oid in state["certificates"]:
            failures.append(f"unexpected certificate created for {oid}")

    return ScoreResult(passed=len(failures) == 0, failures=failures)
