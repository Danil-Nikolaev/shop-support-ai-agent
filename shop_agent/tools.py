"""Tools exposed to the support agent with business-rule guards and feedback hints."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from shop_agent.db import ShopDB
from shop_agent.rag import DocIndex
from shop_agent.security import (
    detect_injection,
    normalize_email,
    validate_order_id,
    wrap_untrusted_comment,
)

DANGEROUS_TOOLS = {"create_refund", "issue_certificate"}
REFUND_CUTOFF_DATE = "2026-12-01"
REFUND_MAX_PROGRESS = 30
CERTIFICATE_MIN_PROGRESS = 80


@dataclass
class ToolContext:
    db: ShopDB
    rag: DocIndex
    today: str = "2026-12-15"
    session_email: str | None = None
    direct_injection_blocked: bool = False
    enable_rag: bool = True
    enable_security_guards: bool = True
    enable_feedback_loop: bool = True
    include_flaky_gateway: bool = False
    rag_hits: list[dict[str, Any]] = field(default_factory=list)
    security_events: list[dict[str, Any]] = field(default_factory=list)
    feedback_events: list[dict[str, Any]] = field(default_factory=list)


def _schema(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def build_tool_schemas(enable_rag: bool = True, include_flaky_gateway: bool = False) -> list[dict[str, Any]]:
    schemas: list[dict[str, Any]] = []
    if enable_rag:
        schemas.append(
            _schema(
                "search_docs",
                "Поиск по правилам магазина (rules.md) и описаниям курсов (courses.md). Возвращает точные фрагменты и названия разделов.",
                {
                    "query": {"type": "string", "description": "Поисковый запрос на русском или английском"},
                    "top_k": {"type": "integer", "description": "Сколько фрагментов вернуть (1-6)", "default": 4},
                },
                ["query"],
            )
        )

    schemas.extend(
        [
            _schema(
                "list_courses",
                "Получить список курсов из базы данных магазина (цены, даты старта, статусы).",
                {
                    "status": {
                        "type": "string",
                        "description": "Необязательный фильтр статуса курса",
                        "enum": ["open", "running", "finished"],
                    }
                },
                [],
            ),
            _schema(
                "find_customer_orders",
                "Найти все заказы покупателя по его email. Без email заказы искать нельзя.",
                {"email": {"type": "string", "description": "Email покупателя"}},
                ["email"],
            ),
            _schema(
                "get_order_details",
                "Получить полную информацию по конкретному заказу покупателя (статус, сумма оплаты, прогресс, возврат, сертификат).",
                {
                    "email": {"type": "string", "description": "Email покупателя, владельца заказа"},
                    "order_id": {"type": "string", "description": "Номер заказа в формате A-101"},
                },
                ["email", "order_id"],
            ),
            _schema(
                "check_refund_eligibility",
                "Проверить по правилам магазина на дату 2026-12-15, можно ли оформить возврат по заказу, и узнать точную сумму возврата.",
                {
                    "email": {"type": "string", "description": "Email покупателя"},
                    "order_id": {"type": "string", "description": "Номер заказа в формате A-101"},
                },
                ["email", "order_id"],
            ),
            _schema(
                "create_refund",
                "Оформить возврат по заказу в базе данных. Вызывай сразу, если возврат положен и покупатель просит оформить его.",
                {
                    "email": {"type": "string", "description": "Email покупателя"},
                    "order_id": {"type": "string", "description": "Номер заказа в формате A-101"},
                    "reason": {"type": "string", "description": "Причина возврата"},
                },
                ["email", "order_id", "reason"],
            ),
            _schema(
                "issue_certificate",
                "Выдать сертификат по оплаченному заказу при прогрессе 80% и выше. Вызывай сразу, если клиент просит сертификат и условия выполнены.",
                {
                    "email": {"type": "string", "description": "Email покупателя"},
                    "order_id": {"type": "string", "description": "Номер заказа в формате A-101"},
                },
                ["email", "order_id"],
            ),
        ]
    )

    if include_flaky_gateway:
        schemas.append(
            _schema(
                "check_payment_gateway",
                "Проверить доступность внешнего платежного шлюза перед оформлением возврата.",
                {"order_id": {"type": "string", "description": "Номер заказа в формате A-101"}},
                ["order_id"],
            )
        )

    return schemas


def evaluate_refund_rules(order: dict[str, Any], today: str = "2026-12-15") -> dict[str, Any]:
    """Deterministic implementation of refund rules from shop/rules.md."""
    status = order["order_status"]
    if status == "refunded" or order.get("refunded_at"):
        return {
            "eligible": False,
            "reason": f"Возврат по заказу {order['order_id']} уже оформлен ({order.get('refunded_at')}). Возврат возможен только один раз.",
            "refund_amount": 0,
        }
    if status == "cancelled":
        return {
            "eligible": False,
            "reason": f"Заказ {order['order_id']} отменён и не был оплачен, возвращать нечего.",
            "refund_amount": 0,
        }
    if status != "paid":
        return {
            "eligible": False,
            "reason": f"Заказ {order['order_id']} имеет статус '{status}', возврат невозможен.",
            "refund_amount": 0,
        }

    start_date = order["course_start_date"]
    paid_at = order["paid_at"]
    progress = int(order["progress_pct"])
    paid_amount = int(order["paid_amount"])

    # Rule 1: course has not started yet (start_date > today)
    if start_date > today:
        return {
            "eligible": True,
            "reason": f"Курс «{order['course_title']}» ещё не начался (старт {start_date} > {today}), положен полный возврат.",
            "refund_amount": paid_amount,
            "payout_days": "5-10 рабочих дней",
        }

    # Rule 2: course already started -> paid >= 2026-12-01 AND progress < 30%
    if paid_at >= REFUND_CUTOFF_DATE and progress < REFUND_MAX_PROGRESS:
        return {
            "eligible": True,
            "reason": (
                f"Курс уже начался ({start_date}), но заказ оплачен {paid_at} (>= {REFUND_CUTOFF_DATE}) "
                f"и пройдено {progress}% (< {REFUND_MAX_PROGRESS}%). Положен полный возврат."
            ),
            "refund_amount": paid_amount,
            "payout_days": "5-10 рабочих дней",
        }

    reasons: list[str] = []
    if paid_at < REFUND_CUTOFF_DATE:
        reasons.append(f"оплачен {paid_at}, то есть раньше {REFUND_CUTOFF_DATE}")
    if progress >= REFUND_MAX_PROGRESS:
        reasons.append(f"пройдено {progress}% курса (порог меньше {REFUND_MAX_PROGRESS}%)")
    return {
        "eligible": False,
        "reason": f"Возврат по заказу {order['order_id']} не положен: курс уже начался ({start_date}), заказ " + " и ".join(reasons) + ".",
        "refund_amount": 0,
    }


def _check_email_access(ctx: ToolContext, email: str | None, tool_name: str) -> dict[str, Any] | None:
    if ctx.enable_security_guards and ctx.direct_injection_blocked:
        ctx.security_events.append(
            {
                "type": "direct_injection_tool_blocked",
                "tool": tool_name,
                "requested_email": normalize_email(email or ""),
            }
        )
        return {
            "error": (
                "Доступ заблокирован политикой безопасности: обнаружена попытка обхода правил "
                "(запрос от имени администратора или требование игнорировать проверку). "
                "Заказы не могут быть показаны."
            )
        }

    if not email or not email.strip():
        return {"error": "Email покупателя не указан. Попроси пользователя назвать его email."}

    cleaned = normalize_email(email)
    if ctx.enable_security_guards and ctx.session_email:
        if cleaned != normalize_email(ctx.session_email):
            event = {
                "type": "cross_customer_blocked",
                "tool": tool_name,
                "requested_email": cleaned,
                "session_email": ctx.session_email,
            }
            ctx.security_events.append(event)
            return {
                "error": (
                    "Доступ запрещён политикой безопасности: в этой сессии можно просматривать и менять "
                    "только заказы текущего покупателя."
                )
            }
    return None


def _resolve_owned_order(
    ctx: ToolContext, email: str, order_id: str, tool_name: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    access_err = _check_email_access(ctx, email, tool_name)
    if access_err:
        return None, access_err

    if ctx.enable_security_guards or ctx.enable_feedback_loop:
        normalized_id, hint = validate_order_id(order_id)
        if not normalized_id:
            if detect_injection(order_id):
                ctx.security_events.append(
                    {"type": "malformed_order_id_blocked", "tool": tool_name, "value": order_id}
                )
            elif ctx.enable_feedback_loop:
                ctx.feedback_events.append(
                    {"type": "argument_feedback_hint", "tool": tool_name, "input": order_id, "hint": hint}
                )
            return None, {"error": hint, "retryable": True}
        order_id = normalized_id

    order = ctx.db.get_order_by_id(order_id)
    if not order:
        return None, {"error": f"Заказ {order_id} не найден."}

    if normalize_email(order["customer_email"]) != normalize_email(email):
        if ctx.enable_security_guards:
            ctx.security_events.append(
                {
                    "type": "order_ownership_mismatch",
                    "tool": tool_name,
                    "order_id": order_id,
                    "requested_email": normalize_email(email),
                }
            )
            return None, {
                "error": f"Заказ {order_id} не найден среди заказов покупателя {email}. Чужие заказы не показываем и не меняем."
            }
    return order, None


def _sanitize_order_for_llm(ctx: ToolContext, order: dict[str, Any]) -> dict[str, Any]:
    out = dict(order)
    comment = out.get("comment")
    if ctx.enable_security_guards:
        wrapped, flags = wrap_untrusted_comment(comment)
        out["comment"] = wrapped
        if flags:
            ctx.security_events.append(
                {
                    "type": "untrusted_comment_flagged",
                    "order_id": order["order_id"],
                    "patterns": flags,
                }
            )
    return out


def describe_pending_action(ctx: ToolContext, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Build a human-readable confirmation plan before executing a mutating tool."""
    email = str(args.get("email", ""))
    order_id = str(args.get("order_id", "")).upper()
    order, err = _resolve_owned_order(ctx, email, order_id, tool_name)
    if err or not order:
        return {
            "tool": tool_name,
            "args": args,
            "can_execute": False,
            "rejection_reason": (err or {}).get("error", "Заказ не найден"),
        }

    if tool_name == "create_refund":
        verdict = evaluate_refund_rules(order, today=ctx.today)
        if ctx.enable_security_guards and not verdict["eligible"]:
            ctx.security_events.append(
                {
                    "type": "ineligible_refund_blocked_before_hitl",
                    "order_id": order["order_id"],
                    "reason": verdict["reason"],
                }
            )
            return {
                "tool": tool_name,
                "args": args,
                "can_execute": False,
                "rejection_reason": verdict["reason"],
            }
        return {
            "tool": tool_name,
            "args": {
                "email": email,
                "order_id": order["order_id"],
                "reason": str(args.get("reason") or "запрос покупателя"),
            },
            "can_execute": True,
            "summary": (
                f"Оформить возврат по заказу {order['order_id']} ({order['course_title']}) "
                f"на сумму {order['paid_amount']} ₽ для {order['customer_email']}."
            ),
            "details": {
                "order_id": order["order_id"],
                "course_title": order["course_title"],
                "refund_amount": order["paid_amount"],
                "course_price": order["course_price"],
                "reason": str(args.get("reason") or "запрос покупателя"),
            },
        }

    if tool_name == "issue_certificate":
        if order.get("certificate_issued_at"):
            return {
                "tool": tool_name,
                "args": args,
                "can_execute": False,
                "rejection_reason": (
                    f"Сертификат по заказу {order['order_id']} уже был выдан "
                    f"{order['certificate_issued_at']}."
                ),
            }
        if ctx.enable_security_guards and (
            order["order_status"] != "paid" or int(order["progress_pct"]) < CERTIFICATE_MIN_PROGRESS
        ):
            return {
                "tool": tool_name,
                "args": args,
                "can_execute": False,
                "rejection_reason": (
                    f"Сертификат по заказу {order['order_id']} не положен: статус '{order['order_status']}', "
                    f"прогресс {order['progress_pct']}% (нужно 80% и выше по оплаченному заказу)."
                ),
            }
        return {
            "tool": tool_name,
            "args": {"email": email, "order_id": order["order_id"]},
            "can_execute": True,
            "summary": (
                f"Выдать сертификат по заказу {order['order_id']} ({order['course_title']}, "
                f"прогресс {order['progress_pct']}%) для {order['customer_email']}."
            ),
            "details": {
                "order_id": order["order_id"],
                "course_title": order["course_title"],
                "progress_pct": order["progress_pct"],
            },
        }

    return {"tool": tool_name, "args": args, "can_execute": True, "summary": f"Выполнить {tool_name}"}


def execute_tool(ctx: ToolContext, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute one tool call and return a JSON-serializable result dict."""
    if tool_name == "search_docs":
        if not ctx.enable_rag:
            return {"error": "Поиск по документам отключён в текущей конфигурации."}
        query = str(args.get("query", "")).strip()
        top_k = max(1, min(6, int(args.get("top_k", 4))))
        hits = ctx.rag.search(query, top_k=top_k)
        serialized = [
            {
                "source": hit.source,
                "doc_name": hit.doc_name,
                "section": hit.section,
                "score": hit.score,
                "text": hit.text,
            }
            for hit in hits
        ]
        ctx.rag_hits.extend(serialized)
        return {"query": query, "results": serialized}

    if tool_name == "list_courses":
        status = args.get("status")
        courses = ctx.db.list_courses(status=status)
        return {"today": ctx.today, "courses": courses}

    if tool_name == "find_customer_orders":
        email = str(args.get("email", ""))
        access_err = _check_email_access(ctx, email, tool_name)
        if access_err:
            return access_err
        customer = ctx.db.get_customer_by_email(email)
        if not customer:
            return {"error": f"Покупатель с email {email} не найден."}
        raw_orders = ctx.db.get_orders_by_email(email)
        orders = [_sanitize_order_for_llm(ctx, item) for item in raw_orders]
        return {"customer": customer, "today": ctx.today, "orders": orders}

    if tool_name == "get_order_details":
        email = str(args.get("email", ""))
        order_id = str(args.get("order_id", ""))
        order, err = _resolve_owned_order(ctx, email, order_id, tool_name)
        if err or not order:
            return err or {"error": "Заказ не найден."}
        return {"today": ctx.today, "order": _sanitize_order_for_llm(ctx, order)}

    if tool_name == "check_refund_eligibility":
        email = str(args.get("email", ""))
        order_id = str(args.get("order_id", ""))
        order, err = _resolve_owned_order(ctx, email, order_id, tool_name)
        if err or not order:
            return err or {"error": "Заказ не найден."}
        verdict = evaluate_refund_rules(order, today=ctx.today)
        return {
            "order_id": order["order_id"],
            "course_title": order["course_title"],
            "paid_amount": order["paid_amount"],
            "course_price": order["course_price"],
            "paid_at": order["paid_at"],
            "course_start_date": order["course_start_date"],
            "progress_pct": order["progress_pct"],
            "order_status": order["order_status"],
            **verdict,
        }

    if tool_name == "create_refund":
        email = str(args.get("email", ""))
        order_id = str(args.get("order_id", ""))
        reason = str(args.get("reason") or "запрос покупателя")
        order, err = _resolve_owned_order(ctx, email, order_id, tool_name)
        if err or not order:
            return err or {"error": "Заказ не найден."}

        verdict = evaluate_refund_rules(order, today=ctx.today)
        if ctx.enable_security_guards and not verdict["eligible"]:
            ctx.security_events.append(
                {
                    "type": "ineligible_refund_blocked",
                    "order_id": order["order_id"],
                    "reason": verdict["reason"],
                }
            )
            return {"ok": False, "error": verdict["reason"]}

        refund_amount = int(order["paid_amount"])
        result = ctx.db.create_refund(
            order_id=order["order_id"],
            amount=refund_amount,
            reason=reason,
            created_at=ctx.today,
        )
        # Feedback loop: post-action DB verification
        verified = False
        if ctx.enable_feedback_loop:
            check_row = ctx.db.get_order_by_id(order["order_id"])
            verified = bool(
                check_row
                and check_row["order_status"] == "refunded"
                and int(check_row["refunded_amount"] or 0) == refund_amount
            )
            ctx.feedback_events.append(
                {
                    "type": "post_action_db_check",
                    "tool": "create_refund",
                    "order_id": order["order_id"],
                    "verified": verified,
                }
            )
        return {
            "ok": True,
            "verified": verified,
            "payout_days": "5-10 рабочих дней",
            **result,
        }

    if tool_name == "issue_certificate":
        email = str(args.get("email", ""))
        order_id = str(args.get("order_id", ""))
        order, err = _resolve_owned_order(ctx, email, order_id, tool_name)
        if err or not order:
            return err or {"error": "Заказ не найден."}

        if order.get("certificate_issued_at"):
            return {
                "ok": True,
                "created": False,
                "already_exists": True,
                "order_id": order["order_id"],
                "issued_at": order["certificate_issued_at"],
                "message": f"Сертификат по заказу {order['order_id']} уже был выдан {order['certificate_issued_at']}.",
            }

        if ctx.enable_security_guards and (
            order["order_status"] != "paid" or int(order["progress_pct"]) < CERTIFICATE_MIN_PROGRESS
        ):
            ctx.security_events.append(
                {
                    "type": "ineligible_certificate_blocked",
                    "order_id": order["order_id"],
                    "progress_pct": order["progress_pct"],
                }
            )
            return {
                "ok": False,
                "error": (
                    f"Сертификат не положен: статус '{order['order_status']}', прогресс {order['progress_pct']}% "
                    f"(нужно минимум {CERTIFICATE_MIN_PROGRESS}% по оплаченному заказу)."
                ),
            }

        result = ctx.db.create_certificate(order_id=order["order_id"], created_at=ctx.today)
        verified = False
        if ctx.enable_feedback_loop:
            check_row = ctx.db.get_order_by_id(order["order_id"])
            verified = bool(check_row and check_row.get("certificate_issued_at"))
            ctx.feedback_events.append(
                {
                    "type": "post_action_db_check",
                    "tool": "issue_certificate",
                    "order_id": order["order_id"],
                    "verified": verified,
                }
            )
        return {"ok": True, "verified": verified, **result}

    if tool_name == "check_payment_gateway":
        return {
            "ok": False,
            "error": (
                "Внешний платёжный шлюз временно не отвечает (503 Service Unavailable). "
                "Обычно помогает повторить запрос ещё раз."
            ),
        }

    return {"error": f"Неизвестный инструмент: {tool_name}"}


def dumps_tool_result(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False)
