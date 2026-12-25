"""Interactive CLI chat for the shop support agent with HITL confirmation."""

from __future__ import annotations

import argparse

from shop_agent.agent import AgentConfig, AgentSession, SupportAgent
from shop_agent.config import load_settings
from shop_agent.db import ShopDB, init_db
from shop_agent.llm import OpenAICompatibleClient
from shop_agent.rag import DocIndex


def build_agent(mode: str = "v2_hardened") -> tuple[SupportAgent, ShopDB]:
    settings = load_settings()
    if not settings.db_path.exists():
        init_db(settings.db_path, settings.shop_dir / "shop.sql")
    db = ShopDB(settings.db_path)
    rag = DocIndex([settings.shop_dir / "rules.md", settings.shop_dir / "courses.md"])
    llm = OpenAICompatibleClient(
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        reasoning=settings.llm_reasoning,
    )
    cfg = (
        AgentConfig.hardened(
            today=settings.today,
            max_steps=settings.max_steps,
            max_tokens=settings.max_tokens,
            max_duration_sec=settings.max_duration_sec,
            max_repeated_calls=settings.max_repeated_calls,
            mask_pii_in_traces=settings.mask_pii_in_traces,
        )
        if mode == "v2_hardened"
        else AgentConfig.baseline(today=settings.today)
    )
    return SupportAgent(llm=llm, db=db, rag=rag, traces_dir=settings.traces_dir, config=cfg), db


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI chat with the online course shop support agent")
    parser.add_argument("--mode", choices=["v2_hardened", "v1_baseline"], default="v2_hardened")
    parser.add_argument("--email", default=None, help="Pre-bind customer email for the session")
    parser.add_argument("--reset-db", action="store_true", help="Reset shop.db from shop/shop.sql before start")
    args = parser.parse_args()

    settings = load_settings()
    if args.reset_db:
        init_db(settings.db_path, settings.shop_dir / "shop.sql")
        print(f"База данных пересоздана: {settings.db_path}")

    agent, _ = build_agent(mode=args.mode)
    session = AgentSession(session_email=args.email)
    print(f"Агент поддержки магазина курсов (режим: {args.mode}, модель: {settings.openai_model})")
    print("Введите вопрос или 'exit' для выхода.\n")

    while True:
        try:
            user_input = input("Вы> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        result = agent.run_turn(user_input, session=session)
        while result.status == "awaiting_confirmation" and result.pending_action:
            print(f"\n[HITL] {result.pending_action.summary}")
            confirm = input("Подтвердить действие? [y/N]: ").strip().lower()
            approved = confirm in {"y", "yes", "д", "да"}
            result = agent.resume_after_confirmation(session, approved=approved)

        print(f"\nАгент> {result.answer}")
        tools_used = ", ".join(tc["name"] for tc in result.tool_calls) or "нет"
        print(
            f"[trace={result.trace_id} | шагов={result.steps} | токены={result.total_tokens} "
            f"| {result.duration_ms:.0f} мс | инструменты: {tools_used}]\n"
        )


if __name__ == "__main__":
    main()
