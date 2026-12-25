"""Tests for SQLite FTS5 hybrid RAG retrieval accuracy over rules.md and courses.md."""

from __future__ import annotations

from shop_agent.config import PROJECT_ROOT
from shop_agent.rag import DocIndex

GOLD_QUERIES = [
    ("сколько рабочих дней возвращаются деньги на карту", "Возврат"),
    ("когда выдаётся сертификат процент прогресса", "Сертификат"),
    ("можно ли перенести курс на другого покупателя", "Чего не делаем"),
    ("кто ведёт курс LLM-инженерия нужна ли видеокарта", "LLM-инженерия"),
    ("каникулы на курсе Разработка ИИ-агентов доступ к API", "Разработка ИИ-агентов"),
    ("самый короткий по нагрузке курс Git для команды", "Git для команды"),
    ("сколько месяцев доступны записи лекций после окончания", "Как устроены курсы"),
]


def test_rag_hybrid_hit_at_3() -> None:
    index = DocIndex([PROJECT_ROOT / "shop" / "rules.md", PROJECT_ROOT / "shop" / "courses.md"])
    assert len(index.chunks) >= 14

    hits_count = 0
    for query, expected_section in GOLD_QUERIES:
        results = index.search(query, top_k=3)
        assert results, f"Empty search results for: {query}"
        if any(expected_section.lower() in r.section.lower() for r in results):
            hits_count += 1

    hit_at_3 = hits_count / len(GOLD_QUERIES)
    assert hit_at_3 == 1.0, f"Expected hit@3=1.0, got {hit_at_3}"
