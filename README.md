# Агент поддержки магазина онлайн-курсов

Итоговый проект по курсу «Разработка ИИ-агентов» (МНАД ВШЭ, 2 модуль 2026).

Агент помогает покупателям магазина онлайн-курсов на базе официальных файлов из папки `shop/`: `shop.sql`, `rules.md` и `courses.md`. Он ищет заказы по email, проверяет статус и прогресс, отвечает по правилам магазина и программам курсов, оформляет возвраты и выдаёт сертификаты с подтверждением человека.

## Демо-видео (экзамен)

- Ссылка на видео (3-5 минут): `[вставить ссылку после записи]`
- Отчёт с результатами до/после и разбором ошибок: [`REPORT.md`](REPORT.md)

## Что реализовано

Базовая часть (4 балла) и выбранные фичи (с запасом до максимума 10/10):

- **Свой агентский цикл** (`shop_agent/agent.py`): прозрачный tool-calling цикл на Python без тяжёлых агентских фреймворков. Работает через любой OpenAI-совместимый API (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, также поддерживаются алиасы `LLM_*` из ноутбуков курса).
- **Инструменты поверх SQLite** (`shop_agent/db.py`, `shop_agent/tools.py`): 7 компактных инструментов с параметризованными SQL-запросами и фиксированной датой «сегодня» `2026-12-15`.
- **Поиск по документам (RAG)** (`shop_agent/rag.py`): гибридный полнотекстовый индекс в SQLite FTS5 (BM25 по словам + триграммы + RRF) по разделам `shop/rules.md` и `shop/courses.md` с возвратом источников `[файл :: раздел]`.
- **Защита от prompt injection** (`shop_agent/security.py`, `shop_agent/tools.py`): изоляция пользовательских комментариев в `<untrusted_customer_comment>`, привязка сессии к `session_email`, валидация формата номера заказа и повторная проверка всех бизнес-правил в коде инструментов.
- **Human-in-the-loop (HITL)** (`shop_agent/agent.py`, `shop_agent/web.py`, `shop_agent/cli.py`): мутирующие операции (`create_refund`, `issue_certificate`) ставят цикл на паузу, показывают план действия и выполняются только после явного подтверждения человеком.
- **Лимиты** (`shop_agent/agent.py`): жёсткие ограничения `max_steps`, `max_tokens`, `max_duration_sec` и детектор зацикливания `max_repeated_calls` с честным сообщением о невозможности завершить задачу.
- **Трейсы** (`shop_agent/tracing.py`): структурированный JSONL-лог (`traces/runs.jsonl`) со спанами вызовов модели, инструментов, HITL и блокировок безопасности, токенами, временем и маскировкой email.
- **Feedback loop** (`shop_agent/tools.py`): подсказка формата при ошибке аргумента (например `102` -> `A-102`) и контрольное чтение записи в SQLite после возврата или выдачи сертификата.
- **Интерфейс чата** (`shop_agent/web.py`, `shop_agent/static/`): двухпанельный веб-чат на FastAPI с кнопками HITL, готовыми демо-сценариями и живым инспектором шагов, RAG и трейсов.
- **Песочница Docker** (`Dockerfile`, `docker-compose.yml`, `scripts/verify_sandbox.sh`): запуск под non-root пользователем (`uid 10001`), read-only корень ФС, `--cap-drop=ALL`, `noexec` на `/tmp` и проверка изоляции хоста.
- **Версионированный eval и анализ ошибок** (`eval/dataset_v1.jsonl`, `eval/runner.py`, `REPORT.md`): 28 кейсов, по 3 прогона каждый (84 запуска на версию), проверка кодом, сравнение `v1_baseline` против `v2_hardened`.

## Быстрый старт

Требуется Python 3.12+.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 1. Загрузка базы данных из `shop/shop.sql`

Официальная команда из первой строки `shop.sql`:

```bash
python -c "import sqlite3; sqlite3.connect('shop.db').executescript(open('shop/shop.sql', encoding='utf-8').read())"
```

### 2. Настройка LLM API

Скопируйте шаблон `.env.example` в `.env` и заполните адрес API, ключ и модель (подойдёт учебный эндпоинт курса, `qubs.dev` или любой OpenAI-совместимый сервер):

```bash
cp .env.example .env
```

Файл `.env` добавлен в `.gitignore` и никогда не попадает в репозиторий.

### 3. Запуск агента

Веб-чат с инспектором трейсов и кнопками HITL:

```bash
uvicorn shop_agent.web:app --host 127.0.0.1 --port 8000
```

После запуска откройте `http://127.0.0.1:8000`.

Консольный чат (CLI) с подтверждением `[y/N]`:

```bash
python -m shop_agent.cli --mode v2_hardened
```

### 4. Запуск eval-набора (28 кейсов x 3 прогона)

Каждый запуск проходит на свежей изолированной копии `shop.db`:

```bash
# Базовая версия (до улучшений)
python -m eval.runner --mode v1_baseline --runs 3 --workers 1 --delay 0.8 --out eval/results/v1_baseline.json

# Защищённая версия (после улучшений)
python -m eval.runner --mode v2_hardened --runs 3 --workers 1 --delay 0.8 --out eval/results/v2_hardened.json
```

### 5. Офлайн-тесты и линтер (без сети и секретов)

Автотесты используют детерминированный `MockLLMClient` и запускаются в GitHub Actions CI:

```bash
ruff check shop_agent eval tests
pytest -v
```

### 6. Проверка Docker-песочницы

```bash
bash scripts/verify_sandbox.sh
```

Скрипт собирает образ и проверяет внутри контейнера, что процесс работает не от `root`, `/app` и `/etc` защищены от записи, файлы хоста недоступны, `/tmp` смонтирован с `noexec`, сеть отключена при `--network=none`, а запись разрешена только в `/data/shop.db`.

## Структура репозитория

```text
shop/                  # Официальные shop.sql, rules.md, courses.md
shop_agent/
  agent.py             # Свой цикл агента, HITL pause/resume, лимиты, режимы v1/v2
  tools.py             # 7 инструментов, проверка правил возврата и сертификатов, feedback loop
  security.py          # Изоляция комментариев, детектор инъекций, валидация order_id, маскировка email
  rag.py               # Гибридный SQLite FTS5 индекс (BM25 + trigram + RRF)
  db.py                # Параметризованный слой SQLite и идемпотентные вставки
  llm.py               # Тонкий OpenAI-compatible клиент с backoff + MockLLMClient
  tracing.py           # JSONL-трейсы прогонов (traces/runs.jsonl)
  web.py, static/      # FastAPI-сервер и двухпанельный веб-чат
  cli.py               # Консольный интерфейс
eval/
  dataset_v1.jsonl     # 28 кейсов с тегами и проверками кодом
  scorers.py           # Автоматическая проверка БД, траектории инструментов и ответов
  runner.py            # 3-кратный прогон и расчёт метрик
  results/             # Сохранённые результаты v1_baseline.json, v2_hardened_iter1.json и v2_hardened.json
scripts/
  verify_sandbox.sh    # Проверка ограничений Docker-песочницы
tests/                 # Офлайн pytest-набор для CI
```
