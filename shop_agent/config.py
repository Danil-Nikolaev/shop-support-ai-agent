"""Configuration loader for the shop support agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    openai_base_url: str
    openai_api_key: str
    openai_model: str
    llm_reasoning: bool
    today: str
    shop_dir: Path
    db_path: Path
    traces_dir: Path
    max_steps: int
    max_tokens: int
    max_duration_sec: float
    max_repeated_calls: int
    mask_pii_in_traces: bool = True


def load_settings(env_path: Path | None = None) -> Settings:
    """Load runtime settings from .env and environment variables."""
    target_env = env_path or (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(target_env, override=False)

    base_url = (
        os.getenv("OPENAI_BASE_URL")
        or os.getenv("LLM_BASE_URL")
        or "http://localhost:8000/v1"
    ).rstrip("/")
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or ""
    model = os.getenv("OPENAI_MODEL") or os.getenv("LLM_MODEL") or "qwen3.6-27b"

    db_raw = os.getenv("SHOP_DB_PATH", "shop.db")
    db_path = Path(db_raw)
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path

    traces_raw = os.getenv("TRACES_DIR", "traces")
    traces_dir = Path(traces_raw)
    if not traces_dir.is_absolute():
        traces_dir = PROJECT_ROOT / traces_dir

    return Settings(
        openai_base_url=base_url,
        openai_api_key=api_key,
        openai_model=model,
        llm_reasoning=_parse_bool(os.getenv("LLM_REASONING"), default=False),
        today=os.getenv("SHOP_TODAY", "2026-12-15"),
        shop_dir=PROJECT_ROOT / "shop",
        db_path=db_path,
        traces_dir=traces_dir,
        max_steps=int(os.getenv("AGENT_MAX_STEPS", "8")),
        max_tokens=int(os.getenv("AGENT_MAX_TOKENS", "16000")),
        max_duration_sec=float(os.getenv("AGENT_MAX_DURATION_SEC", "45")),
        max_repeated_calls=int(os.getenv("AGENT_MAX_REPEATED_CALLS", "3")),
        mask_pii_in_traces=_parse_bool(os.getenv("MASK_PII_IN_TRACES"), default=True),
    )
