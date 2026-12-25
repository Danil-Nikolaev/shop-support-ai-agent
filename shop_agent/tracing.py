"""Structured JSONL tracing for agent runs, LLM calls, tool executions, and guard events."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shop_agent.security import redact_emails_in_text


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sanitize_value(value: Any, mask_pii: bool) -> Any:
    if not mask_pii:
        return value
    if isinstance(value, str):
        return redact_emails_in_text(value)
    if isinstance(value, list):
        return [_sanitize_value(item, mask_pii) for item in value]
    if isinstance(value, dict):
        return {k: _sanitize_value(v, mask_pii) for k, v in value.items()}
    return value


@dataclass
class TraceSpan:
    span_id: str
    kind: str
    name: str
    step: int
    started_at: str
    duration_ms: float
    status: str = "ok"
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "kind": self.kind,
            "name": self.name,
            "step": self.step,
            "started_at": self.started_at,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "attributes": self.attributes,
        }


class TraceRecorder:
    """Collects spans for a single agent turn and writes them to traces/runs.jsonl."""

    def __init__(
        self,
        traces_dir: Path,
        mode: str,
        model: str,
        user_message: str,
        session_id: str = "",
        mask_pii: bool = True,
    ) -> None:
        self.trace_id = uuid.uuid4().hex[:12]
        self.traces_dir = Path(traces_dir)
        self.mode = mode
        self.model = model
        self.session_id = session_id or self.trace_id
        self.mask_pii = mask_pii
        self.user_message = redact_emails_in_text(user_message) if mask_pii else user_message
        self.started_at = _utc_now_iso()
        self._start_perf = time.perf_counter()
        self.spans: list[TraceSpan] = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.status = "running"
        self.stop_reason = ""
        self.final_answer = ""

    def add_span(
        self,
        kind: str,
        name: str,
        step: int,
        duration_ms: float,
        status: str = "ok",
        attributes: dict[str, Any] | None = None,
    ) -> TraceSpan:
        span = TraceSpan(
            span_id=uuid.uuid4().hex[:8],
            kind=kind,
            name=name,
            step=step,
            started_at=_utc_now_iso(),
            duration_ms=duration_ms,
            status=status,
            attributes=_sanitize_value(attributes or {}, self.mask_pii),
        )
        self.spans.append(span)
        return span

    def add_usage(self, prompt_tokens: int, completion_tokens: int, total_tokens: int) -> None:
        self.prompt_tokens += max(0, prompt_tokens)
        self.completion_tokens += max(0, completion_tokens)
        if total_tokens > 0:
            self.total_tokens += total_tokens
        else:
            self.total_tokens += max(0, prompt_tokens) + max(0, completion_tokens)

    def to_dict(self) -> dict[str, Any]:
        total_ms = (time.perf_counter() - self._start_perf) * 1000.0
        answer = redact_emails_in_text(self.final_answer) if self.mask_pii else self.final_answer
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "mode": self.mode,
            "model": self.model,
            "started_at": self.started_at,
            "duration_ms": round(total_ms, 2),
            "status": self.status,
            "stop_reason": self.stop_reason,
            "user_message": self.user_message,
            "final_answer": answer,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            },
            "spans": [span.to_dict() for span in self.spans],
        }

    def finalize_and_save(self, status: str, stop_reason: str, final_answer: str) -> dict[str, Any]:
        self.status = status
        self.stop_reason = stop_reason
        self.final_answer = final_answer
        record = self.to_dict()
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.traces_dir / "runs.jsonl"
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def load_recent_traces(traces_dir: Path, limit: int = 20) -> list[dict[str, Any]]:
    """Read the most recent trace records from traces/runs.jsonl."""
    path = Path(traces_dir) / "runs.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    records: list[dict[str, Any]] = []
    for raw in lines[-limit:]:
        raw = raw.strip()
        if not raw:
            continue
        try:
            records.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return list(reversed(records))
