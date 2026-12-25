"""Thin OpenAI-compatible LLM client and deterministic MockLLMClient for offline tests/CI."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import httpx


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    reasoning: str = ""


class LLMClient(Protocol):
    model: str

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse: ...


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"_raw": raw}


class OpenAICompatibleClient:
    """Minimal HTTP client for OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        reasoning: bool = False,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.reasoning = reasoning
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)
        self._supports_chat_template_kwargs = True

    def _build_body(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        include_thinking_toggle: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if include_thinking_toggle and not self.reasoning:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        start = time.perf_counter()

        resp: httpx.Response | None = None
        for attempt in range(10):
            body = self._build_body(
                messages=messages,
                tools=tools,
                temperature=temperature,
                include_thinking_toggle=self._supports_chat_template_kwargs,
            )
            resp = self._client.post(url, headers=headers, json=body)

            # Fallback for OpenAI-compatible servers that reject vLLM chat_template_kwargs
            if resp.status_code == 400 and self._supports_chat_template_kwargs and not self.reasoning:
                self._supports_chat_template_kwargs = False
                continue

            if resp.status_code in {429, 502, 503, 504} and attempt < 9:
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait_sec = min(30.0, float(retry_after))
                    except ValueError:
                        wait_sec = min(20.0, 3.0 * (attempt + 1))
                else:
                    wait_sec = min(20.0, 3.0 * (attempt + 1))
                time.sleep(wait_sec)
                continue
            break

        assert resp is not None
        resp.raise_for_status()
        data = resp.json()
        latency_ms = (time.perf_counter() - start) * 1000.0

        message = data["choices"][0]["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        parsed_calls: list[ToolCall] = []
        for raw_call in message.get("tool_calls") or []:
            fn = raw_call.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            parsed_calls.append(
                ToolCall(
                    id=raw_call.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    name=fn.get("name", ""),
                    arguments=_parse_tool_arguments(raw_args),
                    raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
                )
            )

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            reasoning=reasoning,
        )


ScriptedHandler = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], LLMResponse]


class MockLLMClient:
    """Deterministic offline LLM client for pytest and GitHub Actions CI."""

    def __init__(
        self,
        responses: list[LLMResponse] | None = None,
        handler: ScriptedHandler | None = None,
        model: str = "mock-llm-v1",
    ) -> None:
        self.model = model
        self._responses = list(responses or [])
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools, "temperature": temperature})
        if self._handler is not None:
            return self._handler(messages, tools)
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(
            content="Напишите на support@example.com",
            prompt_tokens=40,
            completion_tokens=10,
            total_tokens=50,
            latency_ms=1.0,
        )
