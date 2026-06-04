"""Async Ollama client.

Uses /api/chat with streaming. For reasoning models (deepseek-r1 etc.) Ollama
splits the response into a separate `thinking` field from `content` when
`think=true` — cleaner than regex-parsing <think> tags out of one stream.
Whether a model supports thinking is read from /api/show capabilities and
cached, so the same code does the right thing for gemma2 (no think) and r1.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

import httpx

from . import config


@dataclass
class StreamEvent:
    """One step of a streaming chat response."""
    kind: str                       # "thinking" | "content" | "done"
    text: str = ""                  # delta text (for thinking/content)
    stats: dict[str, Any] = field(default_factory=dict)  # final-chunk stats (for done)


class OllamaClient:
    def __init__(self, host: str | None = None) -> None:
        self.host = (host or config.OLLAMA_HOST).rstrip("/")
        self._client = httpx.AsyncClient(base_url=self.host, timeout=None)
        self._caps: dict[str, list[str]] = {}  # model -> capabilities

    async def aclose(self) -> None:
        await self._client.aclose()

    async def version(self) -> str:
        r = await self._client.get("/api/version", timeout=5.0)
        r.raise_for_status()
        return r.json().get("version", "?")

    async def capabilities(self, model: str) -> list[str]:
        if model not in self._caps:
            try:
                r = await self._client.post("/api/show", json={"model": model}, timeout=10.0)
                r.raise_for_status()
                self._caps[model] = r.json().get("capabilities", []) or []
            except httpx.HTTPError:
                self._caps[model] = []
        return self._caps[model]

    async def supports_thinking(self, model: str) -> bool:
        return "thinking" in await self.capabilities(model)

    async def ps(self) -> list[dict[str, Any]]:
        """Currently loaded models, with size (total) and size_vram (on GPU).
        The gap size - size_vram is the CPU-offloaded portion — the number that
        explains a tok/s cliff on a small card."""
        try:
            r = await self._client.get("/api/ps", timeout=5.0)
            r.raise_for_status()
            return r.json().get("models", []) or []
        except httpx.HTTPError:
            return []

    async def chat_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        think: Optional[bool] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> AsyncIterator[StreamEvent]:
        """Yield StreamEvents. `think=None` → auto-enable when the model supports it."""
        if think is None:
            think = await self.supports_thinking(model)

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if think:
            payload["think"] = True
        if options:
            payload["options"] = options

        async with self._client.stream("POST", "/api/chat", json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", "replace")
                raise OllamaError(f"HTTP {resp.status_code}: {body[:500]}")
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("error"):
                    raise OllamaError(str(obj["error"]))
                msg = obj.get("message") or {}
                thinking_delta = msg.get("thinking")
                content_delta = msg.get("content")
                if thinking_delta:
                    yield StreamEvent(kind="thinking", text=thinking_delta)
                if content_delta:
                    yield StreamEvent(kind="content", text=content_delta)
                if obj.get("done"):
                    stats = {k: obj.get(k) for k in (
                        "prompt_eval_count", "prompt_eval_duration",
                        "eval_count", "eval_duration",
                        "total_duration", "load_duration",
                    )}
                    yield StreamEvent(kind="done", stats=stats)


class OllamaError(RuntimeError):
    pass
