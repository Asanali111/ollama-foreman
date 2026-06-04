"""The worker loop — single worker, because one GPU runs one model at a time.

Pulls the oldest queued job, streams it through Ollama, accumulates the answer
(and reasoning text, if any), throttles live token events to the bus, and on
completion stores the authoritative telemetry from the final chunk.
"""
from __future__ import annotations

import asyncio
import time
from typing import Optional

from . import config, db, handlers
from .bus import EventBus
from .ollama import OllamaClient, OllamaError

_TOKEN_EMIT_INTERVAL = 0.12  # seconds between live token events


class Worker:
    def __init__(self, client: OllamaClient, bus: EventBus) -> None:
        self.client = client
        self.bus = bus
        self.wake = asyncio.Event()
        self._stop = False

    def nudge(self) -> None:
        """Tell the worker a new job may be waiting."""
        self.wake.set()

    async def run_forever(self) -> None:
        while not self._stop:
            job = await asyncio.to_thread(db.claim_next)
            if job is None:
                self.bus.publish({"type": "idle", "queue_depth": await asyncio.to_thread(db.queue_depth)})
                self.wake.clear()
                try:
                    await asyncio.wait_for(self.wake.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
                continue
            await self._run_job(job)

    def stop(self) -> None:
        self._stop = True
        self.wake.set()

    async def _run_job(self, job: dict) -> None:
        job_id = job["id"]
        model = job.get("model") or config.DEFAULT_MODEL
        think = job.get("think")  # None=auto, True/False explicit
        depth = await asyncio.to_thread(db.queue_depth)

        try:
            handler = handlers.get(job["type"])
            messages = handler.build_messages(job["input"], job["params"])
        except (KeyError, ValueError) as e:
            await asyncio.to_thread(db.finish_err, job_id, f"bad job: {e}")
            self.bus.publish({"type": "job_done", "id": job_id, "status": "error", "error": str(e)})
            return

        self.bus.publish({
            "type": "job_start", "id": job_id, "job_type": job["type"],
            "model": model, "queue_depth": depth,
            "preview": (job["input"].get("text") or "")[:140],
        })

        answer_parts: list[str] = []
        thinking_parts: list[str] = []
        think_chunks = 0
        answer_chunks = 0
        stats: dict = {}
        phase = "thinking"
        first_token_t: Optional[float] = None
        last_emit = 0.0
        n_tokens = 0  # stream chunks ~ generated tokens (live proxy)

        try:
            async for ev in self.client.chat_stream(model, messages, think=think):
                now = time.monotonic()
                if ev.kind == "thinking":
                    thinking_parts.append(ev.text)
                    think_chunks += 1
                    phase = "thinking"
                elif ev.kind == "content":
                    answer_parts.append(ev.text)
                    answer_chunks += 1
                    phase = "answering"
                elif ev.kind == "done":
                    stats = ev.stats
                    break

                if ev.kind in ("thinking", "content"):
                    n_tokens += 1
                    if first_token_t is None:
                        first_token_t = now  # marks time-to-first-token boundary
                    if now - last_emit >= _TOKEN_EMIT_INTERVAL:
                        last_emit = now
                        # inter-token rate: tokens AFTER the first, over time since the
                        # first arrived. Excludes prompt-eval/TTFT, display-only.
                        elapsed = now - first_token_t
                        rolling = round((n_tokens - 1) / elapsed, 1) if (n_tokens > 1 and elapsed > 0) else None
                        self.bus.publish({
                            "type": "token", "id": job_id, "phase": phase,
                            "tokens": n_tokens, "rolling_tps": rolling,
                            "think_chunks": think_chunks, "answer_chunks": answer_chunks,
                        })

            answer = "".join(answer_parts).strip()
            thinking = "".join(thinking_parts).strip()
            if handler.parse is not None:
                try:
                    answer = str(handler.parse(answer, job["params"]))
                except Exception:  # noqa: BLE001 — never lose the raw answer to a parse bug
                    pass
            await asyncio.to_thread(
                db.finish_ok, job_id,
                answer=answer, thinking=thinking, model=model, stats=stats,
                think_chunks=think_chunks, answer_chunks=answer_chunks,
            )
            stored = await asyncio.to_thread(db.get_job, job_id)
            self.bus.publish({
                "type": "job_done", "id": job_id, "status": "done",
                "tokens_per_sec": stored.get("tokens_per_sec"),
                "eval_count": stored.get("eval_count"),
                "model": model,
            })
        except (OllamaError, Exception) as e:  # noqa: BLE001 — store any failure
            await asyncio.to_thread(db.finish_err, job_id, f"{type(e).__name__}: {e}")
            self.bus.publish({"type": "job_done", "id": job_id, "status": "error", "error": str(e)})
