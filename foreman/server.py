"""FastAPI app: REST + SSE + the dashboard.

Lifespan wires up the DB, one Ollama client, the single worker loop, and a
background /api/ps poller that feeds the VRAM/offload gauge.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from . import config, db, handlers
from .bus import EventBus
from .ollama import OllamaClient
from .worker import Worker

_STATIC = Path(__file__).parent / "static"


class State:
    client: OllamaClient
    bus: EventBus
    worker: Worker
    worker_task: asyncio.Task
    ps_task: asyncio.Task


S = State()


async def _ps_poller() -> None:
    while True:
        models = await S.client.ps()
        S.bus.publish({"type": "ps", "models": models})
        await asyncio.sleep(config.PS_POLL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    S.client = OllamaClient()
    S.bus = EventBus()
    S.worker = Worker(S.client, S.bus)
    S.worker_task = asyncio.create_task(S.worker.run_forever())
    S.ps_task = asyncio.create_task(_ps_poller())
    try:
        yield
    finally:
        S.worker.stop()
        S.ps_task.cancel()
        for t in (S.worker_task, S.ps_task):
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        await S.client.aclose()


app = FastAPI(title="ollama-foreman", lifespan=lifespan)


class JobIn(BaseModel):
    type: str = "prompt"
    input: dict[str, Any] = {}
    params: dict[str, Any] = {}
    model: Optional[str] = None
    think: Optional[bool] = None  # None = auto-detect from model capabilities


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> str:
    return (_STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/api/meta")
async def meta() -> dict[str, Any]:
    try:
        version = await S.client.version()
    except Exception:
        version = "unreachable"
    return {
        "ollama_host": config.OLLAMA_HOST,
        "ollama_version": version,
        "default_model": config.DEFAULT_MODEL,
        "job_types": handlers.names(),
    }


@app.post("/jobs")
async def create_job(job: JobIn) -> dict[str, Any]:
    if job.type not in handlers.names():
        raise HTTPException(400, f"unknown job type {job.type!r}; known: {handlers.names()}")
    job_id = await asyncio.to_thread(
        db.enqueue,
        job_type=job.type, text_input=job.input, params=job.params,
        model=job.model, think=job.think,
    )
    S.worker.nudge()
    S.bus.publish({"type": "queued", "id": job_id, "queue_depth": await asyncio.to_thread(db.queue_depth)})
    return {"id": job_id, "status": "queued"}


@app.get("/jobs")
async def get_jobs(limit: int = 50) -> dict[str, Any]:
    return {
        "jobs": await asyncio.to_thread(db.list_jobs, limit),
        "stats": await asyncio.to_thread(db.stats),
    }


@app.get("/jobs/{job_id}")
async def get_job(job_id: int) -> dict[str, Any]:
    job = await asyncio.to_thread(db.get_job, job_id)
    if not job:
        raise HTTPException(404, "no such job")
    return job


@app.get("/stats")
async def get_stats() -> dict[str, Any]:
    return await asyncio.to_thread(db.stats)


@app.get("/events")
async def events(request: Request) -> StreamingResponse:
    q = S.bus.subscribe()

    async def gen():
        # prime the client with current ps + queue depth
        yield f"data: {json.dumps({'type': 'hello', 'queue_depth': await asyncio.to_thread(db.queue_depth)})}\n\n"
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            S.bus.unsubscribe(q)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })
