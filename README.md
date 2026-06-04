# ollama-foreman

A tiny local **job runner + live telemetry dashboard** for Ollama models.

It treats your local model as what it actually is on modest hardware — a
**private, always-on background worker** — instead of a chatbot. You queue
bounded jobs (prompts, classification, summarization), and watch them run with
real-time **tokens/sec**, **VRAM offload**, and (for reasoning models like
`deepseek-r1`) the **thinking-vs-answer** token split.

It's a single CLI — `foreman serve | submit | tail | stats` — built to run on
whatever box has the GPU (e.g. a Windows laptop with an NVIDIA card). The stack
is small and cross-platform: FastAPI + SQLite + SSE, no build step.

```
┌────────── dashboard (SSE) ──────────┐
│  live tok/s · queue · VRAM offload  │
└───────────────▲─────────────────────┘
   POST /jobs    │ events
┌───────────────┴─────────────────────┐
│ FastAPI  ──>  SQLite queue           │
│              ──>  single worker  ──> Ollama /api/chat (stream)
└──────────────────────────────────────┘
```

## Why single-worker?

One GPU runs one model at a time. Concurrency buys nothing on a 6 GB card and
just thrashes VRAM, so the worker pulls one job at a time, oldest first.

## Install

[uv](https://docs.astral.sh/uv/) is the simplest path on every OS.

**Windows** (PowerShell — the intended GPU host):

```powershell
winget install astral-sh.uv        # or: irm https://astral.sh/uv/install.ps1 | iex
git clone https://github.com/Asanali111/ollama-foreman
cd ollama-foreman
uv sync
uv run foreman serve               # dashboard at http://127.0.0.1:8770
```

Or install it as a global `foreman` command:

```powershell
uv tool install .
foreman serve
```

**macOS / Linux:**

```bash
cd ollama-foreman && uv sync
uv run foreman serve
```

(`uv sync` automatically skips `uvloop` on Windows — uvicorn falls back to the
asyncio loop there, no action needed.)

## Run

```bash
uv run foreman serve          # dashboard at http://127.0.0.1:8770
```

Everything is env-overridable — the key one is `OLLAMA_HOST`, so you can run the
dashboard on your Mac/laptop while the model runs on your GPU box:

```bash
# on the GPU box, expose Ollama to the LAN:
OLLAMA_HOST=0.0.0.0:11434 ollama serve

# on the laptop:
OLLAMA_HOST=http://<gpu-box-ip>:11434 FOREMAN_MODEL=deepseek-r1:8b uv run foreman serve
```

| env | default | meaning |
|-----|---------|---------|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | where Ollama listens |
| `FOREMAN_MODEL` | `deepseek-r1:8b` | default model for jobs |
| `FOREMAN_DB` | `~/.ollama-foreman/foreman.db` | sqlite path |
| `FOREMAN_HOST` / `FOREMAN_PORT` | `127.0.0.1` / `8770` | dashboard bind |
| `FOREMAN_PS_POLL` | `2.0` | seconds between VRAM polls |

## Submit jobs

From the dashboard form, the REST API, or the CLI:

```bash
# prompt
uv run foreman submit "Explain RRF ranking in two sentences." --wait

# classify  (the Wevex smart-capture use case)
uv run foreman submit --type classify \
  --labels keep,drop \
  --instruction "Is this a durable decision worth saving, or conversational noise?" \
  "Decided to switch the reranker to FlashRank for the no-API-key constraint." --wait

# summarize
cat notes.md | uv run foreman submit --type summarize --sentences 3 --wait

# watch everything live in another terminal
uv run foreman tail
uv run foreman stats
```

REST:

```bash
curl localhost:8770/jobs -d '{"type":"prompt","input":{"text":"hello"}}' -H 'Content-Type: application/json'
curl localhost:8770/jobs            # recent jobs + aggregate stats
curl localhost:8770/jobs/1          # one job, full telemetry
```

## Telemetry that matters on a small card

- **tok/s** — stored authoritatively from Ollama's final-chunk
  `eval_count / eval_duration`. The live dashboard number is a rolling
  inter-token estimate (display only); the stored one is the truth.
- **VRAM offload** — from `/api/ps`, the gap between `size` (total) and
  `size_vram` (on GPU). When context growth pushes layers to CPU,
  `size_vram < size` and tok/s drops off a cliff. The gauge flags exactly that.
- **thinking vs answer** — reasoning models stream a separate `thinking` field
  (auto-detected via `/api/show` capabilities). The dashboard shows the phase
  live so you can *see* the reasoning-token tax; both texts are stored.

## Job types

| type | input | params |
|------|-------|--------|
| `prompt` | `text` | `system` (optional) |
| `classify` | `text` | `labels` (≥2), `instruction` (optional) |
| `summarize` | `text` | `sentences` (default 3), `style` (optional) |

Adding a type is one entry in `foreman/handlers.py` — the worker, store, and
dashboard don't change.
