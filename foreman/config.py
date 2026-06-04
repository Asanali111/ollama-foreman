"""Configuration — everything env-overridable so the same code runs on the Mac
(pointed at a remote Ollama) or directly on the Windows GPU box.

    OLLAMA_HOST       where Ollama listens            (default http://127.0.0.1:11434)
    FOREMAN_MODEL     default model for jobs           (default deepseek-r1:8b)
    FOREMAN_DB        sqlite path                       (default ~/.ollama-foreman/foreman.db)
    FOREMAN_HOST      dashboard bind host               (default 127.0.0.1)
    FOREMAN_PORT      dashboard port                    (default 8770)
    FOREMAN_PS_POLL   seconds between /api/ps polls      (default 2.0)
"""
from __future__ import annotations

import os
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip() or default


OLLAMA_HOST: str = _env("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL: str = _env("FOREMAN_MODEL", "deepseek-r1:8b")
HOST: str = _env("FOREMAN_HOST", "127.0.0.1")
PORT: int = int(_env("FOREMAN_PORT", "8770"))
PS_POLL_SECONDS: float = float(_env("FOREMAN_PS_POLL", "2.0"))

_db_default = str(Path.home() / ".ollama-foreman" / "foreman.db")
DB_PATH: str = _env("FOREMAN_DB", _db_default)
