"""Job-type registry.

A handler turns a job's `input` + `params` into a list of chat messages, and
(optionally) post-processes the model's answer into a structured result. New
job types are one entry here — the worker, store, and dashboard stay untouched.

v1 ships `prompt` only; `classify`/`summarize` land once the spine is proven.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

Messages = list[dict[str, str]]


@dataclass
class Handler:
    name: str
    description: str
    build_messages: Callable[[dict[str, Any], dict[str, Any]], Messages]
    # Optional: map raw answer text -> structured result. Default: identity.
    parse: Optional[Callable[[str, dict[str, Any]], Any]] = None


_REGISTRY: dict[str, Handler] = {}


def register(h: Handler) -> None:
    _REGISTRY[h.name] = h


def get(name: str) -> Handler:
    if name not in _REGISTRY:
        raise KeyError(f"unknown job type {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def names() -> list[str]:
    return sorted(_REGISTRY)


# ---- prompt: passthrough. input={"text": "..."}, optional params={"system": "..."} ----
def _prompt_messages(inp: dict[str, Any], params: dict[str, Any]) -> Messages:
    text = (inp.get("text") or "").strip()
    if not text:
        raise ValueError("prompt job requires input.text")
    msgs: Messages = []
    system = params.get("system")
    if system:
        msgs.append({"role": "system", "content": str(system)})
    msgs.append({"role": "user", "content": text})
    return msgs


register(Handler(
    name="prompt",
    description="Run a raw prompt. input.text (required), params.system (optional).",
    build_messages=_prompt_messages,
))


# ---- classify: constrained label. input={"text"}, params={"labels":[...], "instruction"?} ----
def _classify_messages(inp: dict[str, Any], params: dict[str, Any]) -> Messages:
    text = (inp.get("text") or "").strip()
    labels = params.get("labels") or []
    if not text:
        raise ValueError("classify job requires input.text")
    if not labels or len(labels) < 2:
        raise ValueError("classify job requires params.labels (>=2)")
    instruction = params.get("instruction") or "Classify the text."
    label_list = ", ".join(str(x) for x in labels)
    system = (
        f"You are a precise classifier. {instruction}\n"
        f"Choose EXACTLY ONE label from: {label_list}.\n"
        "Reply with ONLY the chosen label — no punctuation, no explanation."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]


def _classify_parse(answer: str, params: dict[str, Any]) -> str:
    """Snap the model's answer to one of the declared labels (case-insensitive,
    substring-tolerant). Falls back to the raw last line if nothing matches."""
    labels = [str(x) for x in (params.get("labels") or [])]
    a = answer.strip().lower()
    for lab in labels:                       # exact / startswith
        if a == lab.lower() or a.startswith(lab.lower()):
            return lab
    for lab in labels:                       # substring anywhere
        if lab.lower() in a:
            return lab
    return answer.strip().splitlines()[-1].strip() if answer.strip() else ""


register(Handler(
    name="classify",
    description="Pick one label. input.text, params.labels (>=2), params.instruction (optional).",
    build_messages=_classify_messages,
    parse=_classify_parse,
))


# ---- summarize: input={"text"}, params={"sentences"?:int, "style"?:str} ----
def _summarize_messages(inp: dict[str, Any], params: dict[str, Any]) -> Messages:
    text = (inp.get("text") or "").strip()
    if not text:
        raise ValueError("summarize job requires input.text")
    n = int(params.get("sentences", 3))
    style = params.get("style", "")
    system = (
        f"Summarize the user's text in at most {n} sentence(s)."
        + (f" Style: {style}." if style else "")
        + " Output only the summary."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]


register(Handler(
    name="summarize",
    description="Condense text. input.text, params.sentences (default 3), params.style (optional).",
    build_messages=_summarize_messages,
))
