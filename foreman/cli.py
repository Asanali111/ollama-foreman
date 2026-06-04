"""`foreman` CLI.

    foreman serve                          run the dashboard + worker (default)
    foreman submit "text"                  enqueue a prompt job
    foreman submit --type classify --labels keep,drop --instruction "..." "text"
    foreman submit --type summarize --sentences 2 "long text..."
    foreman submit "text" --wait           block until done, print the answer
    foreman tail                           stream live events
    foreman stats                          show aggregate throughput
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from . import config


def _base() -> str:
    return f"http://{config.HOST}:{config.PORT}"


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    host = args.host or config.HOST
    port = args.port or config.PORT
    print(f"ollama-foreman → http://{host}:{port}  (ollama: {config.OLLAMA_HOST}, model: {config.DEFAULT_MODEL})")
    uvicorn.run("foreman.server:app", host=host, port=port, log_level="info")
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    import httpx
    text = args.text if args.text is not None else sys.stdin.read()
    text = text.strip()
    if not text:
        print("nothing to submit (no text / empty stdin)", file=sys.stderr)
        return 2

    params: dict = {}
    if args.type == "classify":
        if not args.labels:
            print("classify needs --labels a,b,c", file=sys.stderr)
            return 2
        params["labels"] = [s.strip() for s in args.labels.split(",") if s.strip()]
        if args.instruction:
            params["instruction"] = args.instruction
    elif args.type == "summarize":
        if args.sentences:
            params["sentences"] = args.sentences

    body: dict = {"type": args.type, "input": {"text": text}, "params": params}
    if args.model:
        body["model"] = args.model
    if args.think in ("on", "off"):
        body["think"] = args.think == "on"

    try:
        r = httpx.post(f"{_base()}/jobs", json=body, timeout=10.0)
        r.raise_for_status()
        job_id = r.json()["id"]
    except httpx.HTTPError as e:
        print(f"could not reach foreman at {_base()} ({e}). Is `foreman serve` running?", file=sys.stderr)
        return 1

    if not args.wait:
        print(job_id)
        return 0

    # poll to completion
    while True:
        time.sleep(0.5)
        j = httpx.get(f"{_base()}/jobs/{job_id}", timeout=10.0).json()
        if j["status"] in ("done", "error"):
            break
    if j["status"] == "error":
        print(f"[error] {j.get('error')}", file=sys.stderr)
        return 1
    if args.show_thinking and j.get("thinking"):
        print("--- thinking ---", file=sys.stderr)
        print(j["thinking"], file=sys.stderr)
        print("--- answer ---", file=sys.stderr)
    print(j.get("answer", ""))
    tps = j.get("tokens_per_sec")
    print(f"[#{job_id} · {tps:.1f} tok/s · {j.get('eval_count')} tokens]" if tps else f"[#{job_id}]",
          file=sys.stderr)
    return 0


def cmd_tail(args: argparse.Namespace) -> int:
    import httpx
    try:
        with httpx.stream("GET", f"{_base()}/events", timeout=None) as r:
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    ev = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
                t = ev.get("type")
                if t == "job_start":
                    print(f"▶  #{ev['id']} {ev['job_type']} [{ev['model']}] — {ev.get('preview','')[:60]}")
                elif t == "token":
                    rt = ev.get("rolling_tps")
                    print(f"   {ev['phase']:<9} {ev['tokens']:>4} tok  {('%.1f'%rt) if rt else '…':>6} tok/s", end="\r")
                elif t == "job_done":
                    if ev.get("status") == "done":
                        print(f"\n✔  #{ev['id']} done — {ev.get('tokens_per_sec') or 0:.1f} tok/s, {ev.get('eval_count')} tokens")
                    else:
                        print(f"\n✗  #{ev['id']} error — {ev.get('error')}")
    except KeyboardInterrupt:
        return 0
    except httpx.HTTPError as e:
        print(f"could not reach foreman at {_base()} ({e})", file=sys.stderr)
        return 1
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    import httpx
    try:
        s = httpx.get(f"{_base()}/stats", timeout=10.0).json()
    except httpx.HTTPError as e:
        print(f"could not reach foreman at {_base()} ({e})", file=sys.stderr)
        return 1
    print(f"total {s.get('total')} · done {s.get('done')} · error {s.get('errored')} · "
          f"queued {s.get('queued')} · running {s.get('running')}")
    avg = s.get("avg_tps"); mx = s.get("max_tps")
    print(f"avg {avg:.1f} tok/s · peak {mx:.1f} tok/s · {s.get('total_tokens') or 0} tokens generated"
          if avg else "no completed jobs yet")
    for row in s.get("by_type", []):
        print(f"  {row['type']:<12} n={row['n']:<4} avg={ (row['avg_tps'] or 0):.1f} tok/s")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="foreman", description="Local job runner + telemetry dashboard for Ollama.")
    sub = p.add_subparsers(dest="cmd")

    sp = sub.add_parser("serve", help="run the dashboard + worker (default)")
    sp.add_argument("--host", default=None)
    sp.add_argument("--port", type=int, default=None)
    sp.set_defaults(func=cmd_serve)

    su = sub.add_parser("submit", help="enqueue a job")
    su.add_argument("text", nargs="?", help="job text (or pipe via stdin)")
    su.add_argument("--type", default="prompt", choices=["prompt", "classify", "summarize"])
    su.add_argument("--labels", help="classify: comma-separated labels")
    su.add_argument("--instruction", help="classify: how to decide")
    su.add_argument("--sentences", type=int, help="summarize: max sentences")
    su.add_argument("--model", default=None)
    su.add_argument("--think", choices=["on", "off", "auto"], default="auto")
    su.add_argument("--wait", action="store_true", help="block until done and print the answer")
    su.add_argument("--show-thinking", action="store_true", help="with --wait, also print reasoning (to stderr)")
    su.set_defaults(func=cmd_submit)

    st = sub.add_parser("tail", help="stream live events")
    st.set_defaults(func=cmd_tail)

    ss = sub.add_parser("stats", help="show aggregate throughput")
    ss.set_defaults(func=cmd_stats)

    raw = argv if argv is not None else sys.argv[1:]
    if not raw:
        raw = ["serve"]  # bare `foreman` → serve
    args = p.parse_args(raw)
    if not getattr(args, "func", None):
        p.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
