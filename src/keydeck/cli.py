"""KeyDeck command-line interface.

Commands:
  keydeck serve                  run the local relay (foreground)
  keydeck init [--force]         write an example keydeck.toml
  keydeck launch <agent> [-m MODEL] [-- agent-args]
                                   start a coding agent wired to the relay, no login
  keydeck ask <providers> <prompt>
                                   send the same prompt to several models and compare
  keydeck status                 show config + health
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__
from .agents import AGENTS, build_env, find_agent
from .config import Config, ConfigError, load_config, write_example_config


def _relay_url(config: Config) -> str:
    return f"http://{config.host}:{config.port}"


# ---------------------------------------------------------------- serve
def cmd_serve(args, config: Config) -> int:
    from .server import serve
    if args.port:
        config.data.setdefault("proxy", {})["port"] = args.port
    serve(config, verbose=args.verbose)
    return 0


# ---------------------------------------------------------------- init
def cmd_init(args, config: Config) -> int:
    path = Path(args.path)
    try:
        write_example_config(path, overwrite=args.force)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote example config -> {path}")
    print("edit it to add providers (Ollama / LM Studio / vLLM / any OpenAI-compatible endpoint), then: keydeck serve")
    return 0


# ---------------------------------------------------------------- launch
def cmd_launch(args, config: Config) -> int:
    try:
        spec = find_agent(args.agent)
    except (KeyError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    model = args.model or config._default_model()
    if "::" not in model:
        model = f"{config.default_provider_name}::{model}"

    base = _relay_url(config)
    if not _health_ok(base):
        print("relay is not running — starting it in the background...", file=sys.stderr)
        proc = subprocess.Popen(
            [sys.executable, "-m", "keydeck", "serve"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for _ in range(30):
            if _health_ok(base):
                break
            time.sleep(0.2)
        else:
            print("error: relay failed to start (see `keydeck serve` output)", file=sys.stderr)
            proc.terminate()
            return 1

    env = build_env(spec, base, model)
    print(f"▶ {spec.display}  model={model}  relay={base}")
    if spec.notes:
        print(f"  note: {spec.notes}")
    cmd = [spec.binary] + spec.extra_args + (args.agent_args or [])
    if spec.name in ("aider",):
        cmd = [spec.binary, "--openai-api-base", f"{base}/v1"] + (args.agent_args or [])
    try:
        return subprocess.call(cmd, env=env)
    except KeyboardInterrupt:
        return 130


# ---------------------------------------------------------------- ask
def cmd_ask(args, config: Config) -> int:
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    prompt = args.prompt
    base = _relay_url(config)
    if not _health_ok(base):
        print("error: relay not running. start it with `keydeck serve` (or run launch first).", file=sys.stderr)
        return 1

    results = {}
    lock = threading.Lock()

    def worker(pmodel: str):
        body = {
            "model": pmodel,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
        }
        started = time.time()
        try:
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"content-type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read().decode())
            text = data["choices"][0]["message"]["content"] or ""
            elapsed = time.time() - started
            with lock:
                results[pmodel] = (text, elapsed, None)
                print(f"  ✓ {pmodel}  ({elapsed:.1f}s)", file=sys.stderr)
        except Exception as e:
            with lock:
                results[pmodel] = ("", 0.0, str(e))
                print(f"  ✗ {pmodel}  {e}", file=sys.stderr)

    threads = [threading.Thread(target=worker, args=(pm,)) for pm in providers]
    print(f"asking {len(providers)} model(s)…", file=sys.stderr)
    [t.start() for t in threads]
    [t.join() for t in threads]

    for pm in providers:
        text, elapsed, err = results.get(pm, ("", 0, "no result"))
        bar = "=" * 72
        print(f"\n{bar}\n### {pm}" + (f"   ({elapsed:.1f}s)" if elapsed else ""))
        if err:
            print(f"[error] {err}")
        else:
            print(text)
    return 0


# ---------------------------------------------------------------- status
def cmd_status(args, config: Config) -> int:
    src = config.source or "(built-in defaults + env)"
    print(f"KeyDeck {__version__}")
    print(f"config:      {src}")
    print(f"relay:       {_relay_url(config)}")
    print(f"default:     provider={config.default_provider_name}")
    for name in sorted(config.providers):
        p = config.resolve_provider(name)
        key = "key:" + ("set" if p.get("api_key") else "none") if p["type"] == "openai" else "key:***"
        print(f"  - {name:<14} {p['type']:<9} {p.get('base_url','?')}  model={p.get('model','-')}  {key if p.get('api_key') else 'key:<none>'}")
    alive = _health_ok(_relay_url(config))
    print(f"relay alive: {'yes' if alive else 'no (start with `keydeck serve`)'}")
    print("agents:      " + ", ".join(sorted(set(a.display for a in AGENTS.values()))))
    return 0


def _health_ok(base: str) -> bool:
    try:
        with urllib.request.urlopen(base + "/health", timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="keydeck", description="Zero-login multi-agent gateway for AI coding agents")
    ap.add_argument("--version", action="version", version=f"keydeck {__version__}")
    ap.add_argument("-c", "--config", help="path to keydeck.toml")
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="run the local relay server")
    s.add_argument("--port", type=int)
    s.add_argument("--verbose", action="store_true")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("init", help="write an example keydeck.toml")
    s.add_argument("--path", default="keydeck.toml")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("launch", help="start a coding agent pointed at the relay (no login)")
    s.add_argument("agent", help=f"one of: {', '.join(sorted(AGENTS))}")
    s.add_argument("-m", "--model", help="'provider::model' (default: configured provider + model)")
    s.add_argument("agent_args", nargs=argparse.REMAINDER, help="extra args passed through to the agent CLI")
    s.set_defaults(func=cmd_launch)

    s = sub.add_parser("ask", help="compare answers from multiple provider::model pairs")
    s.add_argument("providers", help="comma-separated, e.g. 'ollama::qwen3:8b,deepseek::deepseek-chat'")
    s.add_argument("prompt", help="prompt text (quote it)")
    s.add_argument("--max-tokens", type=int, default=2048)
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("status", help="show providers and relay health")
    s.set_defaults(func=cmd_status)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    return args.func(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
