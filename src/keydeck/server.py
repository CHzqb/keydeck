"""KeyDeck proxy server.

A local HTTP server that speaks the Anthropic Messages API (/v1/messages)
and the OpenAI Chat Completions API (/v1/chat/completions), and forwards to
any configured upstream (OpenAI-compatible or Anthropic-compatible),
translating formats in both directions — including SSE streaming.

Model routing: "<provider>::<model>" selects the upstream provider;
a bare model name uses the configured default provider.

Standard library only (urllib + http.server). Built for local use; bind to
127.0.0.1 by default. Not intended as a public-facing server.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

from . import __version__
from .config import Config
from .schemas import (
    anthropic_to_openai,
    make_anthropic_headers,
    normalize_anthropic_base,
    normalize_openai_base,
    openai_to_anthropic_response,
)
from .streaming import (
    AnthropicStreamTranslator,
    OpenAIStreamTranslator,
    parse_anthropic_frame,
    parse_openai_sse_line,
    sse_format,
)


class UpstreamError(Exception):
    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body
        super().__init__(f"upstream {status}: {body[:400]}")


def _upstream_request(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float = 600.0):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={**headers, "content-type": "application/json"}, method="POST")
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise UpstreamError(e.code, body) from None


def _list_upstream_models(base_url: str, api_key: str) -> list:
    url = normalize_openai_base(base_url) + "/models"
    req = urllib.request.Request(url, headers={"authorization": f"Bearer {api_key}"} if api_key else {})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [m.get("id") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]


class RelayHandler(BaseHTTPRequestHandler):
    server_version = f"KeyDeck/{__version__}"
    config: Config = None  # injected via factory
    started_at: float = time.time()

    # ------------------------------------------------------------------
    def log_message(self, fmt: str, *args) -> None:  # quieter default logging
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            return json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            return {}

    def _provider_for(self, model: str) -> Tuple[str, str, Dict[str, Any]]:
        provider, resolved = self.config.split_model(model)
        prov = self.config.resolve_provider(provider)
        return provider, resolved, prov

    # ------------------------------------------------------------------
    # routes
    # ------------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path in ("/", "/health"):
            self._send_json(200, {
                "name": "keydeck",
                "version": __version__,
                "status": "ok",
                "uptime_s": round(time.time() - self.started_at),
                "providers": sorted(self.config.providers),
                "default_provider": self.config.default_provider_name,
            })
        elif path == "/v1/models":
            try:
                names = []
                for pname in sorted(self.config.providers):
                    try:
                        prov = self.config.resolve_provider(pname)
                        if prov["type"] == "openai":
                            for m in _list_upstream_models(prov["base_url"], prov.get("api_key", "")):
                                names.append({"id": f"{pname}::{m}", "object": "model", "owned_by": pname})
                        else:
                            if m := prov.get("model"):
                                names.append({"id": f"{pname}::{m}", "object": "model", "owned_by": pname})
                    except Exception:
                        if m := self.config.resolve_provider(pname).get("model"):
                            names.append({"id": f"{pname}::{m}", "object": "model", "owned_by": pname, "status": "upstream_unreachable"})
                self._send_json(200, {"object": "list", "data": names})
            except Exception as e:  # pragma: no cover
                self._send_json(500, {"error": {"type": "internal_error", "message": str(e)}})
        else:
            self._send_json(404, {"error": {"type": "not_found_error", "message": f"unknown path {path}"}})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        body = self._read_body()
        try:
            if path == "/v1/messages" or path == "/v1/messages/count_tokens":
                self._handle_anthropic(body, count_only=path.endswith("count_tokens"))
            elif path == "/v1/chat/completions":
                self._handle_openai_in(body)
            else:
                self._send_json(404, {"error": {"type": "not_found_error", "message": f"unknown path {path}"}})
        except UpstreamError as e:
            self._send_json(e.status if e.status != 404 else 502,
                            {"type": "error", "error": {"type": "upstream_error", "message": e.body[:2000]}})
        except Exception as e:  # pragma: no cover
            self._send_json(500, {"type": "error", "error": {"type": "internal_error", "message": f"{type(e).__name__}: {e}"}})

    # ------------------------------------------------------------------
    # /v1/messages  (Anthropic client -> any upstream)
    # ------------------------------------------------------------------
    def _handle_anthropic(self, body: Dict[str, Any], count_only: bool = False) -> None:
        if count_only:
            approx = sum(len(json.dumps(m, ensure_ascii=False)) for m in body.get("messages", [])) // 3
            self._send_json(200, {"count": int(approx)})
            return

        provider, model, prov = self._provider_for(body.get("model", ""))
        body = {**body, "model": model}

        if prov["type"] == "anthropic":
            self._anthropic_to_anthropic(body, prov)
        else:
            ob = anthropic_to_openai(body)
            ob["model"] = model or prov.get("model", "default")
            if ob.get("stream"):
                self._openai_stream_to_anthropic(ob, prov, f"{provider}::{model}" if provider else model)
            else:
                resp = self._request_openai(ob, prov)
                out = openai_to_anthropic_response(resp, body.get("model", model))
                self._send_json(200, out)

    def _anthropic_to_anthropic(self, body: Dict[str, Any], prov: Dict[str, Any]) -> None:
        url = normalize_anthropic_base(prov["base_url"]) + "/messages"
        headers = make_anthropic_headers(prov.get("api_key", ""), prov.get("anthropic_version", "2023-06-01"))
        streaming = bool(body.get("stream"))
        resp = _upstream_request(url, headers, body)
        if not streaming:
            data = json.loads(resp.read().decode("utf-8"))
            self._send_json(200, data)
            return
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.end_headers()
        self._pump_lines(resp)

    # ------------------------------------------------------------------
    # /v1/chat/completions  (OpenAI client -> any upstream)
    # ------------------------------------------------------------------
    def _handle_openai_in(self, body: Dict[str, Any]) -> None:
        provider, model, prov = self._provider_for(body.get("model", ""))
        if prov["type"] == "openai":
            ob = {**body, "model": model or prov.get("model", "default")}
            if ob.get("stream"):
                resp = self._request_openai_stream(ob, prov)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("cache-control", "no-cache")
                self.end_headers()
                self._pump_lines(resp)
            else:
                self._send_json(200, self._request_openai(ob, prov))
        else:
            # translate OpenAI request -> Anthropic upstream, back-convert response
            ab = self._openai_body_to_anthropic(body, model)
            url = normalize_anthropic_base(prov["base_url"]) + "/messages"
            headers = make_anthropic_headers(prov.get("api_key", ""))
            if body.get("stream"):
                resp = _upstream_request(url, headers, ab)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                self._anthropic_stream_to_openai(resp, f"{provider}::{model}" if provider else model)
            else:
                raw = _upstream_request(url, headers, ab).read()
                anth = json.loads(raw.decode("utf-8"))
                self._send_json(200, self._anthropic_resp_to_openai(anth, f"{provider}::{model}"))

    def _openai_body_to_anthropic(self, body: Dict[str, Any], model: str) -> Dict[str, Any]:
        messages = body.get("messages", [])
        system = "\n".join(m.get("content", "") for m in messages if m.get("role") == "system")
        out: Dict[str, Any] = {
            "model": model,
            "max_tokens": body.get("max_tokens") or 4096,
            "messages": [m for m in messages if m.get("role") != "system"],
            "stream": bool(body.get("stream")),
        }
        if system:
            out["system"] = system
        if "temperature" in body:
            out["temperature"] = body["temperature"]
        if body.get("stop"):
            out["stop_sequences"] = body["stop"] if isinstance(body["stop"], list) else [body["stop"]]
        return out

    def _anthropic_resp_to_openai(self, anth: Dict[str, Any], model: str) -> Dict[str, Any]:
        text = "".join(b.get("text", "") for b in anth.get("content", []) if b.get("type") == "text")
        usage = anth.get("usage", {})
        return {
            "id": anth.get("id", "chatcmpl-relay"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop" if anth.get("stop_reason") == "end_turn" else anth.get("stop_reason"),
            }],
            "usage": {"prompt_tokens": usage.get("input_tokens", 0), "completion_tokens": usage.get("output_tokens", 0)},
        }

    # ------------------------------------------------------------------
    # openai upstream helpers
    # ------------------------------------------------------------------
    def _openai_headers(self, prov: Dict[str, Any]) -> Dict[str, str]:
        h = {}
        if key := prov.get("api_key"):
            h["authorization"] = f"Bearer {key}"
        return h

    def _request_openai(self, payload: Dict[str, Any], prov: Dict[str, Any]) -> Dict[str, Any]:
        url = normalize_openai_base(prov["base_url"]) + "/chat/completions"
        resp = _upstream_request(url, self._openai_headers(prov), payload)
        return json.loads(resp.read().decode("utf-8"))

    def _request_openai_stream(self, payload: Dict[str, Any], prov: Dict[str, Any]):
        url = normalize_openai_base(prov["base_url"]) + "/chat/completions"
        payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
        return _upstream_request(url, self._openai_headers(prov), payload)

    def _openai_stream_to_anthropic(self, payload: Dict[str, Any], prov: Dict[str, Any], model_label: str) -> None:
        resp = self._request_openai_stream(payload, prov)
        t = AnthropicStreamTranslator(model_label)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.end_headers()
        for event, data in t.start_events():
            self.wfile.write(sse_format(event, data))
        self.wfile.flush()
        try:
            for raw in resp:
                line = raw.decode("utf-8", "replace")
                chunk = parse_openai_sse_line(line)
                if chunk is None:
                    continue
                if chunk.get("__done__"):
                    break
                for event, data in t.push(chunk):
                    self.wfile.write(sse_format(event, data))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return
        finally:
            try:
                for event, data in t.finalize():
                    self.wfile.write(sse_format(event, data))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _pump_lines(self, resp) -> None:
        """Relay upstream SSE bytes line-by-line until close."""
        try:
            for raw in resp:
                self.wfile.write(raw)
                if raw.endswith(b"\n\n") or b"[DONE]" in raw:
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _anthropic_stream_to_openai(self, resp, model_label: str) -> None:
        """Translate an Anthropic SSE stream into OpenAI chat.completion.chunk SSE."""
        t = OpenAIStreamTranslator(model_label)
        frame: list = []
        try:
            for raw in resp:
                line = raw.decode("utf-8", "replace")
                if line.strip():
                    frame.append(line)
                    continue
                if frame:
                    parsed = parse_anthropic_frame("".join(frame))
                    frame = []
                    if parsed is None:
                        continue
                    event, data = parsed
                    for kind, chunk in t.push(event, data):
                        if kind == "chunk":
                            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
                        else:
                            self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return


def make_server(config: Config, verbose: bool = False) -> ThreadingHTTPServer:
    handler = type("BoundRelayHandler", (RelayHandler,), {"config": config})
    httpd = ThreadingHTTPServer((config.host, config.port), handler)
    httpd.verbose = verbose
    return httpd


def serve(config: Config, verbose: bool = False) -> None:
    httpd = make_server(config, verbose)
    print(f"⚡ KeyDeck {__version__} listening on http://{config.host}:{config.port}")
    print(f"   providers: {', '.join(sorted(config.providers))}  (default: {config.default_provider_name})")
    print(f"   Claude Code ->  set ANTHROPIC_BASE_URL=http://{config.host}:{config.port}  ANTHROPIC_API_KEY=keydeck")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye.")
