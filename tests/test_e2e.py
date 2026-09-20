"""End-to-end test: fake OpenAI upstream -> KeyDeck relay -> Anthropic client.

Starts a mock OpenAI-compatible server (non-stream + SSE stream + tool call),
points KeyDeck at it, and validates both response paths. No network.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

UP_PORT = 19111
RELAY_PORT = 19112


class MockOpenAI(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        model = body.get("model", "")
        if body.get("stream"):
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"content": "Hello "}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "world"}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
            ]
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        elif model == "toolmodel":
            resp = {"id": "c1", "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_9", "type": "function", "function": {"name": "exec", "arguments": '{"command":"ls"}'}}
            ]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 5, "completion_tokens": 9}}
            data = json.dumps(resp).encode()
            self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers()
            self.wfile.write(data)
        else:
            # echo back received messages so client-side conversion can be asserted
            resp = {"id": "c0", "choices": [{"message": {"role": "assistant", "content": "echo:" + json.dumps(body["messages"][-1])}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
            data = json.dumps(resp).encode()
            self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers()
            self.wfile.write(data)


def post(path, payload):
    req = urllib.request.Request(f"http://127.0.0.1:{RELAY_PORT}{path}",
                                 data=json.dumps(payload).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode()


fails = []
def check(name, cond, detail=""):
    print(f"  {'✓' if cond else '✗'} {name}" + ("" if cond else f"  {detail}"))
    if not cond: fails.append(name)


httpd = ThreadingHTTPServer(("127.0.0.1", UP_PORT), MockOpenAI)
threading.Thread(target=httpd.serve_forever, daemon=True).start()

os.environ["KEYDECK_BASE_URL"] = f"http://127.0.0.1:{UP_PORT}/v1"
os.environ["KEYDECK_MODEL"] = "mock-model"
os.environ["KEYDECK_PORT"] = str(RELAY_PORT)

env = dict(os.environ)
env["PYTHONPATH"] = os.path.join(os.path.dirname(__file__), "..", "src")
relay = subprocess.Popen([sys.executable, "-m", "keydeck", "serve"], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
for _ in range(50):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{RELAY_PORT}/health", timeout=1)
        break
    except Exception:
        time.sleep(0.2)
else:
    print("relay did not start:", relay.stderr.read().decode()[:2000]); sys.exit(1)

try:
    # 1. non-stream anthropic -> openai
    out = json.loads(post("/v1/messages", {
        "model": "mock-model", "max_tokens": 50,
        "messages": [{"role": "user", "content": "ping"}],
    }))
    check("nonstream: role/content shape", out["role"] == "assistant" and out["content"][0]["type"] == "text")
    check("nonstream: echoed user message", "ping" in out["content"][0]["text"], out["content"][0]["text"])
    check("nonstream: stop_reason", out["stop_reason"] == "end_turn")

    # 2. stream anthropic <- openai SSE
    req = urllib.request.Request(f"http://127.0.0.1:{RELAY_PORT}/v1/messages", data=json.dumps({
        "model": "mock-model", "max_tokens": 50, "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
    }).encode(), headers={"content-type": "application/json"})
    raw = urllib.request.urlopen(req, timeout=20).read().decode()
    check("stream: message_start", "event: message_start" in raw)
    check("stream: text deltas joined", "Hello " in raw and "world" in raw)
    check("stream: content_block_stop", "event: content_block_stop" in raw)
    check("stream: message_delta with end_turn", '"stop_reason": "end_turn"' in raw)
    check("stream: message_stop", "event: message_stop" in raw)
    # ordering sanity: message_start before deltas before message_stop
    check("stream: event order", raw.index("message_start") < raw.index("text_delta") < raw.index("message_stop"))

    # 3. tool call passthrough (openai tool_calls -> anthropic tool_use block)
    out = json.loads(post("/v1/messages", {
        "model": "toolmodel", "max_tokens": 50,
        "messages": [{"role": "user", "content": "list files"}],
        "tools": [{"name": "exec", "input_schema": {"type": "object"}}],
    }))
    tool = [b for b in out["content"] if b["type"] == "tool_use"]
    check("tools: tool_use block returned", len(tool) == 1 and tool[0]["name"] == "exec")
    check("tools: input parsed", tool and tool[0]["input"] == {"command": "ls"})
    check("tools: stop_reason tool_use", out["stop_reason"] == "tool_use")

    # 4. openai chat/completions in -> openai upstream (passthrough)
    out = json.loads(post("/v1/chat/completions", {
        "model": "mock-model", "messages": [{"role": "user", "content": "pong"}],
    }))
    check("openai passthrough works", "pong" in out["choices"][0]["message"]["content"])

    # 5. provider::model prefix on the openai endpoint
    out = json.loads(post("/v1/chat/completions", {
        "model": "local::mock-model", "messages": [{"role": "user", "content": "routed"}],
    }))
    check("provider prefix routing", "routed" in out["choices"][0]["message"]["content"])

    # 6. /v1/models aggregation
    out = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{RELAY_PORT}/v1/models", timeout=5).read().decode())
    check("models list non-empty", len(out["data"]) >= 1)

    print("\n" + ("E2E ALL PASS" if not fails else f"E2E FAILED: {fails}"))
finally:
    relay.terminate()

sys.exit(1 if fails else 0)
