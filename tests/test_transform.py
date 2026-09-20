"""Offline unit tests for the translation layer (no network needed).

Run:  python -m pytest tests/  (or  python tests/test_transform.py)
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from keydeck.schemas import (  # noqa: E402
    anthropic_to_openai,
    openai_to_anthropic_response,
)
from keydeck.streaming import (  # noqa: E402
    AnthropicStreamTranslator,
    parse_openai_sse_line,
)

failures = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ✓ {name}")
    else:
        print(f"  ✗ {name}  {detail}")
        failures.append(name)


def test_basic_text():
    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "system": "You are helpful.",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": [{"type": "text", "text": "again"}]},
        ],
    }
    ob = anthropic_to_openai(body)
    check("system mapped", ob["messages"][0]["role"] == "system")
    check("roles preserved", [m["role"] for m in ob["messages"][1:]] == ["user", "assistant", "user"])
    check("block content flattened", ob["messages"][-1]["content"] == "again")
    check("max_tokens kept", ob["max_tokens"] == 1024)


def test_tools():
    body = {
        "model": "m", "max_tokens": 100,
        "tools": [{"name": "get_weather", "description": "d", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        "messages": [
            {"role": "user", "content": "weather in SF?"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "checking"},
                {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"city": "SF"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": "sunny 25C"},
            ]},
        ],
    }
    ob = anthropic_to_openai(body)
    check("tools converted", ob["tools"][0]["function"]["name"] == "get_weather")
    assistant = [m for m in ob["messages"] if m["role"] == "assistant"][0]
    check("tool_calls converted", assistant["tool_calls"][0]["function"]["name"] == "get_weather")
    check("tool args json-encoded", json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"city": "SF"})
    tool_msg = [m for m in ob["messages"] if m["role"] == "tool"][0]
    check("tool_result converted", tool_msg["content"] == "sunny 25C" and tool_msg["tool_call_id"] == "tu_1")


def test_response_back():
    resp = {
        "id": "chatcmpl-abc",
        "choices": [{"message": {"role": "assistant", "content": "hi there", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "exec", "arguments": '{"cmd":"ls"}'}}
        ]}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    a = openai_to_anthropic_response(resp, "glm-4.5")
    check("text block", a["content"][0] == {"type": "text", "text": "hi there"})
    check("tool_use block", a["content"][1]["name"] == "exec" and a["content"][1]["input"] == {"cmd": "ls"})
    check("stop_reason mapped", a["stop_reason"] == "tool_use")
    check("usage mapped", a["usage"] == {"input_tokens": 10, "output_tokens": 5})


def test_stream():
    t = AnthropicStreamTranslator("ollama::qwen3")
    events = t.start_events()
    check("message_start first", events[0][0] == "message_start")
    all_events = []
    chunks = [
        {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "lo"}, "finish_reason": None}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "exec", "arguments": ""}}]}, "finish_reason": None}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"a":1}'}}]}, "finish_reason": "tool_calls"}]},
    ]
    for c in chunks:
        all_events.extend(t.push(c))
    all_events.extend(t.finalize())
    kinds = [e[0] for e in all_events]
    check("text deltas streamed", sum(1 for k, d in all_events if k == "content_block_delta" and d["delta"].get("text")) == 2)
    check("block order: text before tool", kinds.index("content_block_start") < [i for i, e in enumerate(all_events) if e[0] == "content_block_start"][1])
    check("tool block started", any(e[0] == "content_block_start" and e[1]["content_block"]["type"] == "tool_use" for e in all_events))
    check("tool input json deltas", any(e[0] == "content_block_delta" and e[1]["delta"].get("type") == "input_json_delta" for e in all_events))
    check("message_stop last", kinds[-1] == "message_stop")
    stop = [d for k, d in all_events if k == "message_delta"][0]
    check("stop_reason tool_use at end", stop["delta"]["stop_reason"] == "tool_use")


def test_stream_text_to_tool_block_stop():
    """Regression (v0.1.1): text block must be closed before tool block opens.
    Anthropic protocol requires content_block_stop before the next block starts."""
    t = AnthropicStreamTranslator("m")
    t.start_events()
    events = []
    events.extend(t.push({"choices": [{"delta": {"content": "thinking..."}}]}))
    events.extend(t.push({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "f", "arguments": "{}"}}]}}]}))
    events.extend(t.finalize())
    kinds = [e[0] for e in events]
    idx_text_stop = kinds.index("content_block_stop")
    idx_tool_start = next(i for i, e in enumerate(events)
                          if e[0] == "content_block_start" and e[1]["content_block"]["type"] == "tool_use")
    check("text block closed before tool block", idx_text_stop < idx_tool_start,
          f"text stop at {idx_text_stop}, tool start at {idx_tool_start}")
    # exactly one content_block_stop per opened block
    check("one stop per block", kinds.count("content_block_stop") == 2)  # text + tool


def test_openai_stream_reverse_translation():
    """Regression (v0.1.1): Anthropic upstream -> OpenAI client streaming works."""
    from keydeck.streaming import OpenAIStreamTranslator, parse_anthropic_frame  # type: ignore
    t = OpenAIStreamTranslator("anthropic::claude")
    frames = [
        'event: message_start\ndata: {"type":"message_start","message":{}}\n\n',
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}\n\n',
        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n',
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]
    chunks = []
    for f in frames:
        ev, data = parse_anthropic_frame(f)
        chunks.extend(t.push(ev, data))
    kinds = [k for k, _ in chunks]
    check("reverse: role delta first", kinds[0] == "chunk")
    role = chunks[0][1]["choices"][0]["delta"]["role"] == "assistant"
    check("reverse: role assistant", role)
    text = [c for k, c in chunks if k == "chunk" and c["choices"][0]["delta"].get("content")]
    check("reverse: text delta present", text and text[0]["choices"][0]["delta"]["content"] == "Hi")
    check("reverse: finish stop", kinds[-1] == "done")
    last = [c for k, c in chunks if k == "chunk"][-1]
    check("reverse: finish_reason stop", last["choices"][0]["finish_reason"] == "stop")


def test_sse_parse():
    check("data line parsed", parse_openai_sse_line('data: {"x": 1}') == {"x": 1})
    check("done detected", parse_openai_sse_line("data: [DONE]") == {"__done__": True})
    check("empty ignored", parse_openai_sse_line("") is None)
    check("comment ignored", parse_openai_sse_line(": keepalive") is None)


def test_config():
    os.environ["KEYDECK_BASE_URL"] = "http://127.0.0.1:9999/v1"
    os.environ["KEYDECK_MODEL"] = "test-model"
    from keydeck.config import load_config
    cfg = load_config()
    prov, model = cfg.split_model("ollama::deepseek-r1")
    check("provider prefix routed", prov == "ollama" and model == "deepseek-r1")
    prov, model = cfg.split_model("plain")
    check("bare model default provider", prov == cfg.default_provider_name and model == "plain")
    p = cfg.resolve_provider("local")
    check("env override applied", p["base_url"] == "http://127.0.0.1:9999/v1" and p["model"] == "test-model")


if __name__ == "__main__":
    for fn in [test_basic_text, test_tools, test_response_back, test_stream,
               test_stream_text_to_tool_block_stop, test_openai_stream_reverse_translation,
               test_sse_parse, test_config]:
        print(fn.__name__)
        fn()
    print("\n" + ("ALL PASS" if not failures else f"FAILED: {failures}"))
    sys.exit(1 if failures else 0)
