"""Message/format translation between the Anthropic Messages API and
OpenAI Chat Completions API. Pure functions, no I/O — everything here is
unit-testable offline.

Supported subset (v0.1): system prompts, multi-turn text messages,
tool definitions, tool_use / tool_result blocks, temperature, max_tokens,
stop sequences. Streaming deltas for text and tool-call argument fragments.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple


# --------------------------------------------------------------------------
# Anthropic -> OpenAI
# --------------------------------------------------------------------------

def anthropic_to_openai(body: Dict[str, Any]) -> Dict[str, Any]:
    """Translate a /v1/messages request body to chat/completions."""
    messages: List[Dict[str, Any]] = []

    system = body.get("system")
    if system:
        if isinstance(system, list):
            system = "\n\n".join(b.get("text", "") for b in system if b.get("type") == "text")
        messages.append({"role": "system", "content": str(system)})

    for msg in body.get("messages", []):
        messages.extend(_convert_message(msg))

    out: Dict[str, Any] = {
        "model": body.get("model", "default"),
        "messages": messages,
        "stream": bool(body.get("stream", False)),
    }

    if "max_tokens" in body:
        out["max_tokens"] = body["max_tokens"]
    if "temperature" in body:
        out["temperature"] = body["temperature"]
    if "top_p" in body:
        out["top_p"] = body["top_p"]
    if body.get("stop_sequences"):
        out["stop"] = body["stop_sequences"]
    if body.get("tools"):
        out["tools"] = [_convert_tool(t) for t in body["tools"]]
        tc = body.get("tool_choice")
        out["tool_choice"] = _convert_tool_choice(tc) if tc else "auto"
        if out["tool_choice"] is None:
            out.pop("tool_choice")
    return out


def _convert_tool(tool: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
        },
    }


def _convert_tool_choice(tc: Any) -> Optional[str]:
    if isinstance(tc, dict):
        t = tc.get("type")
        if t == "auto" or t is None:
            return "auto"
        if t == "any":
            return "required"
        if t == "none":
            return "none"
        if t == "tool":
            return {"type": "function", "function": {"name": tc.get("name")}}
    return "auto"


def _convert_message(msg: Dict[str, Any]) -> List[Dict[str, Any]]:
    role = msg.get("role", "user")
    content = msg.get("content")

    # plain string content
    if isinstance(content, str):
        return [{"role": "assistant" if role == "assistant" else role, "content": content}]

    blocks = content or []
    out: List[Dict[str, Any]] = []

    if role == "user":
        text_parts: List[str] = []
        tool_results: List[Dict[str, Any]] = []
        for b in blocks:
            btype = b.get("type")
            if btype == "text":
                text_parts.append(b.get("text", ""))
            elif btype == "tool_result":
                tool_results.append(b)
            # images etc. are skipped in v0.1
        for tr in tool_results:
            out.append({
                "role": "tool",
                "tool_call_id": tr.get("tool_use_id", ""),
                "content": _tool_result_text(tr),
            })
        if text_parts:
            out.append({"role": "user", "content": "\n".join(text_parts)})
        return out

    # assistant turn: may interleave text and tool_use blocks
    text_parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
    tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
    m: Dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts) or None}
    if tool_uses:
        m["tool_calls"] = [
            {
                "id": tu.get("id", f"call_{i}"),
                "type": "function",
                "function": {
                    "name": tu.get("name", ""),
                    "arguments": json.dumps(tu.get("input", {}), ensure_ascii=False),
                },
            }
            for i, tu in enumerate(tool_uses)
        ]
        if not m["content"]:
            m["content"] = None
    out.append(m)
    return out


def _tool_result_text(tr: Dict[str, Any]) -> str:
    c = tr.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return json.dumps(c, ensure_ascii=False) if c is not None else ""


# --------------------------------------------------------------------------
# OpenAI -> Anthropic (non-streaming response)
# --------------------------------------------------------------------------

def openai_to_anthropic_response(openai_resp: Dict[str, Any], model: str) -> Dict[str, Any]:
    choice = (openai_resp.get("choices") or [{}])[0]
    msg = choice.get("message", {}) or {}
    content: List[Dict[str, Any]] = []

    text = msg.get("content")
    if text:
        content.append({"type": "text", "text": text})
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        content.append({
            "type": "tool_use",
            "id": tc.get("id") or f"call_{len(content)}",
            "name": fn.get("name", ""),
            "input": _safe_json(fn.get("arguments") or "{}"),
        })

    usage = _convert_usage(openai_resp.get("usage"))
    stop_reason = _map_finish_reason(choice.get("finish_reason"))
    return {
        "id": "msg_relay_" + str(openai_resp.get("id", "0")).replace("chatcmpl-", ""),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": usage[0], "output_tokens": usage[1]},
    }


def _safe_json(s: str) -> Any:
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return {"_raw": s}


def _convert_usage(u: Optional[Dict[str, Any]]) -> Tuple[int, int]:
    if not u:
        return (0, 0)
    return (int(u.get("prompt_tokens", 0) or 0), int(u.get("completion_tokens", 0) or 0))


def _map_finish_reason(fr: Optional[str]) -> str:
    return {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "function_call": "tool_use",
        "content_filter": "end_turn",
    }.get(fr or "", "end_turn")


# --------------------------------------------------------------------------
# Anthropic -> OpenAI (for passthrough to anthropic-type upstreams)
# --------------------------------------------------------------------------

def make_anthropic_headers(api_key: str, version: str = "2023-06-01") -> Dict[str, str]:
    return {
        "content-type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": version,
    }


def normalize_openai_base(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    return base


def normalize_anthropic_base(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/messages"):
        base = base[: -len("/messages")]
    if not base.endswith("/v1"):
        base = base + "/v1"
    return base
