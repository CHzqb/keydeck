"""Streaming translation: OpenAI SSE chunks -> Anthropic SSE events.

The Anthropic streaming protocol is event-based:

    event: message_start / content_block_start / content_block_delta /
           content_block_stop / message_delta / message_stop

This translator consumes parsed OpenAI chat-completion chunks (dicts) and
emits the corresponding Anthropic events, buffering tool-call argument
fragments until the stream ends (Anthropic requires complete JSON input).
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, Generator, List, Optional, Tuple


class AnthropicStreamTranslator:
    def __init__(self, model: str):
        self.model = model
        self.msg_id = "msg_relay_" + uuid.uuid4().hex[:20]
        # block index in Anthropic content -> state
        self.text_block_open = False
        self.tool_blocks: Dict[int, Dict[str, Any]] = {}  # openai index -> {name, id, args, block_index}
        self.next_block_index = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.finish_reason: Optional[str] = None

    # ---- public -----------------------------------------------------
    def start_events(self) -> List[Tuple[str, dict]]:
        events = [("message_start", {
            "type": "message_start",
            "message": {
                "id": self.msg_id,
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": self.input_tokens, "output_tokens": 0},
            },
        })]
        return events

    def push(self, chunk: Dict[str, Any]) -> List[Tuple[str, dict]]:
        """Consume one parsed OpenAI chunk, return zero or more Anthropic events."""
        events: List[Tuple[str, dict]] = []

        if usage := chunk.get("usage"):
            self.input_tokens = int(usage.get("prompt_tokens", self.input_tokens) or 0)
            self.output_tokens = int(usage.get("completion_tokens", self.output_tokens) or 0)

        choices = chunk.get("choices") or []
        if not choices:
            return events
        choice = choices[0]
        delta = choice.get("delta") or {}
        self.finish_reason = choice.get("finish_reason") or self.finish_reason

        if content := delta.get("content"):
            events.extend(self._append_text(content))

        if reasoning := (delta.get("reasoning_content") or delta.get("reasoning")):
            # v0.1: surface reasoning as plain text (models differ widely here)
            events.extend(self._append_text(reasoning))

        for tc in delta.get("tool_calls") or []:
            events.extend(self._push_tool_call(tc))

        if choice.get("finish_reason"):
            events.extend(self._close_blocks())

        return events

    def finalize(self) -> List[Tuple[str, dict]]:
        """Emit closing events (also handles upstream that never sent finish_reason)."""
        events = self._close_blocks(final=True)
        stop_reason = _map_finish(self.finish_reason)
        events.append(("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"input_tokens": self.input_tokens, "output_tokens": max(self.output_tokens, 1)},
        }))
        events.append(("message_stop", {"type": "message_stop"}))
        return events

    # ---- internals ----------------------------------------------------
    def _append_text(self, text: str) -> List[Tuple[str, dict]]:
        events: List[Tuple[str, dict]] = []
        if not self.text_block_open:
            self.text_index = self.next_block_index
            self.next_block_index += 1
            events.append(("content_block_start", {
                "type": "content_block_start",
                "index": self.text_index,
                "content_block": {"type": "text", "text": ""},
            }))
            self.text_block_open = True
        events.append(("content_block_delta", {
            "type": "content_block_delta",
            "index": self.text_index,
            "delta": {"type": "text_delta", "text": text},
        }))
        return events

    def _push_tool_call(self, tc: Dict[str, Any]) -> List[Tuple[str, dict]]:
        events: List[Tuple[str, dict]] = []
        idx = tc.get("index", 0)
        fn = tc.get("function") or {}
        state = self.tool_blocks.get(idx)
        if state is None:
            self._close_text()
            block = self.next_block_index
            self.next_block_index += 1
            state = {
                "name": fn.get("name") or "",
                "id": tc.get("id") or f"toolu_relay_{uuid.uuid4().hex[:12]}",
                "args": "",
                "block_index": block,
                "started": True,
            }
            self.tool_blocks[idx] = state
            events.append(("content_block_start", {
                "type": "content_block_start",
                "index": block,
                "content_block": {"type": "tool_use", "id": state["id"], "name": state["name"], "input": {}},
            }))
        elif fn.get("name") and not state["name"]:
            state["name"] = fn["name"]

        if args := fn.get("arguments"):
            state["args"] += args
            events.append(("content_block_delta", {
                "type": "content_block_delta",
                "index": state["block_index"],
                "delta": {"type": "input_json_delta", "partial_json": args},
            }))
        return events

    def _close_text(self) -> None:
        # handled by caller via events; here just mark closed
        self.text_block_open = False

    def _close_blocks(self, final: bool = False) -> List[Tuple[str, dict]]:
        events: List[Tuple[str, dict]] = []
        if getattr(self, "text_block_open", False):
            events.append(("content_block_stop", {
                "type": "content_block_stop",
                "index": getattr(self, "text_index", 0),
            }))
            self.text_block_open = False
        for idx in list(self.tool_blocks):
            state = self.tool_blocks.pop(idx)
            if not state.get("args"):
                state["args"] = "{}"
            events.append(("content_block_stop", {
                "type": "content_block_stop",
                "index": state["block_index"],
            }))
        return events


def _map_finish(fr: Optional[str]) -> str:
    return {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "function_call": "tool_use",
    }.get(fr or "", "end_turn")


def sse_format(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


def parse_openai_sse_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse one `data: {...}` SSE line from an OpenAI stream. Returns None for
    non-data lines and the [DONE] marker (callers detect done separately)."""
    line = line.strip()
    if not line or line.startswith(":"):
        return None
    if not line.startswith("data:"):
        return None
    payload = line[len("data:"):].strip()
    if payload == "[DONE]":
        return {"__done__": True}
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None
