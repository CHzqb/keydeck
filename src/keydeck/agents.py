"""Registry of coding agents KeyDeck knows how to launch without a vendor
account. Each entry describes how to point the agent at the local relay.

- claude / claude-code: speaks Anthropic API natively -> ANTHROPIC_BASE_URL + dummy key
- codex: OpenAI Responses API. v0.1 supports codex via `model_providers` config
  injection is on the roadmap; for now `keydeck launch codex` prints guidance.
- opencode / aider / any openai-client: point OPENAI_BASE_URL at the relay.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class AgentSpec:
    name: str
    binary: str                      # executable to find on PATH
    display: str                     # human-friendly name
    extra_args: List[str] = field(default_factory=list)
    env_anthropic: bool = False       # set ANTHROPIC_BASE_URL / ANTHROPIC_API_KEY
    env_openai: bool = False          # set OPENAI_BASE_URL / OPENAI_API_KEY
    model_env: List[str] = field(default_factory=list)  # env vars to receive the chosen model
    notes: str = ""


AGENTS: Dict[str, AgentSpec] = {
    "claude": AgentSpec(
        name="claude", binary="claude", display="Claude Code",
        env_anthropic=True, model_env=["ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL"],
        notes="Talks to KeyDeck over the native Anthropic Messages API — no Anthropic login needed.",
    ),
    "claude-code": AgentSpec(
        name="claude-code", binary="claude", display="Claude Code",
        env_anthropic=True, model_env=["ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL"],
    ),
    "opencode": AgentSpec(
        name="opencode", binary="opencode", display="OpenCode",
        env_openai=True, model_env=["OPENCODE_MODEL"],
        notes="OpenCode accepts an OpenAI-compatible base URL.",
    ),
    "aider": AgentSpec(
        name="aider", binary="aider", display="Aider",
        env_openai=True, extra_args=["--openai-api-base"],
        notes="Use `keydeck launch aider -- --model openai/<provider>::<model>`.",
    ),
    "codex": AgentSpec(
        name="codex", binary="codex", display="Codex CLI",
        env_openai=True,
        notes="Codex uses the Responses API; KeyDeck v0.1 serves chat/completions. "
              "Run `keydeck launch codex` for the one-time config snippet, "
              "or use --experimental with a model_providers entry.",
    ),
}


def find_agent(name: str) -> AgentSpec:
    key = name.lower()
    if key not in AGENTS:
        raise KeyError(f"unknown agent '{name}'. known: {', '.join(sorted(AGENTS))}")
    spec = AGENTS[key]
    if not shutil.which(spec.binary):
        raise FileNotFoundError(f"`{spec.binary}` not found on PATH — install the {spec.display} CLI first")
    return spec


def build_env(spec: AgentSpec, base_url: str, model: str) -> Dict[str, str]:
    env = dict(os.environ)
    dummy_key = "keydeck-local"
    if spec.env_anthropic:
        env["ANTHROPIC_BASE_URL"] = base_url
        env["ANTHROPIC_API_KEY"] = os.environ.get("KEYDECK_DUMMY_KEY", dummy_key)
        env["ANTHROPIC_AUTH_TOKEN"] = os.environ.get("KEYDECK_DUMMY_KEY", dummy_key)
        # Newer Claude Code builds prefer ANTHROPIC_AUTH_TOKEN; setting both
        # covers all versions. With ANTHROPIC_BASE_URL pointed locally, the
        # key is never sent to Anthropic anyway.
    if spec.env_openai:
        env["OPENAI_BASE_URL"] = base_url
        env["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", dummy_key)
    for var in spec.model_env:
        env[var] = model
    return env
