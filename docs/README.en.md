<div align="center">

# ⚡ KeyDeck

**The zero-login gateway that runs Claude Code, OpenCode and Aider on any local or self-hosted model.**

Built-in bidirectional Anthropic ⇄ OpenAI protocol translation with streaming and tool calls.
Pure Python standard library — **zero third-party dependencies**, one command to start.

[简体中文](../README.md) · English

</div>

---

## Why

- Your network or employer won't let you **log into** Claude/OpenAI accounts, but you miss Claude Code's terminal UX
- You only have **Ollama / LM Studio local models** and want coding agents to use them
- You want to **compare several models** (Qwen / DeepSeek / GLM) on one prompt without three clients
- You don't want to deploy a full LiteLLM/one-api stack just to point one agent at one endpoint

KeyDeck is a local relay: Anthropic in, OpenAI out (and both directions), full SSE streaming and faithful tool-call mapping.

## Quick start

```bash
pipx install keydeck
keydeck init                 # writes an example keydeck.toml (default: Ollama)
keydeck serve                # local relay on http://127.0.0.1:8787
keydeck launch claude        # Claude Code, pointed at the relay, no login
keydeck ask "ollama::qwen3:8b,deepseek::deepseek-chat" "review this function for races"
```

One-liner without a config file:

```bash
KEYDECK_BASE_URL=http://127.0.0.1:11434/v1 KEYDECK_MODEL=qwen3-coder:30b keydeck serve
```

Route any provider with the `provider::model` prefix — in Claude Code just `/model ollama::qwen3:8b`.

## OpenCode

Start the relay in another terminal with `keydeck serve`. In your project, create an `opencode.json` that points an OpenAI-compatible provider at KeyDeck:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
export OPENAI_API_KEY=keydeck-local
```

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "keydeck": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "KeyDeck",
      "options": {
        "baseURL": "{env:OPENAI_BASE_URL}",
        "apiKey": "{env:OPENAI_API_KEY}"
      },
      "models": {
        "ollama::qwen3:8b": { "name": "Qwen3 8B" }
      }
    }
  },
  "model": "keydeck/ollama::qwen3:8b"
}
```

Replace `ollama::qwen3:8b` with an upstream and model configured in `keydeck.toml`. `keydeck-local` is a placeholder credential for the local relay, not an Ollama key.

## Highlights

- 🔓 Zero-login: point Claude Code at localhost, vendor accounts become irrelevant
- 🔁 Anthropic ⇄ OpenAI translation, streaming included
- 🛠️ Tool calls survive the round-trip (tested end-to-end)
- 🧩 Any OpenAI-compatible upstream: Ollama, LM Studio, vLLM, llama.cpp, DeepSeek, Moonshot, OpenRouter…
- 🔌 Anthropic-compatible upstreams pass through (New API, self-hosted gateways)
- 🚫 No dependencies beyond the stdlib; `pipx install` and go

See the [Chinese README](../README.md) for the full config reference, FAQ and roadmap.

## Security

Binds to `127.0.0.1` by default; API keys are only read from environment variables, never stored. This is a local developer tool, not a public gateway.

## License

MIT
