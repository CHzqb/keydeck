"""Configuration loading for KeyDeck.

Config file search order (first found wins, later files are merged in):
  1. ./keydeck.toml
  2. ~/.config/keydeck/config.toml
Env overrides:
  KEYDECK_BASE_URL, KEYDECK_API_KEY, KEYDECK_MODEL, KEYDECK_PORT
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - fallback for 3.9/3.10
    try:
        import tomllib  # type: ignore
    except ModuleNotFoundError:
        import tomli as tomllib  # type: ignore


PRESET_PROVIDERS: Dict[str, Dict[str, Any]] = {
    "ollama": {"type": "openai", "base_url": "http://127.0.0.1:11434/v1"},
    "lmstudio": {"type": "openai", "base_url": "http://127.0.0.1:1234/v1"},
    "vllm": {"type": "openai", "base_url": "http://127.0.0.1:8000/v1"},
    "llamacpp": {"type": "openai", "base_url": "http://127.0.0.1:8080/v1"},
    "openai": {"type": "openai", "base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY"},
    "deepseek": {"type": "openai", "base_url": "https://api.deepseek.com/v1", "api_key_env": "DEEPSEEK_API_KEY"},
    "moonshot": {"type": "openai", "base_url": "https://api.moonshot.cn/v1", "api_key_env": "MOONSHOT_API_KEY"},
    "siliconflow": {"type": "openai", "base_url": "https://api.siliconflow.cn/v1", "api_key_env": "SILICONFLOW_API_KEY"},
    "openrouter": {"type": "openai", "base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY"},
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "proxy": {"host": "127.0.0.1", "port": 8787, "default_provider": "local"},
    "providers": {
        "local": {"type": "openai", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen3:8b"},
    },
}

EXAMPLE_TOML = """\
# KeyDeck configuration
# Zero-login, multi-provider gateway for AI coding agents.

[proxy]
host = "127.0.0.1"
port = 8787
default_provider = "ollama"     # provider used when a request has no "<provider>::" model prefix

# Each provider is an OpenAI-compatible ("openai") or Anthropic-compatible
# ("anthropic") endpoint. Local servers need no api_key — that's the point.
[providers.ollama]
type = "openai"
base_url = "http://127.0.0.1:11434/v1"
model = "qwen3:8b"              # default model when the client asks for "default"

[providers.lmstudio]
type = "openai"
base_url = "http://127.0.0.1:1234/v1"
model = "qwen2.5-coder-14b-instruct"

# Cloud providers work too — key is read from the environment, never stored here.
# [providers.deepseek]
# type = "openai"
# base_url = "https://api.deepseek.com/v1"
# api_key_env = "DEEPSEEK_API_KEY"
# model = "deepseek-chat"
"""


class Config:
    def __init__(self, data: Dict[str, Any], source: Optional[Path]):
        self.data = data
        self.source = source

    # ---- accessors -------------------------------------------------
    @property
    def proxy(self) -> Dict[str, Any]:
        return self.data.get("proxy", {})

    @property
    def host(self) -> str:
        return os.environ.get("KEYDECK_HOST") or self.proxy.get("host", "127.0.0.1")

    @property
    def port(self) -> int:
        env = os.environ.get("KEYDECK_PORT")
        if env:
            return int(env)
        return int(self.proxy.get("port", 8787))

    @property
    def default_provider_name(self) -> str:
        return os.environ.get("KEYDECK_PROVIDER") or self.proxy.get("default_provider", "local")

    @property
    def providers(self) -> Dict[str, Dict[str, Any]]:
        return self.data.get("providers", {})

    def resolve_provider(self, name: str) -> Dict[str, Any]:
        if name not in self.providers:
            known = ", ".join(sorted(self.providers)) or "(none)"
            raise ConfigError(f"unknown provider '{name}'. configured providers: {known}")
        prov = copy.deepcopy(self.providers[name])
        prov.setdefault("type", "openai")
        if "api_key" not in prov:
            env = prov.get("api_key_env")
            if env:
                prov["api_key"] = os.environ.get(env, "")
            elif prov["type"] == "openai" and "openai.com" in prov.get("base_url", ""):
                prov["api_key"] = os.environ.get("OPENAI_API_KEY", "")
            else:
                prov["api_key"] = ""
        return prov

    def split_model(self, model: str):
        """'ollama::qwen3:8b' -> ('ollama', 'qwen3:8b'); plain name -> default provider."""
        if "::" in model:
            prov, _, rest = model.partition("::")
            if prov and rest:
                return prov, rest
        return self.default_provider_name, model or self._default_model()

    def _default_model(self) -> str:
        prov = self.providers.get(self.default_provider_name, {})
        return prov.get("model", "default")


class ConfigError(Exception):
    pass


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _expand_provider_shorthand(providers: Dict[str, Any]) -> Dict[str, Any]:
    """Allow `[providers.foo] preset = "ollama"` plus overrides."""
    out: Dict[str, Any] = {}
    for name, cfg in providers.items():
        cfg = dict(cfg)
        preset = cfg.pop("preset", None)
        if preset:
            if preset not in PRESET_PROVIDERS:
                raise ConfigError(f"unknown preset '{preset}' for provider '{name}' (known: {', '.join(sorted(PRESET_PROVIDERS))})")
            merged = copy.deepcopy(PRESET_PROVIDERS[preset])
            merged.update({k: v for k, v in cfg.items() if v is not None})
            cfg = merged
        # allow `provider = "ollama"` as alias of preset for convenience
        out[name] = cfg
    return out


def load_config(path: Optional[str] = None) -> Config:
    files = []
    if path:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"config file not found: {p}")
        files.append(p)
    else:
        local = Path.cwd() / "keydeck.toml"
        user = Path.home() / ".config" / "keydeck" / "config.toml"
        if local.exists():
            files.append(local)
        if user.exists():
            files.append(user)

    data = copy.deepcopy(DEFAULT_CONFIG)
    source: Optional[Path] = None
    for f in files:
        with open(f, "rb") as fh:
            loaded = tomllib.load(fh)
        if "providers" in loaded:
            loaded["providers"] = _expand_provider_shorthand(loaded["providers"])
        data = _merge(data, loaded)
        source = f

    # env overrides for the single-provider quickstart
    if "KEYDECK_BASE_URL" in os.environ:
        prov = dict(data["providers"].get(data["proxy"]["default_provider"], {}))
        prov["base_url"] = os.environ["KEYDECK_BASE_URL"]
        if "KEYDECK_API_KEY" in os.environ:
            prov["api_key"] = os.environ["KEYDECK_API_KEY"]
        if "KEYDECK_MODEL" in os.environ:
            prov["model"] = os.environ["KEYDECK_MODEL"]
        data["providers"][data["proxy"]["default_provider"]] = prov

    return Config(data, source)


def write_example_config(path: Path, overwrite: bool = False) -> Path:
    if path.exists() and not overwrite:
        raise ConfigError(f"{path} already exists (use --force to overwrite)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(EXAMPLE_TOML, encoding="utf-8")
    return path
