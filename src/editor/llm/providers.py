## WHY: Keep free/local provider choices out of business logic
## WHAT: Holds presets and client_from_env for Gemini, Groq, OpenRouter and Ollama
## RAISES: ConfigError for unknown providers, missing keys or paid OpenRouter models
## CHANGE HERE: Presets and environment variable names
"""Provider presets and environment configuration. Free or local options only.

Defaults for model names go stale quickly on free tiers. If a provider answers
"model not found", set EDITOR_LLM_MODEL. Free-tier limits and terms change, so
check them on the provider's site; nothing here hardcodes a limit.

Cost guard: OpenRouter models must end in ":free". For Gemini and Groq, the key
is free only while the account has no billing enabled, so do not enable it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from .client import OpenAICompatClient


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Preset:
    base_url: str
    key_env: str | None
    default_model: str
    needs_key: bool = True
    free_only_suffix: str | None = None


PRESETS: dict[str, Preset] = {
    "gemini": Preset(
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
        "gemini-3.8-flash",
    ),
    "groq": Preset(
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        "openai/gpt-oss-120b",
    ),
    "openrouter": Preset(
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "meta-llama/llama-3.3-70b-instruct:free",
        free_only_suffix=":free",
    ),
    "ollama": Preset(
        "http://localhost:11434/v1",
        None,
        "qwen2.5:7b-instruct",
        needs_key=False,
    ),
}


def client_from_env(env: Mapping[str, str] | None = None) -> OpenAICompatClient | None:
    """Build a client from EDITOR_LLM_* variables, or None when none is configured."""
    env = os.environ if env is None else env
    provider = env.get("EDITOR_LLM_PROVIDER", "").strip().lower()
    if not provider:
        return None

    preset = PRESETS.get(provider)
    if preset is None:
        raise ConfigError(
            f"unknown EDITOR_LLM_PROVIDER '{provider}'; choose one of: {', '.join(PRESETS)}"
        )

    key = env.get("EDITOR_LLM_API_KEY") or (env.get(preset.key_env) if preset.key_env else None)
    if preset.needs_key and not key:
        raise ConfigError(
            f"provider '{provider}' needs an API key: set {preset.key_env} or EDITOR_LLM_API_KEY"
        )

    model = env.get("EDITOR_LLM_MODEL") or preset.default_model
    if preset.free_only_suffix and not model.endswith(preset.free_only_suffix):
        raise ConfigError(
            f"model '{model}' is not a free model: with provider '{provider}' "
            f"only models ending in '{preset.free_only_suffix}' are allowed"
        )

    return OpenAICompatClient(
        env.get("EDITOR_LLM_BASE_URL") or preset.base_url,
        key,
        model,
        provider=provider,
    )