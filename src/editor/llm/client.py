## WHY: Keep all provider traffic small, retrying and key-safe
## WHAT: Stdlib OpenAI-compatible chat client with backoff and redacted errors
## RAISES: LLMError for HTTP, timeout or malformed replies
## CHANGE HERE: Request shape, retry/backoff and error redaction
"""A small OpenAI-compatible chat client built on the standard library.

Gemini, Groq, OpenRouter and Ollama all expose a /chat/completions endpoint with
this shape, so one client covers every free option. Free tiers rate-limit hard,
so 429 and 5xx responses are retried with a capped wait. Errors never include
the API key.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Protocol
from urllib.parse import urlparse

MAX_WAIT_S = 30.0
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

# (url, headers, body, timeout_s) -> (status, response headers, response text)
Transport = Callable[[str, dict, bytes, float], "tuple[int, dict[str, str], str]"]


class LLMError(Exception):
    """The model could not be reached or gave an unusable HTTP response."""


class ChatClient(Protocol):
    name: str

    def chat(self, messages: list[dict], *, json_mode: bool = True) -> str: ...


def urllib_transport(
    url: str, headers: dict, body: bytes, timeout: float
) -> tuple[int, dict[str, str], str]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    # A local model server (Ollama, LM Studio) must not be routed through a proxy.
    if urlparse(url).hostname in LOCAL_HOSTS:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    else:
        opener = urllib.request.build_opener()
    try:
        with opener.open(request, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(f"network error talking to the model: {exc}") from exc


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        *,
        timeout: float = 60.0,
        max_attempts: int = 3,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        provider: str = "custom",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.provider = provider
        self.name = f"{provider}/{model}"
        self._api_key = api_key
        self._timeout = timeout
        self._max_attempts = max(1, max_attempts)
        self._transport = transport or urllib_transport
        self._sleep = sleep
        self._json_mode_ok = True

    def _wait_s(self, headers: dict[str, str], attempt: int) -> float:
        lowered = {k.lower(): v for k, v in headers.items()}
        try:
            wait = float(lowered["retry-after"])
        except (KeyError, ValueError):
            wait = 2.0**attempt
        return min(max(wait, 0.0), MAX_WAIT_S)

    def chat(self, messages: list[dict], *, json_mode: bool = True) -> str:
        url = f"{self.base_url}/chat/completions"
        # Cloudflare-fronted providers (Groq) answer 403 to the default Python-urllib agent.
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "editor-agent/0.1 (+https://github.com/Manideep2k4/editor)",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        for attempt in range(self._max_attempts):
            body: dict = {"model": self.model, "messages": messages, "temperature": 0}
            if json_mode and self._json_mode_ok:
                body["response_format"] = {"type": "json_object"}

            status, resp_headers, text = self._transport(
                url, headers, json.dumps(body).encode(), self._timeout
            )

            if status == 200:
                return self._content(text)

            if status in (429, 500, 502, 503, 504):
                if attempt + 1 < self._max_attempts:
                    self._sleep(self._wait_s(resp_headers, attempt))
                    continue
                kind = "rate limited" if status == 429 else f"server error {status}"
                raise LLMError(f"{self.name}: {kind} after {self._max_attempts} attempts")

            if status == 400 and "response_format" in text.lower() and self._json_mode_ok:
                # Some free models reject JSON mode; the planner parses plain text too.
                self._json_mode_ok = False
                continue

            if status in (401, 403):
                # Never echo the key, its length or a prefix: logs and error reports travel.
                raise LLMError(
                    f"{self.name}: authentication failed; check EDITOR_LLM_API_KEY in .env. "
                    f"HTTP {status}, provider said: {text.strip()[:200]}"
                )
            if status == 404:
                raise LLMError(
                    f"{self.name}: model or endpoint not found; "
                    "set EDITOR_LLM_MODEL to a model your provider offers"
                )
            raise LLMError(f"{self.name}: HTTP {status}: {text[:200]}")

        raise LLMError(f"{self.name}: no response after {self._max_attempts} attempts")

    def _content(self, text: str) -> str:
        try:
            content = json.loads(text)["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{self.name}: unexpected response shape") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMError(f"{self.name}: the model returned an empty reply")
        return content