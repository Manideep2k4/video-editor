"""Hosted Whisper on Groq's free tier (no GPU, much better on Telugu/Hindi than `small`).

    python -m editor.index video.mp4 --asr --engine groq --vad -o main.index.json

Needs GROQ_API_KEY (the same key the planner uses). The audio is extracted to a small
mono 16 kHz FLAC first; the free tier limits upload size, so very long videos need
chunking (not built yet; the error says so).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Callable

from ..llm.client import LLMError
from .schema import Word

URL = "https://api.groq.com/openai/v1/audio/transcriptions"
MAX_UPLOAD_BYTES = 24 * 1024 * 1024  # free tier allows 25 MB
MIN_WORD_S = 0.02
USER_AGENT = "editor-agent/0.1 (+https://github.com/Manideep2k4/editor)"

Transport = Callable[[str, dict, bytes, float], tuple[int, str]]


def _post(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, str]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(f"network error talking to Groq: {exc}") from exc


def _multipart(fields: list[tuple[str, str]], file_name: str, data: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{file_name}"\r\n'
            "Content-Type: audio/flac\r\n\r\n"
        ).encode()
        + data
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def parse_words(payload: dict) -> list[Word]:
    words = []
    for w in payload.get("words") or []:
        text = str(w.get("word", "")).strip()
        if not text:
            continue
        start = max(0.0, float(w["start"]))
        end = float(w["end"])
        if end <= start:
            end = start + MIN_WORD_S
        words.append(Word(w=text, s=start, e=end))
    return words


class GroqTranscriber:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "whisper-large-v3",
        *,
        language: str | None = None,
        transport: Transport = _post,
        timeout: float = 300.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("GROQ_API_KEY") or os.environ.get(
            "EDITOR_LLM_API_KEY"
        )
        self.model = model
        self.language = language
        self._transport = transport
        self._timeout = timeout

    def _extract_audio(self, path: str, out: str) -> None:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000",
             "-c:a", "flac", out],
            check=True,
        )

    def transcribe(self, path: str) -> list[Word]:
        if not self.api_key:
            raise LLMError("Groq transcription needs GROQ_API_KEY (put it in .env)")
        with tempfile.TemporaryDirectory() as tmp:
            audio = str(Path(tmp) / "audio.flac")
            self._extract_audio(path, audio)
            data = Path(audio).read_bytes()
        if len(data) > MAX_UPLOAD_BYTES:
            raise LLMError(
                f"audio is {len(data) / 1e6:.0f} MB, over Groq's free upload limit; "
                "split the video into shorter parts first"
            )
        fields = [
            ("model", self.model),
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
            ("temperature", "0"),
        ]
        if self.language:
            fields.append(("language", self.language))
        body, content_type = _multipart(fields, "audio.flac", data)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": content_type,
            "User-Agent": USER_AGENT,
        }
        status, text = self._transport(URL, headers, body, self._timeout)
        if status == 200:
            try:
                return parse_words(json.loads(text))
            except (ValueError, KeyError, TypeError) as exc:
                raise LLMError("unexpected transcription response shape") from exc
        if status == 429:
            raise LLMError("Groq transcription rate limited; wait a minute and retry")
        if status in (401, 403):
            raise LLMError(f"Groq rejected the request (HTTP {status}): {text.strip()[:200]}")
        raise LLMError(f"Groq transcription failed (HTTP {status}): {text.strip()[:200]}")