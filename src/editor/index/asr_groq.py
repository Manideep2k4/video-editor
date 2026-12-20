## WHY: Use Groq's free hosted Whisper for better multilingual timing
## WHAT: Chunks audio, calls Groq Whisper, repairs timestamps and redacts keys
## RAISES: config/upload errors and errors for bad model replies
## CHANGE HERE: Chunking, retry policy and timestamp repair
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
import time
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
MAX_WORD_S = 1.5  # Whisper sometimes stretches a word over a long stretch of audio
MAX_WAIT_S = 30.0
USER_AGENT = "editor-agent/0.1 (+https://github.com/Manideep2k4/editor)"

# (url, headers, body, timeout_s) -> (status, response headers, response text)
# Legacy two-item transports are accepted too, so existing tests and callers still work.
Transport = Callable[[str, dict, bytes, float], tuple]


def _post(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, dict, str]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read().decode("utf-8", "replace")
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
        end = min(end, start + MAX_WORD_S)
        words.append(Word(w=text, s=start, e=end))
    return words


def plan_chunks(
    duration_s: float, silences: list, chunk_s: float, *, before: float = 6.0, after: float = 4.0
) -> list[tuple[float, float]]:
    """Split [0, duration] into pieces of about `chunk_s`, cutting in the middle of a pause.

    `silences` are Span-like objects with .s/.e. When no pause is near the target the
    cut falls on the target itself.
    """
    if duration_s <= chunk_s * 1.2:
        return [(0.0, duration_s)]
    spans: list[tuple[float, float]] = []
    start = 0.0
    while duration_s - start > chunk_s * 1.2:
        target = start + chunk_s
        near = [
            (sp.s + sp.e) / 2
            for sp in silences
            if target - before <= (sp.s + sp.e) / 2 <= target + after
        ]
        cut = min(near, key=lambda m: abs(m - target)) if near else target
        spans.append((start, cut))
        start = cut
    spans.append((start, duration_s))
    return spans


class GroqTranscriber:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "whisper-large-v3",
        *,
        language: str | None = None,
        transport: Transport = _post,
        timeout: float = 300.0,
        chunk_s: float | None = 25.0,
        max_attempts: int = 1,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.chunk_s = chunk_s
        self.api_key = api_key or os.environ.get("GROQ_API_KEY") or os.environ.get(
            "EDITOR_LLM_API_KEY"
        )
        self.model = model
        self.language = language
        self._transport = transport
        self._timeout = timeout
        self._max_attempts = max(1, max_attempts)
        self._sleep = sleep

    def _extract_audio(
        self, path: str, out: str, start: float | None = None, end: float | None = None
    ) -> None:
        cmd = ["ffmpeg", "-y", "-v", "error"]
        if start is not None:
            cmd += ["-ss", f"{start:.3f}"]
        if end is not None:
            cmd += ["-to", f"{end:.3f}"]
        cmd += ["-i", path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "flac", out]
        if start is not None and end is not None:
            # -ss before -i resets timestamps, so -to must become a duration
            cmd[cmd.index("-to") + 1] = f"{end - start:.3f}"
            cmd[cmd.index("-to")] = "-t"
        subprocess.run(cmd, check=True)

    def _chunks(self, path: str) -> list[tuple[float | None, float | None]]:
        if not self.chunk_s:
            return [(None, None)]
        from .pipeline import probe_duration
        from .silence import detect_silences

        duration = probe_duration(path)
        silences = detect_silences(path, duration, noise_db=-30.0, min_s=0.25)
        return plan_chunks(duration, silences, self.chunk_s)  # type: ignore[return-value]

    def transcribe(self, path: str) -> list[Word]:
        if not self.api_key:
            raise LLMError("Groq transcription needs GROQ_API_KEY (put it in .env)")
        words: list[Word] = []
        with tempfile.TemporaryDirectory() as tmp:
            for n, (start, end) in enumerate(self._chunks(path)):
                audio = str(Path(tmp) / f"chunk{n}.flac")
                self._extract_audio(path, audio, start, end)
                data = Path(audio).read_bytes()
                offset = start or 0.0
                for w in self._request(data):
                    words.append(Word(w=w.w, s=w.s + offset, e=w.e + offset))
        return words

    @staticmethod
    def _wait_s(response_headers: dict[str, str], attempt: int) -> float:
        lowered = {str(k).lower(): str(v) for k, v in (response_headers or {}).items()}
        try:
            wait = float(lowered["retry-after"])
        except (KeyError, ValueError):
            wait = 2.0**attempt
        return min(max(wait, 0.0), MAX_WAIT_S)

    def _request(self, data: bytes) -> list[Word]:
        if len(data) > MAX_UPLOAD_BYTES:
            raise LLMError(
                f"audio piece is {len(data) / 1e6:.0f} MB, over Groq's free upload limit; "
                "use a smaller --chunk-s"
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
        for attempt in range(self._max_attempts):
            response = self._transport(URL, headers, body, self._timeout)
            if len(response) == 3:
                status, response_headers, text = response
            else:  # backwards compatibility with two-item test transports
                status, text = response
                response_headers = {}
            if status == 200:
                try:
                    return parse_words(json.loads(text))
                except (ValueError, KeyError, TypeError) as exc:
                    raise LLMError("unexpected transcription response shape") from exc
            if status in (429, 500, 502, 503, 504) and attempt + 1 < self._max_attempts:
                self._sleep(self._wait_s(response_headers, attempt))
                continue
            if status == 429:
                raise LLMError(
                    f"Groq transcription rate limited after {self._max_attempts} attempts"
                )
            if status in (401, 403):
                raise LLMError(f"Groq rejected the request (HTTP {status}): {text.strip()[:200]}")
            raise LLMError(f"Groq transcription failed (HTTP {status}): {text.strip()[:200]}")
        raise LLMError("Groq transcription failed")  # unreachable, keeps type checkers happy