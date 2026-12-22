## WHY: Use Groq's free hosted Whisper for better multilingual timing
## WHAT: Chunks audio, checks language scripts/models, calls Groq Whisper and repairs timestamps
## RAISES: config/upload errors and errors for bad model replies
## CHANGE HERE: Chunking, retry policy, model agreement and timestamp repair
"""Hosted Whisper on Groq's free tier (no GPU, much better on Telugu/Hindi than `small`).

    python -m editor.index video.mp4 --asr --engine groq --vad -o main.index.json

Needs GROQ_API_KEY (the same key the planner uses). The audio is extracted to a small
mono 16 kHz FLAC first; the free tier limits upload size, so very long videos need
chunking (not built yet; the error says so).
"""

from __future__ import annotations

import difflib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Callable

from ..llm.client import LLMError
from .align_text import normalise_token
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


_LANGUAGE_ALIASES = {
    "en": "en", "eng": "en", "english": "en",
    "hi": "hi", "hin": "hi", "hindi": "hi",
    "te": "te", "tel": "te", "telugu": "te",
    "kn": "kn", "kan": "kn", "kannada": "kn",
    "ta": "ta", "tam": "ta", "tamil": "ta",
    "ml": "ml", "mal": "ml", "malayalam": "ml",
    "bn": "bn", "ben": "bn", "bengali": "bn",
    "mr": "mr", "mar": "mr", "marathi": "mr",
    "gu": "gu", "guj": "gu", "gujarati": "gu",
    "pa": "pa", "pan": "pa", "punjabi": "pa",
    "or": "or", "ori": "or", "odia": "or",
    "latin": "latin", "lat": "latin", "la": "latin",
}
_LANGUAGE_NAMES = {
    "en": "english", "hi": "hindi", "te": "telugu", "kn": "kannada",
    "ta": "tamil", "ml": "malayalam", "bn": "bengali", "mr": "marathi",
    "gu": "gujarati", "pa": "punjabi", "or": "odia", "latin": "latin",
}
_INDIC_LANGS = {"te", "kn", "ml", "ta", "hi", "mr", "bn", "gu", "pa", "or"}
_LATIN_LANGS = {"en", "latin"}
_SCRIPT_FOR_LANG = {"te": "Telugu", "hi": "Devanagari", "en": "Latin"}
_LANG_FOR_SCRIPT = {
    "Telugu": "te", "Devanagari": "hi", "Latin": "en", "Kannada": "kn",
    "Tamil": "ta", "Malayalam": "ml", "Bengali": "bn",
}


def dominant_script(text: str) -> str:
    """Dominant Unicode script in `text`, counted by letter."""
    counts = {
        "Telugu": 0, "Devanagari": 0, "Latin": 0, "Kannada": 0,
        "Tamil": 0, "Malayalam": 0, "Bengali": 0, "other": 0,
    }
    for ch in text:
        cp = ord(ch)
        if 0x0C00 <= cp <= 0x0C7F:
            counts["Telugu"] += 1
        elif 0x0900 <= cp <= 0x097F:
            counts["Devanagari"] += 1
        elif 0x0C80 <= cp <= 0x0CFF:
            counts["Kannada"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["Tamil"] += 1
        elif 0x0D00 <= cp <= 0x0D7F:
            counts["Malayalam"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["Bengali"] += 1
        elif 0x41 <= cp <= 0x5A or 0x61 <= cp <= 0x7A or 0xC0 <= cp <= 0x24F:
            counts["Latin"] += 1
        else:
            counts["other"] += 1
    best = max(counts.values())
    return max(counts, key=counts.get) if best else "other"


def _normalise_language(value: str | None) -> str | None:
    """Accept an ISO code or a full language name and return a short code."""
    if not value:
        return None
    key = str(value).strip().lower().replace("_", "-")
    return _LANGUAGE_ALIASES.get(key, key or None)


def _normalise_languages(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for value in values or []:
        code = _normalise_language(value)
        if code and code not in out:
            out.append(code)
    return out


def _language_label(value: str | None) -> str:
    code = _normalise_language(value)
    return _LANGUAGE_NAMES.get(code, code) if code else "unknown"


def _same_script_candidates(detected: str | None, allowed: list[str]) -> list[str]:
    """Only retry in the detected script family; never let English win on Indic speech."""
    if detected is None:
        return list(allowed)
    if detected in _INDIC_LANGS:
        return [code for code in allowed if code in _INDIC_LANGS]
    if detected in _LATIN_LANGS:
        return [code for code in allowed if code in _LATIN_LANGS]
    return [code for code in allowed if code not in _LATIN_LANGS]


def _detected_language(payload: dict) -> str | None:
    for key in ("language", "detected_language"):
        value = payload.get(key)
        if value:
            return _normalise_language(str(value))
    return None


def _mean_logprob(payload: dict) -> float | None:
    probs: list[float] = []
    for segment in payload.get("segments") or []:
        try:
            probs.append(float(segment["avg_logprob"]))
        except (KeyError, TypeError, ValueError):
            continue
    return sum(probs) / len(probs) if probs else None


def _score(payload: dict) -> tuple[bool, float]:
    """Prefer mean avg_logprob; fall back to word count when it is absent."""
    prob = _mean_logprob(payload)
    if prob is not None:
        return True, prob
    return False, float(len(parse_words(payload)))


def plan_chunks(
    duration_s: float, silences: list, chunk_s: float, *,
    before: float = 6.0, after: float = 4.0, min_chunk_s: float = 3.0,
) -> list[tuple[float, float]]:
    """Split [0, duration] into pieces of about `chunk_s`, cutting in the middle of a pause.

    `silences` are Span-like objects with .s/.e. When no pause is near the target the
    cut falls on the target itself. No chunk shorter than `min_chunk_s` is left alone:
    short pieces are merged into a neighbour.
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

    merged: list[tuple[float, float]] = []
    for span in spans:
        if merged and span[1] - span[0] < min_chunk_s:
            merged[-1] = (merged[-1][0], span[1])
        else:
            merged.append(span)
    if len(merged) > 1 and merged[0][1] - merged[0][0] < min_chunk_s:
        merged[1] = (merged[0][0], merged[1][1])
        merged.pop(0)
    if len(merged) > 1 and merged[-1][1] - merged[-1][0] < min_chunk_s:
        merged[-2] = (merged[-2][0], merged[-1][1])
        merged.pop()
    return merged


class GroqTranscriber:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "whisper-large-v3",
        *,
        language: str | None = None,
        allowed_languages: list[str] | None = None,
        verify_model: str | None = None,
        transport: Transport = _post,
        timeout: float = 300.0,
        chunk_s: float | None = 25.0,
        max_attempts: int = 1,
        sleep: Callable[[float], None] = time.sleep,
        compare_indic: bool | None = None,
    ) -> None:
        self.chunk_s = chunk_s
        self.api_key = api_key or os.environ.get("GROQ_API_KEY") or os.environ.get(
            "EDITOR_LLM_API_KEY"
        )
        self.model = model
        self.language = language
        self.allowed_languages = [] if language else _normalise_languages(allowed_languages)
        indic_allowed = [c for c in self.allowed_languages if c in _INDIC_LANGS]
        self.compare_indic = (
            len(indic_allowed) >= 2 if compare_indic is None else compare_indic
        )
        self.verify_model = verify_model
        self._agree_chunks = 0
        self._agree_words = 0
        self._agree_matches = 0
        self._agree_excluded = 0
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
        self._agree_chunks = self._agree_words = self._agree_matches = self._agree_excluded = 0
        words: list[Word] = []
        rows: list[tuple[float, float, str | None, str | None, str, int, str, bool]] = []
        with tempfile.TemporaryDirectory() as tmp:
            for n, (start, end) in enumerate(self._chunks(path)):
                audio = str(Path(tmp) / f"chunk{n}.flac")
                self._extract_audio(path, audio, start, end)
                data = Path(audio).read_bytes()
                offset = start or 0.0
                payload, chunk_words, used_lang, detected, corrected, probs = (
                    self._transcribe_chunk(data, n + 1, start, end)
                )
                if self.verify_model:
                    chunk_words = self._verify_chunk(payload, chunk_words, data, n + 1)
                for w in chunk_words:
                    words.append(
                        Word(
                            w=w.w, s=w.s + offset, e=w.e + offset,
                            agree=w.agree, lang=used_lang,
                        )
                    )
                rows.append((
                    start or 0.0, end or 0.0, detected, used_lang,
                    dominant_script(" ".join(w.w for w in chunk_words)),
                    len(chunk_words), probs, corrected,
                ))
        if rows:
            lines = [
                f"{'chunk':>14}  {'detected':<10}  {'used':<6}  "
                f"{'script':<11}  {'words':>5}  {'logprobs':<15}  corrected"
            ]
            for s, e, detected, used, script, count, probs, corrected in rows:
                lines.append(
                    f"{s:.1f}-{e:.1f}s".rjust(14)
                    + f"  {(_language_label(detected) if detected else 'unknown'):<10}"
                    + f"  {(used or 'unknown'):<6}"
                    + f"  {script:<11}"
                    + f"  {count:>5}"
                    + f"  {probs:<15}"
                    + ("  *" if corrected else "")
                )
            print("\n".join(lines), file=sys.stderr)
        if self.verify_model:
            if self._agree_words:
                pct = 100.0 * self._agree_matches / self._agree_words
                summary = f"{pct:.0f}% of words agree over {self._agree_chunks} same-language chunks"
            else:
                summary = "no same-language chunks"
            print(
                f"model agreement, not accuracy: {summary} ({self.verify_model}); "
                f"excluded {self._agree_excluded} chunks",
                file=sys.stderr,
            )
        return words

    def _pick_best(self, data: bytes, candidates: list[str]):
        best = None
        for language in candidates:
            candidate, candidate_words = self._request_payload(data, language)
            score = _score(candidate)
            if best is None or score > best[0]:
                best = (score, candidate, candidate_words, language)
        return best

    def _transcribe_chunk(
        self, data: bytes, chunk_no: int, start: float | None, end: float | None
    ) -> tuple[dict, list[Word], str | None, str | None, bool, str]:
        payload, words = self._request_payload(data)
        detected = _detected_language(payload)
        start_s = start or 0.0
        end_s = end if end is not None else start_s
        corrected = False
        if self.language:
            used_lang = _normalise_language(self.language)
        elif not self.allowed_languages or detected in self.allowed_languages:
            used_lang = detected
        else:
            candidates = _same_script_candidates(detected, self.allowed_languages)
            if not candidates:
                print(
                    f"chunk {chunk_no} ({start_s:.0f}-{end_s:.0f} s): detected "
                    f"{_language_label(detected)}, no allowed language of that script; "
                    "keeping original",
                    file=sys.stderr,
                )
                used_lang = detected
            else:
                best = self._pick_best(data, candidates)
                if best is None:
                    used_lang = detected
                else:
                    payload, words, used_lang = best[1], best[2], best[3]
                    corrected = True
                    print(
                        f"chunk {chunk_no} ({start_s:.0f}-{end_s:.0f} s): detected "
                        f"{_language_label(detected)}, using {_language_label(used_lang)}",
                        file=sys.stderr,
                    )

        # A chunk labelled L whose text is mostly another script is a detection
        # error: try allowed languages of that script once, picking by logprob.
        expected = _SCRIPT_FOR_LANG.get(used_lang)
        script = dominant_script(" ".join(w.w for w in words))
        if expected and script != expected and script in _LANG_FOR_SCRIPT:
            script_candidates = [
                code for code in self.allowed_languages
                if _SCRIPT_FOR_LANG.get(code) == script
            ]
            # Keep the script-family restriction: an Indic detection is never
            # overridden by English on logprob alone.
            if detected in _INDIC_LANGS:
                script_candidates = [c for c in script_candidates if c not in _LATIN_LANGS]
            best = self._pick_best(data, script_candidates) if script_candidates else None
            if best is not None:
                payload, words, new_lang = best[1], best[2], best[3]
                corrected = corrected or new_lang != used_lang
                used_lang = new_lang
                print(
                    f"chunk {chunk_no} ({start_s:.0f}-{end_s:.0f} s): output script "
                    f"{script}, using {_language_label(used_lang)}",
                    file=sys.stderr,
                )
        # Telugu and Hindi are often confused on short code-mixed audio: compare
        # the Indic candidates by mean avg_logprob. English never competes here.
        probs: list[float | None] = [_mean_logprob(payload)]
        if self.compare_indic and used_lang in _INDIC_LANGS:
            best_prob = probs[0]
            others = [
                code for code in self.allowed_languages
                if code in _INDIC_LANGS and code != used_lang
            ]
            for language in others:
                try:
                    candidate, candidate_words = self._request_payload(data, language)
                except LLMError as exc:
                    reason = "repeated 429" if "rate limited" in str(exc) else str(exc)
                    print(
                        f"chunk {chunk_no}: compare-indic skipped for "
                        f"{_language_label(language)} ({reason}), keeping {_language_label(used_lang)}",
                        file=sys.stderr,
                    )
                    continue
                prob = _mean_logprob(candidate)
                probs.append(prob)
                if best_prob is not None and prob is not None and prob > best_prob:
                    best_prob = prob
                    payload, words, used_lang = candidate, candidate_words, language
                    corrected = True
            print(
                f"chunk {chunk_no} ({start_s:.0f}-{end_s:.0f} s): indic logprobs "
                + "/".join(f"{p:.2f}" if p is not None else "n/a" for p in probs),
                file=sys.stderr,
            )
        prob_text = "/".join(f"{p:.2f}" if p is not None else "n/a" for p in probs)
        return payload, words, used_lang, detected, corrected, prob_text

    def _verify_chunk(
        self, payload: dict, words: list[Word], data: bytes, chunk_no: int
    ) -> list[Word]:
        try:
            other_payload, other_words = self._request_payload(
                data, model=self.verify_model
            )
        except LLMError as exc:
            self._agree_excluded += 1
            reason = "repeated 429" if "rate limited" in str(exc) else str(exc)
            print(
                f"chunk {chunk_no}: model agreement skipped ({reason}), keeping first model",
                file=sys.stderr,
            )
            return words

        first_lang = _detected_language(payload)
        second_lang = _detected_language(other_payload)
        if not first_lang or not second_lang or first_lang != second_lang:
            self._agree_excluded += 1
            return words

        first = [normalise_token(w.w) for w in words]
        second = [normalise_token(w.w) for w in other_words]
        first_flags = [False] * len(words)
        second_flags = [False] * len(other_words)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, first, second, autojunk=False
        ).get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    first_flags[i1 + offset] = True
                    second_flags[j1 + offset] = True

        first_prob = _mean_logprob(payload)
        second_prob = _mean_logprob(other_payload)
        use_second = second_prob is not None and (
            first_prob is None or second_prob > first_prob
        )
        chosen = other_words if use_second else words
        flags = second_flags if use_second else first_flags
        for word, flag in zip(chosen, flags):
            word.agree = flag
        self._agree_chunks += 1
        self._agree_words += len(flags)
        self._agree_matches += sum(flags)
        return chosen

    @staticmethod
    def _wait_s(response_headers: dict[str, str], attempt: int) -> float:
        lowered = {str(k).lower(): str(v) for k, v in (response_headers or {}).items()}
        try:
            wait = float(lowered["retry-after"])
        except (KeyError, ValueError):
            wait = 2.0**attempt
        return min(max(wait, 0.0), MAX_WAIT_S)

    def _request(
        self, data: bytes, language: str | None = None, model: str | None = None
    ) -> list[Word]:
        return self._request_payload(data, language, model)[1]

    def _request_payload(
        self, data: bytes, language: str | None = None, model: str | None = None
    ) -> tuple[dict, list[Word]]:
        if len(data) > MAX_UPLOAD_BYTES:
            raise LLMError(
                f"audio piece is {len(data) / 1e6:.0f} MB, over Groq's free upload limit; "
                "use a smaller --chunk-s"
            )
        fields = [
            ("model", model or self.model),
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
            ("timestamp_granularities[]", "segment"),  # segment avg_logprob for Indic comparison
            ("temperature", "0"),
        ]
        forced = language if language is not None else self.language
        if forced:
            fields.append(("language", forced))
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
                    payload = json.loads(text)
                    return payload, parse_words(payload)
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