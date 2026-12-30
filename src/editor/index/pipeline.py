## WHY: Build one index that every tool can read as text
## WHAT: Probes, transcribes, detects silences/fillers and fills transcript gaps
## RAISES: transcriber/ffprobe errors for missing or unreadable media
## CHANGE HERE: Which analyses run and how their outputs are combined
"""Index builder: probe, optional ASR, silences, fillers.

Done: duration probe, ffmpeg or VAD silences, ASR through any Transcriber,
filler detection from the transcript.

Next steps, in order:
1. Measure ASR timing and filler recall on a labeled clip set.
2. Add shot detection (TransNetV2, PySceneDetect as CPU fallback).
3. Add speaker diarization and subject tracking.
4. Add lazy VLM shot captions and embeddings.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from typing import Protocol

from ..text import visible_len
from .fillers import HESITATIONS
from .fillers import detect_fillers as _detect_fillers_by_kind
from .schema import AudioClass, Filler, MediaIndex, Span, Word
from .silence import detect_silences

FILLER_WORDS = frozenset(HESITATIONS["en"])


class Transcriber(Protocol):
    def transcribe(self, path: str) -> list[Word]:
        """Return word-level timestamps for the audio in `path`."""
        ...


def probe_duration(path: str, ffprobe: str = "ffprobe") -> float:
    out = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def _norm(token: str) -> str:
    return token.strip().lower().strip(".,!?;:\"'")


_REPEATED_CHAR_RE = re.compile(r"(.)\1{7,}")


def _is_junk_token(token: str) -> bool:
    # Visible length ignores Indic vowel signs / viramas (Mn, Mc, Me) and ZWJ, so long
    # Telugu/Hindi words are not dropped by raw code-point count.
    return visible_len(token) > 40 or bool(_REPEATED_CHAR_RE.search(token))


def clean_words(words: list[Word]) -> list[Word]:
    """Remove Whisper's looping hallucinations from a transcript.

    - a token with visible length > 40 (or a repeated-character glitch) is junk, drop it
    - the same word repeated more than 3 times in a row keeps only 3
    - a 2-4 word phrase repeated 3+ times in a row keeps only 2 copies
    """
    words = [w for w in words if not _is_junk_token(w.w)]

    out: list[Word] = []
    run = 0
    for w in words:
        if out and _norm(w.w) == _norm(out[-1].w):
            run += 1
            if run >= 3:
                continue
        else:
            run = 0
        out.append(w)

    changed = True
    while changed:
        changed = False
        for n in (4, 3, 2):
            i = 0
            while i + 3 * n <= len(out):
                grams = [[_norm(x.w) for x in out[i + k * n : i + (k + 1) * n]] for k in range(3)]
                if grams[0] == grams[1] == grams[2]:
                    j = i + 2 * n
                    while j + n <= len(out) and [_norm(x.w) for x in out[j : j + n]] == grams[0]:
                        j += n
                    del out[i + 2 * n : j]
                    changed = True
                i += 1
    return out


def detect_fillers(words: list[Word]) -> list[Filler]:
    """Detect English/Hindi/Telugu hesitations and opt-in markers (sets Filler.kind)."""
    return _detect_fillers_by_kind(words)


def tidy_word_times(
    words: list[Word], silences: list[Span]
) -> tuple[list[Word], int, int]:
    """Clamp word ends at silence starts and remove overlaps between words.

    Returns (words, clamped, trimmed). Only called while building an index, so
    old index JSON files are never rewritten on load.
    """
    clamped = 0
    for w in words:
        starts = [sp.s for sp in silences if w.s < sp.s < w.e]
        if starts:
            end = min(starts)
            if end - w.s >= 0.1 and end < w.e:
                w.e = end
                clamped += 1

    out: list[Word] = []
    trimmed = 0
    for w in words:
        while out and w.s < out[-1].e:
            prev = out[-1]
            trimmed += 1
            if w.s - prev.s >= 0.04:
                prev.e = w.s
            else:
                out.pop()
        out.append(w)
    return out, clamped, trimmed


def subtract_spans(base: list[Span], cut: list[Span]) -> list[Span]:
    """Remove every `cut` interval from `base`, keeping the leftover pieces."""
    out: list[Span] = []
    for sp in base:
        parts = [(sp.s, sp.e)]
        for c in cut:
            nxt: list[tuple[float, float]] = []
            for a, b in parts:
                if c.e <= a or c.s >= b:
                    nxt.append((a, b))
                else:
                    if c.s > a:
                        nxt.append((a, min(c.s, b)))
                    if c.e < b:
                        nxt.append((max(c.e, a), b))
            parts = nxt
        out.extend(Span(s=a, e=b) for a, b in parts if b > a)
    return out


def _audio_classes_from_items(items, duration: float) -> list[AudioClass]:
    parsed: list[AudioClass] = []
    for item in items or []:
        if isinstance(item, dict):
            s, e, lab = item["start"], item["end"], item["label"]
            conf = float(item.get("conf", 0.0))
        else:
            s, e, lab = item
            conf = 0.0
        s, e = max(0.0, float(s)), min(duration, float(e))
        if e > s:
            parsed.append(AudioClass(s=s, e=e, label=str(lab), conf=conf))
    return sorted(parsed, key=lambda c: (c.s, c.e))


def build_index(
    source_id: str,
    path: str,
    transcriber: Transcriber | None = None,
    *,
    use_vad: bool = False,
    audio_classifier=None,
    cache=None,
    cache_params: dict | None = None,
    jobs: int = 1,
) -> MediaIndex:
    """Build a MediaIndex. Optional `cache` (editor.index.cache module-like) stores stage outputs."""
    from concurrent.futures import ThreadPoolExecutor

    duration = probe_duration(path)
    media_hash = None
    cp = dict(cache_params or {})

    def _get(stage, params):
        nonlocal media_hash
        if cache is None:
            return None
        if media_hash is None:
            media_hash = cache.file_sha256(path)
        return cache.get(cache.cache_root(), cache.make_key(media_hash=media_hash, stage=stage, params=params))

    def _put(stage, params, value):
        nonlocal media_hash
        if cache is None:
            return
        if media_hash is None:
            media_hash = cache.file_sha256(path)
        cache.put(cache.cache_root(), cache.make_key(media_hash=media_hash, stage=stage, params=params), value)

    def run_asr():
        params = {"v": 1, "duration": duration, **cp.get("asr", {"enabled": bool(transcriber)})}
        cached = _get("asr", params)
        if cached is not None:
            return [Word(**w) for w in cached]
        words_out = clean_words(transcriber.transcribe(path)) if transcriber else []
        _put("asr", params, [w.model_dump() for w in words_out])
        return words_out

    def run_silences():
        params = {"v": 1, "duration": duration, "use_vad": use_vad, "noise_db": -30.0 if use_vad else -35.0, "min_s": 0.4}
        cached = _get("silences", params)
        if cached is not None:
            return [Span(**s) for s in cached]
        if use_vad:
            from .silence import intersect_spans
            from .vad import detect_silences_vad
            sil = intersect_spans(
                detect_silences_vad(path, duration), detect_silences(path, duration, noise_db=-30.0)
            )
        else:
            sil = detect_silences(path, duration)
        _put("silences", params, [s.model_dump() for s in sil])
        return sil

    def run_audio():
        params = {"v": 1, "duration": duration, **cp.get("audio_classes", {"enabled": bool(audio_classifier)})}
        cached = _get("audio_classes", params)
        if cached is not None:
            return cached
        items = audio_classifier(path) if audio_classifier is not None else []
        # normalize to dicts for cache stability
        norm = []
        for item in items:
            if isinstance(item, dict):
                norm.append({"start": float(item["start"]), "end": float(item["end"]), "label": str(item["label"]), "conf": float(item.get("conf", 0.0))})
            else:
                s, e, lab = item
                norm.append({"start": float(s), "end": float(e), "label": str(lab), "conf": 0.0})
        _put("audio_classes", params, norm)
        return norm

    want_audio = audio_classifier is not None
    max_workers = max(1, int(jobs or 1))
    # ASR and silence/VAD are independent; audio classes also independent.
    tasks = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        tasks["asr"] = ex.submit(run_asr)
        tasks["sil"] = ex.submit(run_silences)
        if want_audio:
            tasks["audio"] = ex.submit(run_audio)
        words = tasks["asr"].result()
        silences = tasks["sil"].result()
        audio_items = tasks["audio"].result() if want_audio else []

    audio_classes = _audio_classes_from_items(audio_items, duration)
    music = [c for c in audio_classes if c.label == "music"]
    if music:
        silences = subtract_spans(silences, music)

    words, clamped, trimmed = tidy_word_times(words, silences)
    if clamped or trimmed:
        print(
            f"word timings: clamped {clamped} at silences, trimmed {trimmed} overlaps",
            file=sys.stderr,
        )

    return MediaIndex(
        source_id=source_id,
        duration_s=duration,
        words=words,
        silences=silences,
        audio_classes=audio_classes,
        fillers=detect_fillers(words),
    )


def transcript_gap(index: MediaIndex) -> tuple[float, float] | None:
    """(last word end, seconds of sound after it) when the transcript seems to stop early."""
    if not index.words:
        return None
    last = max(w.e for w in index.words)
    sound = index.duration_s - last
    for sp in index.silences:
        sound -= max(0.0, min(sp.e, index.duration_s) - max(sp.s, last))
    return (last, sound) if sound > 8.0 else None