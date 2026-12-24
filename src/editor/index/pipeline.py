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
import subprocess
import sys
from typing import Protocol

from .schema import AudioClass, Filler, MediaIndex, Span, Word
from .silence import detect_silences

FILLER_WORDS = {"um", "uh", "umm", "uhh", "erm", "er", "ah", "hmm"}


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


def clean_words(words: list[Word]) -> list[Word]:
    """Remove Whisper's looping hallucinations from a transcript.

    - a token longer than 24 characters is junk, drop it
    - the same word repeated more than 3 times in a row keeps only 3
    - a 2-4 word phrase repeated 3+ times in a row keeps only 2 copies
    """
    words = [w for w in words if len(w.w) <= 24]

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
    fillers = []
    for w in words:
        token = w.w.strip().lower().strip(".,!?;:")
        if token in FILLER_WORDS:
            fillers.append(Filler(s=w.s, e=w.e, type=token))
    return fillers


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


def build_index(
    source_id: str,
    path: str,
    transcriber: Transcriber | None = None,
    *,
    use_vad: bool = False,
    audio_classifier=None,
) -> MediaIndex:
    duration = probe_duration(path)
    words = clean_words(transcriber.transcribe(path)) if transcriber else []

    if use_vad:
        from .silence import intersect_spans
        from .vad import detect_silences_vad

        # Dead air = no speech AND low energy. VAD alone calls singing, laughter and
        # music "silence", which made a party video lose 95% of its length.
        silences = intersect_spans(
            detect_silences_vad(path, duration), detect_silences(path, duration, noise_db=-30.0)
        )
    else:
        silences = detect_silences(path, duration)

    audio_classes: list[AudioClass] = []
    if audio_classifier is not None:
        parsed: list[AudioClass] = []
        for item in audio_classifier(path):
            if isinstance(item, dict):
                s, e, lab = item["start"], item["end"], item["label"]
                conf = float(item.get("conf", 0.0))
            else:
                s, e, lab = item
                conf = 0.0
            s, e = max(0.0, float(s)), min(duration, float(e))
            if e > s:
                parsed.append(AudioClass(s=s, e=e, label=str(lab), conf=conf))
        audio_classes = sorted(parsed, key=lambda c: (c.s, c.e))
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