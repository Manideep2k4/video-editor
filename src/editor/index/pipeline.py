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
from typing import Protocol

from .schema import Filler, MediaIndex, Word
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


def detect_fillers(words: list[Word]) -> list[Filler]:
    fillers = []
    for w in words:
        token = w.w.strip().lower().strip(".,!?;:")
        if token in FILLER_WORDS:
            fillers.append(Filler(s=w.s, e=w.e, type=token))
    return fillers


def build_index(
    source_id: str,
    path: str,
    transcriber: Transcriber | None = None,
    *,
    use_vad: bool = False,
) -> MediaIndex:
    duration = probe_duration(path)
    words = transcriber.transcribe(path) if transcriber else []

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

    return MediaIndex(
        source_id=source_id,
        duration_s=duration,
        words=words,
        silences=silences,
        fillers=detect_fillers(words),
    )