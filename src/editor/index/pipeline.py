"""Index builder. Silence detection is real; ASR and shots are plug-in points.

Next steps, in order:
1. Implement a Transcriber (Whisper large-v3-turbo + forced alignment).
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
) -> MediaIndex:
    duration = probe_duration(path)
    words = transcriber.transcribe(path) if transcriber else []
    return MediaIndex(
        source_id=source_id,
        duration_s=duration,
        words=words,
        silences=detect_silences(path, duration),
        fillers=detect_fillers(words),
    )
