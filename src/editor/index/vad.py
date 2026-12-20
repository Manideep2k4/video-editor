## WHY: Catch silences that energy thresholds miss at low volume
## WHAT: Converts Silero VAD speech spans into silence Spans
## RAISES: ImportError when the asr extra is missing; backend errors on bad audio
## CHANGE HERE: Speech-to-silence conversion and VAD options
"""Voice-activity-based silences, using the Silero VAD bundled with faster-whisper.

Why have both this and ffmpeg's loudness-based `silencedetect`?
- Loudness treats background noise and music as "not silent". VAD treats
  anything that is not speech as silence, which is usually what "dead air" means
  in a talking-head video.
- VAD can cut too much when the video has music or sound effects you want to
  keep, so it is opt-in.
"""

from __future__ import annotations

import subprocess

from .schema import Span

SAMPLE_RATE = 16_000


def silences_from_speech(
    speech: list[Span], duration_s: float, min_s: float = 0.4
) -> list[Span]:
    """Everything between speech spans that lasts at least `min_s`."""
    silences: list[Span] = []
    cursor = 0.0
    for sp in sorted(speech, key=lambda x: x.s):
        if sp.s - cursor >= min_s:
            silences.append(Span(s=cursor, e=sp.s))
        cursor = max(cursor, sp.e)
    if duration_s - cursor >= min_s:
        silences.append(Span(s=cursor, e=duration_s))
    return silences


def _decode_audio(path: str, ffmpeg: str = "ffmpeg"):
    """16 kHz mono float32 samples, decoded by ffmpeg.

    Done here instead of with faster-whisper's decoder so VAD does not depend on
    the PyAV version that happens to be installed (the two can disagree).
    """
    import numpy as np

    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", path, "-vn", "-ac", "1",
         "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode audio: {proc.stderr[-300:]!r}")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def detect_speech_spans(
    path: str,
    *,
    threshold: float = 0.5,
    min_silence_ms: int = 300,
    speech_pad_ms: int = 100,
) -> list[Span]:
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError as exc:
        raise RuntimeError(
            'VAD needs faster-whisper: pip install -e ".[asr]"'
        ) from exc

    audio = _decode_audio(path)
    options = VadOptions(
        threshold=threshold,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
    )
    return [
        Span(s=t["start"] / SAMPLE_RATE, e=t["end"] / SAMPLE_RATE)
        for t in get_speech_timestamps(audio, options)
    ]


def detect_silences_vad(path: str, duration_s: float, min_s: float = 0.4) -> list[Span]:
    return silences_from_speech(detect_speech_spans(path), duration_s, min_s)
