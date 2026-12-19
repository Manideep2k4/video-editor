"""Silence detection with ffmpeg's silencedetect filter: no ML, real signal."""

from __future__ import annotations

import re
import subprocess

from .schema import Span

_START = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_END = re.compile(r"silence_end:\s*(-?\d+(?:\.\d+)?)")


def parse_silencedetect(stderr: str, duration_s: float) -> list[Span]:
    """Parse ffmpeg silencedetect log lines into spans.

    A silence that starts but never ends (runs to the end of the file) is closed
    at duration_s.
    """
    spans: list[Span] = []
    open_start: float | None = None
    for line in stderr.splitlines():
        m = _START.search(line)
        if m:
            open_start = max(0.0, float(m.group(1)))
            continue
        m = _END.search(line)
        if m and open_start is not None:
            end = min(duration_s, float(m.group(1)))
            if end > open_start:
                spans.append(Span(s=open_start, e=end))
            open_start = None
    if open_start is not None and duration_s > open_start:
        spans.append(Span(s=open_start, e=duration_s))
    return spans


def detect_silences(
    path: str,
    duration_s: float,
    noise_db: float = -35.0,
    min_s: float = 0.4,
    ffmpeg: str = "ffmpeg",
) -> list[Span]:
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostats",
        "-i",
        path,
        "-vn",
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_s}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg silencedetect failed: {proc.stderr[-500:]}")
    return parse_silencedetect(proc.stderr, duration_s)
