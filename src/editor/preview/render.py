## WHY: Make verification fast enough to run on every render
## WHAT: Renders a low-resolution, 2 fps proxy of an EDL
## RAISES: ffmpeg build errors from render.build_command
## CHANGE HERE: Proxy scale/fps only; keep command logic in render
"""Render a low-resolution proxy of an EDL for cheap verification."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..edl import Edl
from ..render import build_command
from .inspect import probe_media, scan_video
from .schema import PreviewResult


def render_preview(
    edl: Edl,
    path: str | Path,
    *,
    fps: int = 2,
    long_edge: int = 360,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
) -> PreviewResult:
    """Render a 1-2 fps proxy. Raises RuntimeError if ffmpeg fails."""
    if not edl.clips:
        raise ValueError("cannot render an empty timeline")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_command(
        edl,
        str(out),
        fps=fps,
        max_long_edge=long_edge,
        preset="ultrafast",
        crf=28,
        ffmpeg=ffmpeg,
    )
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        detail = "\n".join(line for line in done.stderr.splitlines() if line.strip())[-600:]
        raise RuntimeError(f"preview render failed: {detail}")

    meta = probe_media(out, ffprobe)
    scan = scan_video(
        out, ffmpeg, has_audio=meta["has_audio"], duration_s=meta["duration_s"]
    )
    return PreviewResult(path=str(out), **meta, **scan)
