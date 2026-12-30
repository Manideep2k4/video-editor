## WHY: Feed detectors sampled frames without writing temp files
## WHAT: Uses ffmpeg to yield scaled RGB VideoFrames at a chosen fps
## RAISES: ffprobe/ffmpeg errors for unreadable or audio-only inputs
## CHANGE HERE: Sampling rate, scaling and ffmpeg arguments
"""Decode a few RGB frames per second with ffmpeg, without writing temp files."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path

from .base import VideoFrame


def scaled_size(
    path: str | Path, *, width: int, ffprobe: str = "ffprobe"
) -> tuple[int, int]:
    """Keep the source aspect ratio when scaling to `width` (even height)."""
    done = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path),
        ],
        capture_output=True,
        text=True, check=False,
    )
    try:
        sw, sh = (int(v) for v in done.stdout.strip().replace(",", " ").split()[:2])
    except (ValueError, StopIteration):
        return width, width
    if sw <= 0 or sh <= 0:
        return width, width
    height = max(2, round((sh * width / sw) / 2) * 2)
    return width, height


def iter_video_frames(
    path: str | Path,
    *,
    fps: float = 2.0,
    width: int = 640,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
) -> Iterator[VideoFrame]:
    """Yield sampled RGB frames. Raises RuntimeError if ffmpeg cannot decode."""
    try:
        import numpy as np
    except ImportError as exc:  # both OpenCV and MediaPipe bring numpy
        raise RuntimeError("numpy is needed to read video frames") from exc

    if fps <= 0 or width < 2:
        raise ValueError("fps and width must be positive")
    w, h = scaled_size(path, width=width, ffprobe=ffprobe)
    cmd = [
        ffmpeg, "-v", "error", "-i", str(path), "-an",
        "-vf", f"fps={fps:g},scale={w}:{h}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    frame_bytes = w * h * 3
    index = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            rgb = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
            yield VideoFrame(t=index / fps, rgb=rgb)
            index += 1
    finally:
        proc.stdout.close()
        detail = proc.stderr.read().decode("utf-8", errors="replace")
        proc.stderr.close()
        code = proc.wait()
        if code != 0 and index == 0:
            raise RuntimeError(f"ffmpeg could not read frames: {detail[-400:]}")
