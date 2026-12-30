## WHY: ffprobe stream width/height are coded pixels and ignore display rotation metadata
## WHAT: Computes rotation-aware (display_width, display_height, rotation) from stream dicts or ffprobe
## RAISES: KeyError/ValueError/TypeError from stream_display_size on invalid dims; probe_display_size returns Nones
## CHANGE HERE: Rotation source precedence (side_data_list before tags.rotate) or ffprobe entries
"""Rotation-aware display dimensions for video sources.

ffmpeg auto-rotates frames when decoding/transcoding unless `-noautorotate` is
passed, so EDL `Source.width`/`height` and frame scaling must use display pixels
(swapping width/height for +-90/270 degree rotations).
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def stream_rotation(stream: Mapping[str, Any]) -> int:
    """Rotation in degrees normalised to [0, 360): side_data_list wins over tags.rotate."""
    raw: Any = None
    side_data = stream.get("side_data_list")
    if isinstance(side_data, list):
        for entry in side_data:
            if isinstance(entry, Mapping) and entry.get("rotation") is not None:
                raw = entry["rotation"]
                break
    if raw is None:
        tags = stream.get("tags")
        if isinstance(tags, Mapping):
            for key, value in tags.items():
                if str(key).lower() == "rotate" and value is not None:
                    raw = value
                    break
    try:
        deg = float(raw)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(deg):
        return 0
    return round(deg) % 360


def stream_display_size(stream: Mapping[str, Any]) -> tuple[int, int, int]:
    """(display_width, display_height, rotation) for one ffprobe stream dict."""
    w, h = int(stream["width"]), int(stream["height"])
    if w <= 0 or h <= 0:
        raise ValueError(f"invalid video dimensions {w}x{h}")
    rot = stream_rotation(stream)
    if rot % 180 == 90:
        w, h = h, w
    return w, h, rot


def probe_display_size(
    path: str | Path, *, ffprobe: str = "ffprobe"
) -> tuple[int | None, int | None, int]:
    """(display_width, display_height, rotation) via ffprobe; (None, None, 0) when unavailable."""
    try:
        done = subprocess.run(
            [
                ffprobe, "-v", "error", "-select_streams", "v:0",
                "-show_entries",
                "stream=width,height:stream_side_data=rotation:stream_tags=rotate",
                "-of", "json", str(path),
            ],
            capture_output=True, text=True, check=False,
        )
        if done.returncode != 0 or not (done.stdout or "").strip():
            return None, None, 0
        data = json.loads(done.stdout)
        streams = data.get("streams") or []
        stream = next(
            (s for s in streams if isinstance(s, dict) and s.get("width") is not None),
            None,
        )
        if stream is None:
            return None, None, 0
        return stream_display_size(stream)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        return None, None, 0
