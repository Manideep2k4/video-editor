## WHY: Catch obvious render failures cheaply before final encoding
## WHAT: Runs ffprobe/ffmpeg signal checks and returns Finding-ready data
## RAISES: no raises; tool failures are recorded as warnings/errors in data
## CHANGE HERE: Signal filters, clip-aware thresholds and finding codes
"""ffprobe/ffmpeg signal checks on a cheap proxy render.

Findings are plain dictionaries so the preview package never imports the agent
layer. ``editor.agent.verify`` converts them into its Finding model. No model
calls and no image understanding are used here.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from ..edl import Edl
from ..media_probe import stream_display_size
from ..render import program_cues
from .schema import PreviewResult

FREEZE_MIN_S = 0.5
BLACK_MIN_S = 0.5
DURATION_TOLERANCE_S = 0.25


def duration_tolerance(clips: int, preview_fps: float) -> float:
    """Allow more drift for timelines with many short clips at a low proxy fps."""
    return max(DURATION_TOLERANCE_S, clips * 0.5 / (preview_fps or 2.0))


def freeze_min(preview_fps: float) -> float:
    """At 2 fps a freeze must last at least 2 seconds to count as a defect."""
    return 2.0 * (1.0 / (preview_fps or 2.0)) * 2


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False)


def _pairs(
    text: str, start: str, end: str, end_default: float | None = None
) -> list[list[float]]:
    starts = [float(x) for x in re.findall(rf"{start}:\s*([\d.]+)", text)]
    ends = [float(x) for x in re.findall(rf"{end}:\s*([\d.]+)", text)]
    if end_default is not None and len(starts) > len(ends):
        ends.append(end_default)  # a freeze/black span can run to the end of the file
    return [[s, e] for s, e in zip(starts, ends) if e > s]


def probe_media(path: str | Path, ffprobe: str = "ffprobe") -> dict:
    """Duration, dimensions, frame count and audio presence via ffprobe."""
    out = _run(
        [
            ffprobe, "-v", "error", "-show_entries",
            "format=duration:stream=codec_type,width,height,nb_frames:stream_side_data=rotation:stream_tags=rotate",
            "-of", "json", str(path),
        ]
    )
    data = json.loads(out.stdout) if out.returncode == 0 and out.stdout.strip() else {}
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    try:
        w, h, _rot = stream_display_size(video) if video else (0, 0, 0)
    except (KeyError, TypeError, ValueError):
        w, h = 0, 0
    return {
        "duration_s": float(data.get("format", {}).get("duration") or 0.0),
        "width": w,
        "height": h,
        "frames": int(video.get("nb_frames") or 0),
        "has_audio": audio is not None,
    }


def scan_video(
    path: str | Path,
    ffmpeg: str = "ffmpeg",
    *,
    has_audio: bool = True,
    duration_s: float | None = None,
) -> dict:
    """Freeze, black-span and audio-level checks. Failures become empty spans."""
    info: dict = {"frozen_spans": [], "black_spans": [], "mean_volume_db": None, "scan_error": None}
    scan = _run(
        [
            ffmpeg, "-hide_banner", "-nostats", "-i", str(path),
            "-vf", (
                f"freezedetect=n=0.003:d={FREEZE_MIN_S},"
                f"blackdetect=d={BLACK_MIN_S}:pix_th=0.10"
            ),
            "-an", "-f", "null", "-",
        ]
    )
    if scan.returncode == 0:
        info["frozen_spans"] = _pairs(
            scan.stderr, "freeze_start", "freeze_end", duration_s
        )
        info["black_spans"] = _pairs(
            scan.stderr, "black_start", "black_end", duration_s
        )
    else:
        info["scan_error"] = scan.stderr[-300:]

    if has_audio:
        level = _run(
            [
                ffmpeg, "-hide_banner", "-nostats", "-i", str(path),
                "-af", "volumedetect", "-vn", "-f", "null", "-",
            ]
        )
        match = re.search(r"mean_volume:\s*(-?[\d.]+|-?inf) dB", level.stderr)
        if match:
            try:
                info["mean_volume_db"] = float(match.group(1))
            except ValueError:
                pass
    return info


def inspect_preview(
    edl: Edl,
    path: str | Path,
    *,
    preview: PreviewResult | None = None,
    preview_fps: float = 2.0,
    final_frozen_spans: list[list[float]] | None = None,
    tolerance_s: float | None = None,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
) -> list[dict]:
    """Return warning findings about the proxy render. Never raises on bad media."""
    if preview is None:
        meta = probe_media(path, ffprobe)
        scan = scan_video(
            path, ffmpeg, has_audio=meta["has_audio"], duration_s=meta["duration_s"]
        )
        preview = PreviewResult(path=str(path), **meta, **scan)

    tolerance = (
        tolerance_s
        if tolerance_s is not None
        else duration_tolerance(len(edl.clips), preview_fps)
    )
    found: list[dict] = []

    def add(code: str, message: str) -> None:
        found.append({"severity": "warn", "code": code, "message": message})

    if abs(preview.duration_s - edl.duration_s) > tolerance:
        add(
            "render_duration_mismatch",
            f"preview is {preview.duration_s:.2f}s but the timeline is {edl.duration_s:.2f}s",
        )

    minimum = freeze_min(preview_fps)
    candidate_spans = []
    for span in preview.frozen_spans:
        long_enough = span[1] - span[0] >= minimum
        in_final = any(
            span[0] <= final[1] and final[0] <= span[1]
            for final in (final_frozen_spans or [])
        )
        if long_enough or in_final:
            candidate_spans.append(span)
    frozen = max([e - s for s, e in candidate_spans] or [0.0])
    if frozen >= FREEZE_MIN_S:
        add("frozen_preview", f"preview has a frozen stretch of {frozen:.1f}s")
    black = max([e - s for s, e in preview.black_spans] or [0.0])
    if black >= BLACK_MIN_S:
        add("black_frame", f"preview has a black stretch of {black:.1f}s")
    if not preview.has_audio:
        add("missing_audio", "the preview has no audio stream")

    for start, end, _ in program_cues(edl):
        if start < -tolerance or end > preview.duration_s + tolerance:
            add(
                "caption_out_of_range",
                f"a caption ends at {end:.2f}s but the preview is only {preview.duration_s:.2f}s",
            )
            break
    return found
