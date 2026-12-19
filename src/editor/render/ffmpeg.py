"""Turn an EDL into one ffmpeg command.

Known limits (TODO): every source must have an audio stream; no transitions;
no subject-tracked crop paths yet (a clip may carry one static Crop); captions
are burned in from an SRT file when `srt_path` is given and need an ffmpeg build
with libass.
"""

from __future__ import annotations

from ..edl import Edl

RESOLUTION = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080)}


def _escape_filter_path(path: str) -> str:
    return path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def build_command(
    edl: Edl,
    output_path: str,
    *,
    srt_path: str | None = None,
    fps: int = 30,
    ffmpeg: str = "ffmpeg",
) -> list[str]:
    if not edl.clips:
        raise ValueError("cannot render an empty timeline")

    width, height = RESOLUTION[edl.output.aspect]
    index_of = {s.id: i for i, s in enumerate(edl.sources)}

    cmd = [ffmpeg, "-y"]
    for s in edl.sources:
        cmd += ["-i", s.path]

    parts: list[str] = []
    for n, c in enumerate(edl.clips):
        i = index_of[c.source_id]
        v = (
            f"[{i}:v]trim=start={c.start:.3f}:end={c.end:.3f},"
            f"setpts=(PTS-STARTPTS)/{c.speed:g}"
        )
        if c.crop:
            v += (
                f",crop=iw*{c.crop.w:g}:ih*{c.crop.h:g}"
                f":iw*{c.crop.x:g}:ih*{c.crop.y:g}"
            )
        # Fill the output frame with a centered crop, then force a constant frame rate.
        v += (
            f",scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1,fps={fps}[v{n}]"
        )
        a = f"[{i}:a]atrim=start={c.start:.3f}:end={c.end:.3f},asetpts=PTS-STARTPTS"
        if c.speed != 1.0:
            a += f",atempo={c.speed:g}"  # validator keeps speed within atempo's 0.5-2.0
        a += f"[a{n}]"
        parts += [v, a]

    labels = "".join(f"[v{n}][a{n}]" for n in range(len(edl.clips)))
    parts.append(f"{labels}concat=n={len(edl.clips)}:v=1:a=1[v][a]")

    video_label = "[v]"
    if srt_path:
        parts.append(f"[v]subtitles='{_escape_filter_path(srt_path)}'[vout]")
        video_label = "[vout]"

    cmd += [
        "-filter_complex",
        ";".join(parts),
        "-map",
        video_label,
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-c:a",
        "aac",
        output_path,
    ]
    return cmd
