"""Turn an EDL into one ffmpeg command.

Known limits (TODO): no transitions;
no subject-tracked crop paths yet (a clip may carry one static Crop); captions
are burned in from an SRT file when `srt_path` is given and need an ffmpeg build
with libass.
"""

from __future__ import annotations

from ..edl import Edl

RESOLUTION = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080)}


def output_size(edl: Edl) -> tuple[int, int]:
    """Frame size for the chosen aspect, never larger than the source.

    Upscaling a small phone video to 1080x1920 adds no detail but multiplies the
    bits, which made edited files bigger than the originals.
    """
    full_w, full_h = RESOLUTION[edl.output.aspect]
    known = [(s.width, s.height) for s in edl.sources if s.width and s.height]
    if not known:
        return full_w, full_h
    long_edge = min(max(full_w, full_h), max(max(w, h) for w, h in known))
    if edl.output.aspect == "1:1":
        side = min(1080, min(min(w, h) for w, h in known))
        return side - side % 2, side - side % 2
    ratio_w, ratio_h = (9, 16) if edl.output.aspect == "9:16" else (16, 9)
    if ratio_h > ratio_w:  # portrait: the long edge is the height
        height = long_edge
        width = round(height * ratio_w / ratio_h)
    else:
        width = long_edge
        height = round(width * ratio_h / ratio_w)
    return width - width % 2, height - height % 2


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

    width, height = output_size(edl)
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
        source = edl.sources[i]
        if source.has_audio:
            a = f"[{i}:a]atrim=start={c.start:.3f}:end={c.end:.3f},asetpts=PTS-STARTPTS"
            if c.speed != 1.0:
                a += f",atempo={c.speed:g}"  # validator keeps speed within atempo's 0.5-2.0
            # concat needs every piece in the same audio format
            a += f",aformat=sample_rates=48000:channel_layouts=stereo[a{n}]"
        else:
            seconds = (c.end - c.start) / c.speed
            a = (
                f"anullsrc=r=48000:cl=stereo,atrim=duration={seconds:.3f},"
                f"asetpts=PTS-STARTPTS[a{n}]"
            )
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
        "23",
        "-c:a",
        "aac",
        output_path,
    ]
    return cmd