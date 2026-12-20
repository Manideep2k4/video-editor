## WHY: Keep one ffmpeg command as the only bridge from EDL to video
## WHAT: Builds cuts, crops, silence padding and caption filters for an EDL
## RAISES: ValueError for unsupported aspect ratios or unsafe paths
## CHANGE HERE: Filter graph and output sizing; keep known limits documented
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
    """Largest frame of the target aspect that fits the available source pixels.

    Upscaling adds no detail but multiplies the bits. Taking a source's longest
    edge regardless of the target aspect made a portrait 478x850 clip render as
    850x478 landscape: it upscaled the width and cropped away most of the frame.
    The usable region for a given aspect is min(avail_w, avail_h * aspect).
    """
    full_w, full_h = RESOLUTION[edl.output.aspect]
    aspect = full_w / full_h
    by_id = {s.id: s for s in edl.sources}
    best_w = 0.0
    for c in edl.clips:
        src = by_id.get(c.source_id)
        if src is None or not src.width or not src.height:
            continue
        cw, ch = (c.crop.w, c.crop.h) if c.crop else (1.0, 1.0)
        avail_w, avail_h = src.width * cw, src.height * ch
        best_w = max(best_w, min(avail_w, avail_h * aspect))
    if best_w <= 0:  # source dimensions unknown: keep the preset resolution
        return full_w, full_h
    scale = min(1.0, full_w / best_w, full_h / (best_w / aspect))
    width = max(2, round(best_w * scale))
    width -= width % 2
    height = max(2, round(width / aspect))
    height -= height % 2
    return width, height


def _escape_filter_path(path: str) -> str:
    return path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


ASS_PLAY_RES_Y = 288  # libass scales SRT styles against a virtual 288-line screen


def _caption_style(font: str | None) -> str:
    """ASS style (in virtual-screen units): bold white text, dark outline, above the app UI zone."""
    u = ASS_PLAY_RES_Y
    style = [
        f"FontSize={round(u * 0.050)}",
        "Bold=1",
        "BorderStyle=1",
        "Outline=1",
        "Shadow=0",
        "Alignment=2",
        f"MarginV={round(u * 0.16)}",
        "PrimaryColour=&H00FFFFFF",
        "OutlineColour=&H00000000",
    ]
    if font:
        style.insert(0, f"FontName={font}")
    return ",".join(style)


def _fonts_arg(fonts_dir: str | None) -> str:
    return f":fontsdir='{_escape_filter_path(fonts_dir)}'" if fonts_dir else ""


def build_command(
    edl: Edl,
    output_path: str,
    *,
    srt_path: str | None = None,
    caption_font: str | None = None,
    fonts_dir: str | None = None,
    fps: int = 30,
    ffmpeg: str = "ffmpeg",
    max_long_edge: int | None = None,
    preset: str = "veryfast",
    crf: int = 23,
) -> list[str]:
    if not edl.clips:
        raise ValueError("cannot render an empty timeline")

    width, height = output_size(edl)
    if max_long_edge and max(width, height) > max_long_edge:
        scale = max_long_edge / max(width, height)
        width = max(2, int(width * scale) // 2 * 2)
        height = max(2, int(height * scale) // 2 * 2)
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
        parts.append(
            f"[v]subtitles='{_escape_filter_path(srt_path)}':original_size={width}x{height}"
            f"{_fonts_arg(fonts_dir)}:force_style='{_caption_style(caption_font)}'[vout]"
        )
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
        preset,
        "-crf",
        str(crf),
        "-c:a",
        "aac",
        output_path,
    ]
    return cmd