## WHY: Keep one ffmpeg command as the only bridge from EDL to video
## WHAT: Builds cuts, crops, silence padding, colour grade, audio denoise and caption filters for an EDL
## RAISES: ValueError for unsupported aspect ratios or unsafe paths
## CHANGE HERE: Filter graph, quality presets and output sizing; keep known limits documented
"""Turn an EDL into one ffmpeg command.

Known limits (TODO): no transitions;
no subject-tracked crop paths yet (a clip may carry one static Crop); captions
are burned in from an SRT file when `srt_path` is given and need an ffmpeg build
with libass.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ..edl import Edl
from .grades import GRADES

RESOLUTION = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080)}

# (x264 preset, CRF) chosen from the 30 s CRF x preset matrix (see README).
QUALITY_PRESETS = {
    "fast": ("veryfast", 23),
    "balanced": ("medium", 20),
    "high": ("medium", 18),
}
_LAYOUTS = {1: "mono", 2: "stereo", 4: "quad", 6: "5.1", 8: "7.1"}

# Applied on the final concatenated audio before AAC encode; keeps the native sample rate.
DENOISE_FILTERS = {
    "light": "highpass=f=80,afftdn=nr=8:nf=-30",
    "medium": "highpass=f=80,afftdn=nr=14:nf=-28",
    "strong": "highpass=f=80,afftdn=nr=22:nf=-25",
}


def quality_params(quality: str) -> tuple[str, int]:
    """Return (preset, crf) for a named quality level."""
    try:
        return QUALITY_PRESETS[quality]
    except KeyError:
        raise ValueError(
            f"unknown quality '{quality}' (choose from {', '.join(QUALITY_PRESETS)})"
        ) from None


def _probe_audio(path: str, ffmpeg: str) -> tuple[int, int] | None:
    """(sample_rate, channels) of the first audio stream, or None if unavailable."""
    ffprobe = str(Path(ffmpeg).with_name("ffprobe")) if Path(ffmpeg).name == "ffmpeg" else "ffprobe"
    try:
        done = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=sample_rate,channels", "-of", "json", path],
            capture_output=True,
            text=True,
            timeout=10, check=False,
        )
        stream = json.loads(done.stdout)["streams"][0]
        return int(stream["sample_rate"]), int(stream["channels"])
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
        return None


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
    preset: str | None = None,
    crf: int | None = None,
    quality: str = "balanced",
) -> list[str]:
    if not edl.clips:
        raise ValueError("cannot render an empty timeline")
    q_preset, q_crf = quality_params(quality)
    preset = q_preset if preset is None else preset
    crf = q_crf if crf is None else crf

    width, height = output_size(edl)
    if max_long_edge and max(width, height) > max_long_edge:
        scale = max_long_edge / max(width, height)
        width = max(2, int(width * scale) // 2 * 2)
        height = max(2, int(height * scale) // 2 * 2)
    index_of = {s.id: i for i, s in enumerate(edl.sources)}
    # Keep the source's native sample rate/channels. Only resample when multiple
    # audio sources disagree, and then match the first source instead of 48 kHz stereo.
    probed_audio = {
        s.id: _probe_audio(s.path, ffmpeg) for s in edl.sources if s.has_audio
    }
    known_formats = [f for f in probed_audio.values() if f]
    target_rate, target_channels = known_formats[0] if known_formats else (48000, 2)
    target_layout = _LAYOUTS.get(target_channels, "stereo")
    needs_normalise = len(set(known_formats)) > 1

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
            if needs_normalise:
                rate, channels = probed_audio.get(c.source_id) or (target_rate, target_channels)
                layout = _LAYOUTS.get(channels, "stereo")
                a += f",aformat=sample_rates={rate}:channel_layouts={layout}"
            a += f"[a{n}]"
        else:
            seconds = (c.end - c.start) / c.speed
            a = (
                f"anullsrc=r={target_rate}:cl={target_layout},"
                f"atrim=duration={seconds:.3f},"
                f"asetpts=PTS-STARTPTS[a{n}]"
            )
        parts += [v, a]

    labels = "".join(f"[v{n}][a{n}]" for n in range(len(edl.clips)))
    parts.append(f"{labels}concat=n={len(edl.clips)}:v=1:a=1[v][a]")

    video_label = "[v]"
    grade = edl.output.grade
    if grade:
        if grade not in GRADES:
            raise ValueError(f"unknown colour grade '{grade}'")
        parts.append(f"[v]{GRADES[grade]}[vgraded]")
        video_label = "[vgraded]"
    if srt_path:
        parts.append(
            f"{video_label}subtitles='{_escape_filter_path(srt_path)}':original_size={width}x{height}"
            f"{_fonts_arg(fonts_dir)}:force_style='{_caption_style(caption_font)}'[vout]"
        )
        video_label = "[vout]"

    audio_label = "[a]"
    denoise = getattr(edl.output, "denoise", "off")
    if denoise and denoise != "off":
        if denoise not in DENOISE_FILTERS:
            raise ValueError(f"unknown denoise level '{denoise}'")
        parts.append(f"{audio_label}{DENOISE_FILTERS[denoise]}[aden]")
        audio_label = "[aden]"

    cmd += [
        "-filter_complex",
        ";".join(parts),
        "-map",
        video_label,
        "-map",
        audio_label,
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        output_path,
    ]
    return cmd