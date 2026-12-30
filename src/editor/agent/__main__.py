## WHY: CLI smoke test for the planner and optional render without a UI
## WHAT: Parses intent/index/video/render/cleanup flags and prints steps, findings and EDL
## RAISES: exits 2 with a one-line error for missing/unreadable input, missing ffmpeg/ffprobe or bad config
## CHANGE HERE: CLI flags, optional caption cleanup and printed output
"""Smoke-test the planner from the command line, with no video needed.

    python -m editor.agent "cut the dead air and make it a reel"
    python -m editor.agent "add captions" --verbose        # shows the raw model reply
    python -m editor.agent "tighten it" --index v1.index.json

Uses the planner chosen by the EDITOR_LLM_* environment variables (see
docs/LLM_PLANNER.md). Without them it uses the keyword planner.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from ..cli_errors import (
    FriendlyCliError,
    check_readable_file,
    check_tools_available,
    friendly_error_message,
    one_line,
)
from ..edl import Source, new_edl
from ..index import MediaIndex
from ..index.schema import Filler, Span, Word
from ..llm import ConfigError, client_from_env
from ..media_probe import probe_display_size
from ..render.ffmpeg import QUALITY_PRESETS
from .factory import make_planner
from .loop import run_agent
from .verify import PREVIEW_FINDING_CODES


def _demo_index() -> MediaIndex:
    words = [
        Word(w="So", s=1.0, e=1.2),
        Word(w="um", s=1.3, e=1.5),
        Word(w="today", s=1.6, e=2.0),
        Word(w="we", s=2.1, e=2.2),
        Word(w="build", s=2.3, e=2.7),
        Word(w="this", s=8.0, e=8.3),
        Word(w="works", s=8.4, e=8.8),
    ]
    return MediaIndex(
        source_id="v1",
        duration_s=20.0,
        words=words,
        silences=[Span(s=3.0, e=7.5), Span(s=10.0, e=10.3)],
        fillers=[Filler(s=1.3, e=1.5, type="um")],
    )


def _streams(path: str) -> tuple[bool, bool]:
    """(has_video, has_audio) according to ffprobe JSON (stable across ffmpeg 7/8/9)."""
    import subprocess

    done = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    try:
        data = json.loads(done.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise FriendlyCliError(
            f"cannot parse ffprobe output for '{path}': {one_line(exc.msg, 120)}"
        ) from exc
    streams = data.get("streams") if isinstance(data, dict) else None
    kinds = {s.get("codec_type") for s in (streams or []) if isinstance(s, dict)}
    return "video" in kinds, "audio" in kinds


def _dimensions(path: str) -> tuple[int | None, int | None]:
    """Rotation-aware (display_width, display_height) according to ffprobe."""
    dw, dh, _rot = probe_display_size(path)
    return dw, dh


def _clean_caption_texts(edl) -> None:
    if not edl.captions:
        print("captions: none to clean", file=sys.stderr)
        return
    if not all(hasattr(c, "text") for c in edl.captions):
        print("captions: cleanup skipped (unexpected caption shape)", file=sys.stderr)
        return
    try:
        client = client_from_env()
    except ConfigError as exc:
        print(f"captions: cleanup skipped (no LLM configured: {exc})", file=sys.stderr)
        return
    from .caption_cleanup import clean_captions

    before = [c.text for c in edl.captions]
    after = clean_captions(before, client)
    for caption, text in zip(edl.captions, after):
        caption.text = text
    changed = sum(a != b for a, b in zip(before, after))
    print(
        f"captions: cleaned {changed} of {len(before)} lines (spelling only)",
        file=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    # Transcripts (and therefore verify messages) can contain Telugu/Kannada text.
    # The default Windows console encoding is cp1252 and cannot print it.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(prog="python -m editor.agent", description=__doc__)
    parser.add_argument("intent")
    parser.add_argument("--index", help="a MediaIndex JSON file (default: a built-in demo)")
    parser.add_argument("--video", help="the source video file (needed with --render)")
    parser.add_argument("--render", metavar="OUT.mp4", help="render the edited video to this file")
    parser.add_argument(
        "--quality",
        choices=sorted(QUALITY_PRESETS),
        default="balanced",
        help="final encode quality: fast (CRF 23 veryfast), balanced (CRF 20 medium, default), "
        "high (CRF 18 medium); preview proxies stay fast/low",
    )
    parser.add_argument(
        "--no-burn-captions",
        action="store_true",
        help="write only the .srt file instead of burning captions into the picture",
    )
    parser.add_argument(
        "--caption-font",
        default=None,
        help='font for burned captions; must cover your script (default: "Nirmala UI" on '
        'Windows, which has Telugu and Hindi). Env: EDITOR_CAPTION_FONT',
    )
    parser.add_argument(
        "--no-verify-preview",
        action="store_true",
        help="skip the cheap proxy-render check when --render is used",
    )
    parser.add_argument(
        "--clean-captions", action="store_true",
        help="proofread caption spelling with the configured LLM (off by default; may be wrong)",
    )
    parser.add_argument(
        "--allow-large-cut", action="store_true",
        help="allow cuts that remove over half the video even when not asked for a shorter edit",
    )
    parser.add_argument("--verbose", action="store_true", help="log raw model replies")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        return _run(args)
    except Exception as exc:
        msg = friendly_error_message(exc, input_path=args.video)
        if msg is None:
            raise
        print(f"error: {msg}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    if args.render and not args.video:
        print("error: --render needs --video <the source file>", file=sys.stderr)
        return 2
    if args.index:
        check_readable_file(args.index, "index file")
        raw = Path(args.index).read_text(encoding="utf-8")
        try:
            index = MediaIndex(**json.loads(raw))
        except json.JSONDecodeError as exc:
            raise FriendlyCliError(
                f"cannot parse index file '{args.index}': {one_line(exc.msg, 120)}"
            ) from exc
    else:
        index = _demo_index()
    if args.video:
        check_readable_file(args.video, "input video")
        check_tools_available("ffprobe", *(("ffmpeg",) if args.render else ()))
    has_video, has_audio = _streams(args.video) if args.video else (True, True)
    if args.render and not has_video:
        print(
            f"error: {args.video} has no video stream (it is audio only), so there is no "
            "picture to render. Use a real video file.",
            file=sys.stderr,
        )
        return 2
    disp_w, disp_h = _dimensions(args.video) if args.video else (None, None)
    edl = new_edl(
        [
            Source(
                id=index.source_id,
                path=args.video or "demo.mp4",
                duration_s=index.duration_s,
                has_audio=has_audio,
                width=disp_w,
                height=disp_h,
            )
        ]
    )

    try:
        planner = make_planner()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    result = run_agent(
        args.intent,
        edl,
        {index.source_id: index},
        planner,
        verify_preview=bool(args.render and not args.no_verify_preview),
        allow_large_cut=args.allow_large_cut,
    )
    for w in result.warnings:
        print(f"warning: {w}", file=sys.stderr)
    if args.clean_captions:
        _clean_caption_texts(result.edl)

    print(f"planner:       {result.planner or planner.name}")
    if result.clarification:
        print(f"clarification: {result.clarification}")
    for step in result.steps:
        detail = step.error or step.note
        print(f"step:          {step.tool} {json.dumps(step.params)} -> {step.status} ({detail})")
    if result.repaired:
        print("verify:        the first attempt had problems; a corrected plan replaced it")
    for f in result.findings:
        label = "PROBLEM" if f.severity == "error" else "warning"
        source = "preview" if f.code in PREVIEW_FINDING_CODES or f.code == "preview_render_failed" else "edit"
        print(f"verify:        {source}: {label}: {f.message}")
    idx_hes = sum(1 for f in index.fillers if (f.kind or "hesitation") == "hesitation")
    idx_mark = sum(1 for f in index.fillers if f.kind == "marker")
    print(f"index fillers: {idx_hes} hesitations, {idx_mark} markers")
    print(
        f"timeline:      {edl.duration_s:.1f}s -> {result.edl.duration_s:.1f}s, "
        f"{len(result.edl.clips)} clips, {len(result.edl.captions)} captions, "
        f"aspect {result.edl.output.aspect}"
    )
    if args.render:
        return _render(result.edl, args.render, not args.no_burn_captions, args.caption_font, args.quality)
    return 0


def _render(edl, out: str, burn: bool, font: str | None = None, quality: str = "balanced") -> int:
    import subprocess

    from ..render import build_command, to_srt

    srt_path = None
    if edl.captions:
        srt_path = str(Path(out).with_suffix(".srt"))
        Path(srt_path).write_text(to_srt(edl), encoding="utf-8")
        print(f"captions:      wrote {srt_path}")
    try:
        font = font or os.environ.get("EDITOR_CAPTION_FONT") or (
            "Nirmala UI" if os.name == "nt" else None
        )
        cmd = build_command(
            edl, out, srt_path=srt_path if burn else None, caption_font=font, quality=quality
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("rendering...")
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        lines = [ln for ln in done.stderr.splitlines() if ln.strip()]
        print("ffmpeg failed:\n" + "\n".join(l[:300] for l in lines[:3] + ["..."] + lines[-3:]), file=sys.stderr)
        return 1
    print(f"rendered:      {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())