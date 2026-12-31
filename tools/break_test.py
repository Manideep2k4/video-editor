## WHY: Find where indexing/editing/rendering breaks before users do
## WHAT: Runs real CLIs on hostile synthetic fixtures plus offline fakes and EDL edge cases
## RAISES: SystemExit(1) only on internal harness errors; per-case crashes become report rows
## CHANGE HERE: Fixture set, instructions, fake cases and report layout
"""Break-point harness for `python -m editor.index` and `python -m editor.agent`.

Generates synthetic fixtures (ffmpeg lavfi only: testsrc/testsrc2 video, sine/anullsrc
audio; never real speech or music, never downloads anything, never reads `.env` and
never opens network sockets) into a temporary directory, runs both CLIs as real
subprocesses with a 120 s timeout, runs injected-ASR/transport fakes and library EDL
edge cases, and writes `results/break_report.md` (git-ignored).

    python tools/break_test.py            # writes results/break_report.md
    python tools/break_test.py --keep     # keep temp fixtures for debugging
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TIMEOUT_S = 120
RESULT_CLASSES = ("OK", "FRIENDLY_ERROR", "TRACEBACK", "HANG", "SILENT_BAD_OUTPUT")

INSTRUCTIONS = (
    ("cut pauses+captions", "cut the pauses and add captions"),
    ("make it vertical", "make it vertical"),
    ("make it cinematic", "make it cinematic"),
    ("unsupported intent", "make it pop"),
)


@dataclass
class Row:
    case: str
    cls: str
    cause: str


@dataclass
class ProcResult:
    rc: int
    stdout: str
    stderr: str
    elapsed: float
    timed_out: bool = False


@dataclass
class Fixture:
    name: str
    path: Path
    expected_duration: float | None = None
    info: dict[str, Any] = field(default_factory=dict)


WORKDIR_FOR_LABELS: Path | None = None


def clean_labels(text: object) -> str:
    """Replace the random temp workdir path with <tmp> (both slash styles) for readability."""
    s = str(text or "")
    if WORKDIR_FOR_LABELS is not None:
        w = str(WORKDIR_FOR_LABELS)
        s = s.replace(w.replace("/", "\\"), "<tmp>").replace(w, "<tmp>")
        s = s.replace(w.replace("\\", "/"), "<tmp>")
        s = s.replace(w.replace("\\", "\\\\"), "<tmp>")
    s = re.sub(r"(<tmp>[^\s']*)", lambda m: m.group(1).replace("\\", "/"), s)
    while "<tmp>//" in s:
        s = s.replace("<tmp>//", "<tmp>/")
    return s


def one_line(text: object, limit: int = 220) -> str:
    s = " ".join(clean_labels(text).split()).replace("|", "/")
    return s if len(s) <= limit else s[: max(0, limit - 3)].rstrip() + "..."


def tail_line(text: str, limit: int = 180) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return one_line(lines[-1], limit) if lines else ""


def error_line(stderr: str, limit: int = 180) -> str:
    lines = [ln for ln in stderr.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if re.match(r"^(error|config error|indic ASR error|router ASR error|transcript error)\b", ln.strip()):
            return one_line(ln.strip(), limit)
    return tail_line(stderr, limit)


_HANDLED_ERR_RE = re.compile(
    r"^(error: |config error: |indic ASR error: |router ASR error: |transcript error: |--engine indic requires)"
)


def is_handled_error(stderr: str) -> bool:
    """True only for a CLI's handled error block (first line is the error; optional hint follows)."""
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    return bool(lines) and bool(_HANDLED_ERR_RE.match(lines[0]))


def classify_process(rc: int, stdout: str, stderr: str, timed_out: bool = False) -> str:
    """Map a finished subprocess to OK / FRIENDLY_ERROR / TRACEBACK / HANG (pre-output check)."""
    if timed_out:
        return "HANG"
    if "Traceback (most recent call last)" in f"{stdout}\n{stderr}":
        return "TRACEBACK"
    if rc != 0:
        # Unhandled multi-line failure dumps (e.g. _render's 'ffmpeg failed:' + 7 raw lines,
        # exit 1) are crashes, not one-line friendly errors; cause text notes no Python TB.
        return "FRIENDLY_ERROR" if is_handled_error(stderr) else "TRACEBACK"
    return "OK"


def is_traced_exception(exc: BaseException) -> bool:
    """Domain/validation errors vs unexpected exceptions escaping library calls."""
    from pydantic import ValidationError

    from editor.edl import PatchError
    from editor.errors import AsrError

    return not isinstance(exc, (PatchError, ValidationError, AsrError))


def make_offline_env(pythonpath_dir: Path, extra: dict[str, str] | None = None, bare_path: str | None = None) -> dict[str, str]:
    """Minimal environment: no API keys, no EDITOR_LLM_*, .env loading disabled, sockets blocked."""
    keep = (
        "SYSTEMROOT", "SystemRoot", "WINDIR", "ComSpec", "PATHEXT", "TEMP", "TMP",
        "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
        "NUMBER_OF_PROCESSORS", "OS", "PROCESSOR_ARCHITECTURE", "HF_HOME", "TEMP",
    )
    env: dict[str, str] = {k: os.environ[k] for k in keep if k in os.environ}
    env["PATH"] = bare_path if bare_path is not None else os.environ.get("PATH", "")
    env.update({
        "EDITOR_SKIP_DOTENV": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "PYTHONPATH": str(pythonpath_dir),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "NO_COLOR": "1",
    })
    if extra:
        env.update(extra)
    return env


def run_process(
    cmd: list[str],
    env: dict[str, str],
    cwd: Path,
    log_stem: Path,
    timeout: int = TIMEOUT_S,
) -> ProcResult:
    log_stem.parent.mkdir(parents=True, exist_ok=True)
    out_file = log_stem.with_suffix(".stdout.log")
    err_file = log_stem.with_suffix(".stderr.log")
    start = time.monotonic()
    timed_out = False
    with open(out_file, "wb") as fo, open(err_file, "wb") as fe:
        proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, cwd=str(cwd), env=env)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True, timeout=20, check=False,
                )
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait(timeout=20)
    elapsed = time.monotonic() - start
    stdout = out_file.read_bytes().decode("utf-8", errors="replace")
    stderr = err_file.read_bytes().decode("utf-8", errors="replace")
    return ProcResult(proc.returncode, stdout, stderr, elapsed, timed_out)


def ffprobe_json(path: Path) -> dict[str, Any] | None:
    try:
        done = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries",
                "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,sample_rate,channels:stream_side_data=rotation",
                "-of", "json", str(path),
            ],
            capture_output=True, timeout=30, check=False,
        )
        if done.returncode != 0 or not done.stdout.strip():
            return None
        return json.loads(done.stdout.decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return None


def media_duration(path: Path) -> float | None:
    data = ffprobe_json(path)
    if not data:
        return None
    try:
        return float(data["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        return None


def has_video_stream(path: Path) -> bool:
    data = ffprobe_json(path) or {}
    return any(s.get("codec_type") == "video" for s in data.get("streams", []))


def probe_fixture(path: Path) -> dict[str, Any]:
    data = ffprobe_json(path) or {}
    info: dict[str, Any] = {"duration": None, "streams": [], "rotations": []}
    try:
        info["duration"] = float(data.get("format", {}).get("duration"))
    except (KeyError, TypeError, ValueError):
        pass
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            info["streams"].append(
                f"video {s.get('codec_name')} {s.get('width')}x{s.get('height')} "
                f"r={s.get('r_frame_rate')} avg={s.get('avg_frame_rate')}"
            )
            for sd in s.get("side_data_list", []) or []:
                if "rotation" in sd:
                    info["rotations"].append(sd["rotation"])
        elif s.get("codec_type") == "audio":
            info["streams"].append(f"audio {s.get('codec_name')} {s.get('sample_rate')}Hz {s.get('channels')}ch")
    return info


def ffmpeg(cmd_tail: list[str], timeout: int = 120) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", *cmd_tail],
        capture_output=True, timeout=timeout, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"fixture generation failed ({' '.join(cmd_tail[:4])}): "
            f"{one_line(proc.stderr.decode('utf-8', 'replace')[-400:])}"
        )


def build_fixtures(root: Path) -> list[Fixture]:
    fx_dir = root / "fixtures"
    fx_dir.mkdir(parents=True, exist_ok=True)
    v = "testsrc2=size=320x180:rate=25:duration=6"
    # Tone with a 2-3.5 s quiet gap (same audio pattern as tests/conftest.py).
    a = "sine=frequency=440:duration=6,volume=0:enable='between(t,2,3.5)'"
    enc_v = ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    enc_a = ["-c:a", "aac"]

    base = fx_dir / "base_for_cuts.mp4"
    ffmpeg(["-f", "lavfi", "-i", v, "-f", "lavfi", "-i", a, *enc_v, *enc_a, "-t", "6", str(base)])

    paths: dict[str, Path] = {}
    # 1. missing file (intentionally not created)
    paths["missing file"] = fx_dir / "missing.mp4"
    # 2. zero-byte file
    z = fx_dir / "zero_byte.mp4"
    z.write_bytes(b"")
    paths["zero-byte file"] = z
    # 3. truncated mp4 (first 40% of valid mp4 bytes)
    tr = fx_dir / "truncated.mp4"
    raw = base.read_bytes()
    tr.write_bytes(raw[: max(1, int(len(raw) * 0.4))])
    paths["truncated mp4"] = tr
    # 4. audio-only
    ao = fx_dir / "audio_only.m4a"
    ffmpeg(["-f", "lavfi", "-i", a, "-vn", *enc_a, "-t", "6", str(ao)])
    paths["audio-only"] = ao
    # 5. video-only
    vo = fx_dir / "video_only.mp4"
    ffmpeg(["-f", "lavfi", "-i", v, "-an", *enc_v, "-t", "6", str(vo)])
    paths["video-only"] = vo
    # 6. silent audio
    sa = fx_dir / "silent_audio.mp4"
    ffmpeg([
        "-f", "lavfi", "-i", v,
        "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=44100",
        *enc_v, *enc_a, "-t", "6", str(sa),
    ])
    paths["silent audio"] = sa
    # 7. 0.5 s clip
    sh = fx_dir / "short_0_5s.mp4"
    ffmpeg([
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=0.5",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
        *enc_v, *enc_a, "-t", "0.5", str(sh),
    ])
    paths["0.5s clip"] = sh
    # 8. portrait with rotate metadata (display_rotation is an input option in ffmpeg 7+)
    rot_base = fx_dir / "rotate_base.mp4"
    ffmpeg(["-f", "lavfi", "-i", v, "-f", "lavfi", "-i", a, *enc_v, *enc_a, "-t", "6", str(rot_base)])
    rot = fx_dir / "portrait_rotate90.mp4"
    ffmpeg(["-display_rotation:v:0", "90", "-i", str(rot_base), "-c", "copy", str(rot)])
    paths["portrait rotate metadata"] = rot
    # 9. odd dimensions 641x361 (testsrc + yuv444p so 641x361 is not rounded down)
    odd = fx_dir / "odd_641x361.mp4"
    ffmpeg([
        "-f", "lavfi", "-i", "testsrc=size=641x361:rate=25:duration=6,format=yuv444p",
        "-f", "lavfi", "-i", a,
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv444p",
        *enc_a, "-t", "6", str(odd),
    ])
    paths["odd 641x361"] = odd
    # 10. variable frame rate
    vfr = fx_dir / "vfr.mp4"
    ffmpeg([
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=6",
        "-f", "lavfi", "-i", a,
        "-vf", "select='if(lt(n,90),not(mod(n,3)),1)'", "-fps_mode", "vfr",
        *enc_v, *enc_a, "-t", "6", str(vfr),
    ])
    paths["variable frame rate"] = vfr
    # 11. hevc mp4
    hevc = fx_dir / "hevc.mp4"
    ffmpeg([
        "-f", "lavfi", "-i", v, "-f", "lavfi", "-i", a,
        "-c:v", "libx265", "-tag:v", "hvc1", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        *enc_a, "-t", "6", str(hevc),
    ])
    paths["hevc mp4"] = hevc
    # 12. vp9 webm
    vp9 = fx_dir / "vp9.webm"
    ffmpeg([
        "-f", "lavfi", "-i", v, "-f", "lavfi", "-i", a,
        "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-row-mt", "1",
        "-b:v", "0", "-crf", "32", "-c:a", "libopus", "-t", "6", str(vp9),
    ])
    paths["vp9 webm"] = vp9
    # 13. mov
    mov = fx_dir / "clip.mov"
    ffmpeg(["-f", "lavfi", "-i", v, "-f", "lavfi", "-i", a, *enc_v, "-c:a", "pcm_s16le", "-t", "6", str(mov)])
    paths["mov"] = mov
    # 14. path with spaces and non-ASCII characters
    na = fx_dir / "my clip café 日本語.mp4"
    shutil.copyfile(base, na)
    paths["spaces + non-ASCII path"] = na
    # 15. 5 min clip (low-res/low-fps to keep generation and rendering fast)
    five = fx_dir / "long_5min.mp4"
    ffmpeg([
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15:duration=300",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=300",
        *enc_v, *enc_a, "-t", "300", str(five),
    ], timeout=180)
    paths["5 min clip"] = five

    out: list[Fixture] = []
    for name, p in paths.items():
        info = probe_fixture(p)
        out.append(Fixture(name=name, path=p, expected_duration=info["duration"], info=info))
    return out


def check_index_output(idx_path: Path, expected_duration: float | None) -> tuple[str | None, str]:
    """Return (SILENT_BAD_OUTPUT, why) or (None, detail) after a 0-exit index run."""
    if not idx_path.is_file() or idx_path.stat().st_size == 0:
        return "SILENT_BAD_OUTPUT", "index exited 0 but JSON output is missing or zero-byte"
    try:
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        dur = float(data["duration_s"])
    except Exception as exc:  # noqa: BLE001
        return "SILENT_BAD_OUTPUT", f"index JSON unreadable: {one_line(exc)}"
    if dur <= 0:
        return "SILENT_BAD_OUTPUT", f"index duration_s is {dur}"
    if expected_duration is not None and abs(dur - expected_duration) > max(0.5, 0.05 * expected_duration):
        return (
            "SILENT_BAD_OUTPUT",
            f"index duration_s={dur:.2f}s far from source {expected_duration:.2f}s",
        )
    return None, f"duration_s={dur:.2f}s"


def check_render_output(out_path: Path, stdout: str) -> tuple[str | None, str]:
    """Return (SILENT_BAD_OUTPUT, why) or (None, detail) after a 0-exit agent --render run."""
    m = re.search(r"timeline:\s+([\d.]+)s\s*->\s*([\d.]+)s", stdout)
    cap_m = re.search(r"(\d+)\s+captions,\s+aspect\s+(\S+)", stdout)
    expected = float(m.group(2)) if m else None
    detail_edl = f"timeline -> {expected:.2f}s" if expected is not None else "timeline unknown"
    if cap_m:
        detail_edl += f", {cap_m.group(1)} captions, aspect {cap_m.group(2)}"
    if not out_path.is_file() or out_path.stat().st_size == 0:
        return "SILENT_BAD_OUTPUT", f"{detail_edl}, but rendered mp4 missing or zero-byte"
    dur = media_duration(out_path)
    if dur is None or dur <= 0:
        return "SILENT_BAD_OUTPUT", f"{detail_edl}, but rendered mp4 duration is {dur}"
    if not has_video_stream(out_path):
        return "SILENT_BAD_OUTPUT", f"{detail_edl}, but rendered mp4 has no video stream"
    if expected is not None and abs(dur - expected) > max(0.75, 0.15 * expected):
        return (
            "SILENT_BAD_OUTPUT",
            f"rendered duration {dur:.2f}s far from EDL timeline {expected:.2f}s",
        )
    return None, f"{detail_edl}, rendered {dur:.2f}s"


def run_fixture_matrix(
    fixtures: list[Fixture],
    work: Path,
    pythonpath_dir: Path,
    on_row,
) -> None:
    run_cwd = work / "cli_cwd"
    run_cwd.mkdir(parents=True, exist_ok=True)
    logs = work / "logs"
    env = make_offline_env(pythonpath_dir)

    for fx in fixtures:
        tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", fx.name)
        idx_path = work / "indexes" / f"{tag}.index.json"
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        if idx_path.exists():
            idx_path.unlink()

        # 1) Index CLI with --vad (no --asr)
        pr = run_process(
            [sys.executable, "-m", "editor.index", str(fx.path), "--vad", "--no-cache", "-o", str(idx_path)],
            env, run_cwd, logs / f"{tag}_index",
        )
        cls = classify_process(pr.rc, pr.stdout, pr.stderr, pr.timed_out)
        if cls == "OK":
            bad, detail = check_index_output(idx_path, fx.expected_duration)
            if bad:
                cls, cause = bad, f"{detail} (index exit 0)"
            else:
                cause = f"editor.index --vad OK ({detail}, {len(pr.stderr.splitlines())} stderr lines, {pr.elapsed:.1f}s)"
        elif cls == "HANG":
            cause = f"editor.index --vad exceeded {TIMEOUT_S}s timeout"
        elif cls == "TRACEBACK":
            n_err = len([ln for ln in pr.stderr.splitlines() if ln.strip()])
            kind = "Python traceback" if "Traceback (most recent call last)" in pr.stderr else f"{n_err}-line non-friendly stderr (no Python traceback)"
            cause = f"editor.index --vad exit {pr.rc}, {kind}: {tail_line(pr.stderr, 150)}"
        else:
            n_err = len([ln for ln in pr.stderr.splitlines() if ln.strip()])
            one_note = "" if n_err == 1 else f" (NOT strictly one-line: {n_err} stderr lines)"
            cause = f"editor.index --vad exit {pr.rc}{one_note}: {error_line(pr.stderr, 155)}"
        on_row(Row(f"{fx.name} -> editor.index --vad", cls, cause))

        # 2) Edit/render CLI with rule-based planner on 4 instructions
        for short_label, instruction in INSTRUCTIONS:
            out_path = work / "renders" / tag / f"out_{INSTRUCTIONS.index((short_label, instruction))}.mp4"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists():
                out_path.unlink()
            pr = run_process(
                [
                    sys.executable, "-m", "editor.agent", instruction,
                    "--index", str(idx_path), "--video", str(fx.path),
                    "--render", str(out_path), "--quality", "fast",
                ],
                env, run_cwd, logs / f"{tag}_agent_{INSTRUCTIONS.index((short_label, instruction))}",
            )
            cls = classify_process(pr.rc, pr.stdout, pr.stderr, pr.timed_out)
            extra_notes: list[str] = []
            if not idx_path.is_file():
                extra_notes.append("index step produced no JSON (missing --index file)")
            if fx.info.get("rotations"):
                extra_notes.append(f"rotate={fx.info['rotations'][0]} (display dims used by CLI)")
            if pr.timed_out:
                cause = f"editor.agent '{instruction}' exceeded {TIMEOUT_S}s timeout"
            elif cls == "TRACEBACK":
                n_err = len([ln for ln in pr.stderr.splitlines() if ln.strip()])
                if "Traceback (most recent call last)" in pr.stderr:
                    cause = f"agent exit {pr.rc} Python traceback: {tail_line(pr.stderr, 140)}"
                else:
                    cause = f"agent exit {pr.rc}, {n_err}-line raw failure block (NOT a Python traceback, NOT one-line): {error_line(pr.stderr, 130)}"
            elif cls == "FRIENDLY_ERROR":
                n_err = len([ln for ln in pr.stderr.splitlines() if ln.strip()])
                one_note = "" if n_err == 1 else f", NOT strictly one-line ({n_err} stderr lines)"
                cause = f"agent exit {pr.rc}{one_note}: {error_line(pr.stderr, 145)}"
            else:
                bad, detail = check_render_output(out_path, pr.stdout)
                if bad:
                    cls = bad
                    cause = detail
                else:
                    cause = detail
                    if "clarification:" in pr.stdout:
                        extra_notes.append("clarification returned; unedited timeline rendered")
                    prob_m = re.search(r"verify:\s+\S+: PROBLEM:\s+(.+)", pr.stdout)
                    if prob_m:
                        extra_notes.append("unrepaired verify PROBLEM: " + one_line(prob_m.group(1), 115))
                    rej = len(re.findall(r"-> rejected", pr.stdout))
                    if rej:
                        extra_notes.append(f"{rej} tool step(s) rejected")
                    warns = re.findall(r"^warning: (.+)$", pr.stderr, re.MULTILINE)
                    if warns:
                        extra_notes.append(f"stderr warning: {one_line(warns[0], 130)}")
            if extra_notes and cls != "HANG":
                cause = f"{cause} [{'; '.join(extra_notes)}]"
            on_row(Row(f"{fx.name} -> edit/render \"{instruction}\"", cls, one_line(cause, 280)))


def render_edl_check(edl, out_path: Path) -> tuple[str | None, str, int]:
    """Render a library-produced EDL with ffmpeg and run SILENT_BAD_OUTPUT checks."""
    from editor.render import build_command, to_srt
    from editor.text import visible_len

    out_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path = None
    max_line = 0
    if edl.captions:
        srt_path = str(out_path.with_suffix(".srt"))
        srt_text = to_srt(edl)
        Path(srt_path).write_text(srt_text, encoding="utf-8")
        text_lines = [
            ln for ln in srt_text.splitlines()
            if ln.strip() and "-->" not in ln and not ln.strip().isdigit()
        ]
        max_line = max((visible_len(ln) for ln in text_lines), default=0)
    cmd = build_command(
        edl, str(out_path), srt_path=srt_path, caption_font="Nirmala UI", quality="fast"
    )
    proc = subprocess.run(cmd, capture_output=True, timeout=TIMEOUT_S, check=False)
    if proc.returncode != 0:
        return "TRACEBACK", f"ffmpeg render failed rc={proc.returncode}: {one_line(proc.stderr.decode('utf-8', 'replace')[-180:])}", max_line
    dur = media_duration(out_path)
    expected = edl.duration_s
    if not out_path.is_file() or out_path.stat().st_size == 0 or dur is None or dur <= 0:
        return "SILENT_BAD_OUTPUT", f"rendered output missing or zero duration ({dur})", max_line
    if abs(dur - expected) > max(0.75, 0.15 * expected):
        return "SILENT_BAD_OUTPUT", f"rendered {dur:.2f}s far from EDL {expected:.2f}s", max_line
    return None, f"rendered {dur:.2f}s (EDL {expected:.2f}s, {len(edl.captions)} captions, max SRT line {max_line} visible chars)", max_line


def _fresh_edl(duration_s: float, source_path: Path):
    from editor.edl import Source, new_edl

    return new_edl([Source(id="v1", path=str(source_path), duration_s=duration_s, has_audio=True)])


def run_fake_cases(work: Path, pythonpath_dir: Path, env: dict[str, str], run_cwd: Path, on_row) -> None:
    from editor.agent.llm_planner import FallbackPlanner, LLMPlanner
    from editor.agent.loop import run_agent
    from editor.agent.planner import RuleBasedPlanner
    from editor.edl import (
        DeleteRange,
        Patch,
        PatchError,
        Source,
        apply_patch,
        new_edl,
        validate_edl,
    )
    from editor.index import MediaIndex, build_index
    from editor.index.asr_groq import GroqTranscriber
    from editor.index.asr_indic import IndicTranscriber
    from editor.index.pipeline import clean_words
    from editor.index.schema import Span, Word
    from editor.llm import OpenAICompatClient

    # Dedicated 8s fixture: tone with two real silent gaps (2-3s and 5-6s) so cuts/captions both act.
    fx_audio = work / "fixtures_fake" / "fake_tone_gaps.mp4"
    fx_audio.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg([
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=8",
        "-f", "lavfi", "-i",
        "sine=frequency=440:duration=8,volume=0:enable='between(t,2,3)+between(t,5,6)'",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-t", "8", str(fx_audio),
    ])
    fx_dur = media_duration(fx_audio) or 8.0

    class _FakeTranscriber:
        def __init__(self, words: list[Word]):
            self._words = words
            self.calls = 0

        def transcribe(self, path: str) -> list[Word]:
            self.calls += 1
            return [w.model_copy(deep=True) for w in self._words]

    # --- 1. ASR returns no words (injected transcriber) ---
    try:
        t = _FakeTranscriber([])
        idx = build_index("v1", str(fx_audio), t, use_vad=False, cache=None, jobs=1)
        res = run_agent(
            "cut the pauses and add captions", _fresh_edl(fx_dur, fx_audio), {"v1": idx},
            RuleBasedPlanner(),
        )
        bad, detail, _ = render_edl_check(res.edl, work / "fakes" / "asr_empty.mp4")
        if bad:
            on_row(Row("fake: ASR returns no words (injected transcriber)", bad, detail))
        else:
            cap_warned = "no speech found; captions not added" in res.warnings
            on_row(Row(
                "fake: ASR returns no words (injected transcriber)",
                "OK" if cap_warned else "SILENT_BAD_OUTPUT",
                one_line(f"{detail}; cuts={sum(1 for s in res.steps if s.tool == 'cut_silence' and s.status == 'applied')}, captions={len(res.edl.captions)} (zero transcript words), warnings={res.warnings}", 250),
            ))
    except Exception as exc:  # noqa: BLE001
        on_row(Row("fake: ASR returns no words (injected transcriber)", "TRACEBACK" if is_traced_exception(exc) else "FRIENDLY_ERROR", f"raised {type(exc).__name__}: {one_line(exc, 160)}"))

    # --- 2/3. Telugu and Hindi words with very long lines ---
    for label, lang, tokens in (
        (
            "fake: Telugu very long words/lines",
            "te",
            ["తెలుగుభాషాపదాలు", "వాక్యనిర్మాణం", "చాలాపొడవుగలపదం", "సుదీర్ఘశబ్దకోశం", "భాషాశాస్త్రపరిశోధన", "సమాచారసాంకేతికత", "తెలుగుభాషాపదాలువాక్యంచాలాపొడవైనశబ్దం"],
        ),
        (
            "fake: Hindi very long words/lines",
            "hi",
            ["अत्यधिकलंबाशब्दावली", "हिन्दीभाषावाक्यनिर्माण", "सूचनाप्रौद्योगिकीविशेषज्ञ", "पुस्तकालयप्रबंधनप्रणाली", "पर्यावरणसंरक्षणकार्यक्रम", "विद्यालयशिक्षाशिक्षक", "अत्यधिकलंबाअक्षरसमूहशब्दावलीपरीक्षण"],
        ),
    ):
        try:
            raw_words = [
                Word(w=tok, s=0.15 + i * 0.24, e=0.15 + i * 0.24 + 0.22, lang=lang)
                for i, tok in enumerate(tokens)
            ]
            t = _FakeTranscriber(raw_words)
            idx = build_index("v1", str(fx_audio), t, use_vad=False, cache=None, jobs=1)
            from editor.text import visible_len

            kept_set = {w.w for w in clean_words(raw_words)}
            dropped_tokens = [w.w for w in raw_words if w.w not in kept_set]
            dropped_vis = [visible_len(tok) for tok in dropped_tokens]
            res = run_agent(
                "cut the pauses and add captions", _fresh_edl(fx_dur, fx_audio), {"v1": idx},
                RuleBasedPlanner(),
            )
            bad, detail, max_line = render_edl_check(res.edl, work / "fakes" / f"long_{lang}.mp4")
            over_limit = max_line > 32
            note = (
                f"{detail}; clean_words dropped {len(dropped_tokens)}/{len(raw_words)} tokens "
                f"(only >40 visible chars or char glitches; dropped visible lens {dropped_vis}); "
                f"add_captions chunks by words+visible chars and to_srt wraps -> max SRT line {max_line} visible chars (limit 32)"
            )
            cls = bad or ("SILENT_BAD_OUTPUT" if (over_limit or dropped_tokens) else "OK")
            on_row(Row(label, cls, one_line(note, 300)))
        except Exception as exc:  # noqa: BLE001
            on_row(Row(label, "TRACEBACK" if is_traced_exception(exc) else "FRIENDLY_ERROR", f"raised {type(exc).__name__}: {one_line(exc, 160)}"))

    # --- 4. missing .venv-indic (real CLI subprocess with explicit nonexistent python) ---
    missing_py = work / "nonexistent_venv" / "Scripts" / "python.exe"
    indic_out = work / "fakes" / "indic_missing_venv.json"
    pr = run_process(
        [
            sys.executable, "-m", "editor.index", str(fx_audio), "--asr", "--engine", "indic",
            "--language", "te", "--indic-python", str(missing_py), "--no-cache", "-o", str(indic_out),
        ],
        env, run_cwd, work / "logs" / "fake_missing_indic_venv",
    )
    cls = classify_process(pr.rc, pr.stdout, pr.stderr, pr.timed_out)
    n_err_lines = len([ln for ln in pr.stderr.splitlines() if ln.strip()])
    hint_note = "one-line stderr" if n_err_lines == 1 else f"NOT one-line stderr ({n_err_lines} lines)"
    on_row(Row(
        "fake: missing .venv-indic (indic engine CLI)",
        cls,
        one_line(f"exit {pr.rc}, {hint_note}: {error_line(pr.stderr, 130)}", 255),
    ))

    # --- 4b. router bad language configs (real CLI subprocess; no models needed) ---
    for label, langs in (
        ("fake: router --languages te (too few)", "te"),
        ("fake: router --languages te,xx (unsupported)", "te,xx"),
    ):
        out = work / "fakes" / f"router_bad_{re.sub('[^a-z0-9]+', '_', langs)}.json"
        pr = run_process(
            [
                sys.executable, "-m", "editor.index", str(fx_audio), "--asr", "--engine", "router",
                "--languages", langs, "--no-cache", "-o", str(out),
            ],
            env, run_cwd, work / "logs" / f"fake_router_{re.sub('[^a-z0-9]+', '_', langs)}",
        )
        cls = classify_process(pr.rc, pr.stdout, pr.stderr, pr.timed_out)
        n_err_lines = len([ln for ln in pr.stderr.splitlines() if ln.strip()])
        hint_note = "one-line stderr" if n_err_lines == 1 else f"NOT one-line stderr ({n_err_lines} lines)"
        on_row(Row(label, cls, one_line(f"exit {pr.rc}, {hint_note}: {error_line(pr.stderr, 130)}", 255)))

    # --- 5. worker crash (IndicTranscriber worker_cmd fake exiting non-zero) ---
    try:
        crash_cmd = [
            sys.executable, "-c",
            "import sys; sys.stderr.write('simulated worker crash\\n'); sys.exit(3)",
        ]
        t = IndicTranscriber("te", worker_cmd=crash_cmd)
        with mock.patch("editor.index.vad.detect_speech_spans", return_value=[Span(s=0.0, e=2.5)]):
            build_index("v1", str(fx_audio), t, use_vad=False, cache=None, jobs=1)
        on_row(Row(
            "fake: Indic worker crash (worker_cmd exit 3)",
            "SILENT_BAD_OUTPUT",
            "worker exited 3 but build_index returned normally without error",
        ))
    except Exception as exc:  # noqa: BLE001
        from editor.cli_errors import friendly_error_message

        mapped = friendly_error_message(exc)
        is_trace = is_traced_exception(exc)
        one_line_ok = mapped is not None and "\n" not in mapped and "see README ASR engines" in mapped
        on_row(Row(
            "fake: Indic worker crash (worker_cmd exit 3)",
            "FRIENDLY_ERROR" if (not is_trace and one_line_ok) else "TRACEBACK",
            one_line(f"raises {type(exc).__name__} from transcribe() -> mapped by friendly_error_message to 1-line CLI error (exit 2): error: {mapped}", 250),
        ))

    # --- 6a. no API key for Groq ASR (fake transport that must never be called) ---
    net_guard_calls = {"n": 0}

    def must_not_call(*args, **kwargs):
        net_guard_calls["n"] += 1
        raise AssertionError("network transport called in offline fake")

    try:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GROQ_API_KEY", None)
            os.environ.pop("EDITOR_LLM_API_KEY", None)
            t = GroqTranscriber(api_key=None, transport=must_not_call, chunk_s=None)
            build_index("v1", str(fx_audio), t, use_vad=False, cache=None, jobs=1)
        on_row(Row("fake: no API key (Groq ASR, fake transport)", "OK", "unexpectedly succeeded without API key"))
    except Exception as exc:  # noqa: BLE001
        from editor.cli_errors import friendly_error_message

        mapped = friendly_error_message(exc)
        cls = "FRIENDLY_ERROR" if (not is_traced_exception(exc) and mapped) else "TRACEBACK"
        on_row(Row(
            "fake: no API key (Groq ASR, fake transport)",
            cls,
            one_line(f"raises {type(exc).__name__} -> friendly_error_message maps to 1-line error (exit 2): error: {mapped}; transport calls={net_guard_calls['n']} (0 network)", 250),
        ))

    # --- 6b. no API key for LLM planner (real CLI subprocess with EDITOR_LLM_PROVIDER=groq, no keys) ---
    idx_ok = MediaIndex(source_id="v1", duration_s=fx_dur, words=[Word(w="hello", s=0.2, e=0.5)], silences=[Span(s=2.0, e=3.0)])
    idx_ok_path = work / "fakes" / "planner_no_key.index.json"
    idx_ok_path.write_text(idx_ok.model_dump_json(), encoding="utf-8")
    pr = run_process(
        [
            sys.executable, "-m", "editor.agent", "cut the pauses and add captions",
            "--index", str(idx_ok_path), "--video", str(fx_audio),
            "--render", str(work / "fakes" / "planner_no_key.mp4"), "--quality", "fast",
        ],
        make_offline_env(pythonpath_dir, extra={"EDITOR_LLM_PROVIDER": "groq"}),
        run_cwd, work / "logs" / "fake_planner_no_key",
    )
    cls = classify_process(pr.rc, pr.stdout, pr.stderr, pr.timed_out)
    on_row(Row(
        "fake: no API key (LLM planner, CLI env without key)",
        cls,
        one_line(f"agent exit {pr.rc}: {error_line(pr.stderr, 170)} ({len([l for l in pr.stderr.splitlines() if l.strip()])} stderr lines, no network made)", 250),
    ))

    # --- 7a. 429 rate limit on Groq ASR (fake transport returning HTTP 429) ---
    asr_429_calls = {"n": 0}

    def fake_429_asr(url, headers, body, timeout):
        asr_429_calls["n"] += 1
        return (429, {"retry-after": "0"}, '{"error": {"message": "rate limit exceeded"}}')

    try:
        t = GroqTranscriber(
            api_key="fake-offline-key", transport=fake_429_asr,
            max_attempts=2, sleep=lambda _s: None, chunk_s=None,
        )
        build_index("v1", str(fx_audio), t, use_vad=False, cache=None, jobs=1)
        on_row(Row("fake: HTTP 429 (Groq ASR, fake transport)", "SILENT_BAD_OUTPUT", "all requests 429 yet build_index returned OK"))
    except Exception as exc:  # noqa: BLE001
        from editor.cli_errors import friendly_error_message

        mapped = friendly_error_message(exc)
        cls = "FRIENDLY_ERROR" if (not is_traced_exception(exc) and mapped) else "TRACEBACK"
        on_row(Row(
            "fake: HTTP 429 (Groq ASR, fake transport)",
            cls,
            one_line(f"{asr_429_calls['n']} fake 429 responses (sleep stubbed, 0 network) -> {type(exc).__name__} mapped by friendly_error_message to 1-line exit 2: error: {mapped}", 240),
        ))

    # --- 7b. 429 rate limit on LLM planner (fake transport returning HTTP 429, FallbackPlanner) ---
    llm_429_calls = {"n": 0}

    def fake_429_llm(url, headers, body, timeout):
        llm_429_calls["n"] += 1
        return (429, {"retry-after": "0"}, '{"error": {"message": "rate limit exceeded"}}')

    try:
        client = OpenAICompatClient(
            "https://offline.invalid/v1", "fake-offline-key", "fake-model",
            transport=fake_429_llm, max_attempts=3, sleep=lambda _s: None,
        )
        planner = FallbackPlanner(LLMPlanner(client), RuleBasedPlanner())
        idx = build_index("v1", str(fx_audio), _FakeTranscriber([Word(w="hello", s=0.2, e=0.5), Word(w="world", s=0.7, e=1.0)]), use_vad=False, cache=None, jobs=1)
        res = run_agent("cut the pauses and add captions", _fresh_edl(fx_dur, fx_audio), {"v1": idx}, planner)
        bad, detail, _ = render_edl_check(res.edl, work / "fakes" / "planner_429_fallback.mp4")
        on_row(Row(
            "fake: HTTP 429 (LLM planner, fake transport + FallbackPlanner)",
            bad or "OK",
            one_line(f"{llm_429_calls['n']} fake 429s (sleep stubbed, 0 network) -> FallbackPlanner used '{res.planner}' and completed edit ({detail})", 250),
        ))
    except Exception as exc:  # noqa: BLE001
        on_row(Row(
            "fake: HTTP 429 (LLM planner, fake transport + FallbackPlanner)",
            "TRACEBACK" if is_traced_exception(exc) else "FRIENDLY_ERROR",
            f"raised {type(exc).__name__}: {one_line(exc, 170)}",
        ))

    # --- EDL edge cases via library ---
    # Fixture-backed real render check for accepted EDLs where relevant, else pure library validate_edl.
    src_dur = 20.0
    edl0 = new_edl([Source(id="v1", path=str(fx_audio), duration_s=src_dur, has_audio=True, width=320, height=180)])

    def edl_row(name: str, fn):
        try:
            out = fn()
            issues = validate_edl(out)
            if issues:
                on_row(Row(name, "SILENT_BAD_OUTPUT", f"returned EDL with validation issues: {issues[0].code}"))
            else:
                clips_s = ",".join(f"[{c.start:g},{c.end:g}]" for c in out.clips) or "none"
                on_row(Row(name, "OK", one_line(f"valid EDL, duration {out.duration_s:.2f}s, clips {clips_s}, version {edl0.version}->{out.version}", 250)))
        except Exception as exc:  # noqa: BLE001
            from pydantic import ValidationError

            if isinstance(exc, PatchError):
                codes = ", ".join(f"{i.code} ({i.message})" for i in exc.issues)
                on_row(Row(name, "FRIENDLY_ERROR", one_line(f"rejected with PatchError (by apply_patch or run_tool): {codes}; agent loop catches PatchError and keeps prior timeline", 255)))
            elif isinstance(exc, ValidationError):
                first = exc.errors()[0] if exc.errors() else {}
                loc = ".".join(str(x) for x in first.get("loc", ()))
                msg = f"{loc}: {first.get('msg', exc)}".strip(": ")
                on_row(Row(name, "FRIENDLY_ERROR", one_line(f"raised pydantic ValidationError: {msg}", 255)))
            else:
                on_row(Row(name, "TRACEBACK" if is_traced_exception(exc) else "FRIENDLY_ERROR", f"unexpected {type(exc).__name__}: {one_line(exc, 160)}"))

    edl_row("EDL: cut covering whole clip [0,20] on 20s source", lambda: apply_patch(edl0, Patch(ops=[DeleteRange(source_id="v1", start=0.0, end=20.0)])))
    edl_row("EDL: overlapping cuts [2,8] and [5,12] in one patch", lambda: apply_patch(edl0, Patch(ops=[DeleteRange(source_id="v1", start=2.0, end=8.0), DeleteRange(source_id="v1", start=5.0, end=12.0)])))

    def _zero_len():
        from pydantic import BaseModel

        from editor.agent.planner import Plan, ToolCall
        from editor.tools import ToolContext, run_tool
        from editor.tools.registry import _REGISTRY, tool

        tname = "_harness_zero_len_cut"

        class _ZeroParams(BaseModel):
            pass

        @tool(tname, "harness-only zero-length cut", _ZeroParams)
        def _z(ctx, p):
            return Patch(ops=[DeleteRange(source_id="v1", start=5.0, end=5.0)])

        try:
            class _ZeroPlanner:
                def plan(self, intent, edl, indexes):
                    return Plan(calls=[ToolCall(name=tname, params={})], source="harness-fake")

            res = run_agent("cut around 5s", edl0, {}, _ZeroPlanner(), max_repairs=0)
            assert res.steps[0].status == "rejected", f"loop did not reject zero cut: {res.steps[0].status}"
            assert res.edl == edl0, "loop changed timeline on rejected zero cut"
            return run_tool(tname, {}, ToolContext(edl=edl0, indexes={}))
        finally:
            _REGISTRY.pop(tname, None)

    edl_row("EDL: zero-length cut [5,5]", _zero_len)

    def _past_end():
        return apply_patch(edl0, Patch(ops=[DeleteRange(source_id="v1", start=25.0, end=35.0)]))

    edl_row("EDL: cut past the end [25,35] on 20s source", _past_end)

    def _partial_past_end():
        return apply_patch(edl0, Patch(ops=[DeleteRange(source_id="v1", start=15.0, end=30.0)]))

    edl_row("EDL: cut partly past end [15,30] on 20s source", _partial_past_end)

    def _sliver():
        return apply_patch(edl0, Patch(ops=[DeleteRange(source_id="v1", start=0.0, end=19.99)]))

    edl_row("EDL: cut [0,19.99] leaving only 0.01s sliver", _sliver)

    # --- Indic (Telugu + Hindi) fake words with burned-in captions into a path with spaces ---
    try:
        indic_tokens = [
            ("తెలుగుభాష", "te"), ("పదాలు", "te"), ("వాక్యం", "te"), ("చాలా", "te"),
            ("బాగుంది", "te"), ("ఇక్కడ", "te"), ("చూడండి", "te"),
            ("नमस्ते", "hi"), ("दुनिया", "hi"), ("यह", "hi"), ("एक", "hi"),
            ("अच्छा", "hi"), ("दिन", "hi"), ("है", "hi"),
        ]
        indic_words = (
            [Word(w=t, s=0.12 + i * 0.24, e=0.12 + i * 0.24 + 0.2, lang=lg)
             for i, (t, lg) in enumerate(indic_tokens[:7])]
            + [Word(w=t, s=3.1 + i * 0.24, e=3.1 + i * 0.24 + 0.2, lang=lg)
               for i, (t, lg) in enumerate(indic_tokens[7:])]
        )
        idx_ind = build_index("v1", str(fx_audio), _FakeTranscriber(indic_words), use_vad=False, cache=None, jobs=1)
        res_ind = run_agent(
            "add captions", _fresh_edl(fx_dur, fx_audio), {"v1": idx_ind}, RuleBasedPlanner()
        )
        out_sp = work / "fakes" / "indic captions with spaces" / "te hi burned captions.mp4"
        bad, detail, max_line = render_edl_check(res_ind.edl, out_sp)
        from editor.render import to_srt

        srt_text = to_srt(res_ind.edl)
        has_te = bool(re.search(r"[\u0C00-\u0C7F]", srt_text))
        has_hi = bool(re.search(r"[\u0900-\u097F]", srt_text))
        cls = bad or ("OK" if (has_te and has_hi and max_line <= 32 and out_sp.is_file()) else "SILENT_BAD_OUTPUT")
        on_row(Row(
            "fake: Telugu + Hindi captions burned into path with spaces",
            cls,
            one_line(f"{detail}; path has spaces ('indic captions with spaces/te hi burned captions.mp4'), SRT has Telugu={has_te} and Devanagari={has_hi}, max SRT line {max_line} visible chars", 280),
        ))
    except Exception as exc:  # noqa: BLE001
        on_row(Row("fake: Telugu + Hindi captions burned into path with spaces", "TRACEBACK" if is_traced_exception(exc) else "FRIENDLY_ERROR", f"raised {type(exc).__name__}: {one_line(exc, 180)}"))

    # --- Missing ffmpeg/ffprobe on PATH (extra verification of friendly-error rule) ---
    empty_bin = work / "empty_path_dir"
    empty_bin.mkdir(exist_ok=True)
    bare_env = make_offline_env(pythonpath_dir, bare_path=str(empty_bin))
    pr = run_process(
        [sys.executable, "-m", "editor.index", str(fx_audio), "--vad", "--no-cache", "-o", str(work / "fakes" / "bare_index.json")],
        bare_env, run_cwd, work / "logs" / "missing_tools_index",
    )
    cls = classify_process(pr.rc, pr.stdout, pr.stderr, pr.timed_out)
    on_row(Row(
        "tools: ffmpeg/ffprobe absent from PATH (editor.index --vad)",
        cls,
        one_line(f"exit {pr.rc}, {len([l for l in pr.stderr.splitlines() if l.strip()])} non-empty stderr lines: {error_line(pr.stderr, 150)}", 245),
    ))
    pr = run_process(
        [
            sys.executable, "-m", "editor.agent", "make it vertical",
            "--index", str(idx_ok_path), "--video", str(fx_audio),
            "--render", str(work / "fakes" / "bare_agent.mp4"),
        ],
        bare_env, run_cwd, work / "logs" / "missing_tools_agent",
    )
    cls = classify_process(pr.rc, pr.stdout, pr.stderr, pr.timed_out)
    on_row(Row(
        "tools: ffmpeg/ffprobe absent from PATH (editor.agent --render)",
        cls,
        one_line(f"exit {pr.rc}, {len([l for l in pr.stderr.splitlines() if l.strip()])} non-empty stderr lines: {error_line(pr.stderr, 150)}", 245),
    ))


SITEGUARD = (
    "import socket\n"
    "def _blocked(*args, **kwargs):\n"
    "    raise OSError('network disabled by break_test sitecustomize')\n"
    "socket.socket.connect = _blocked\n"
    "socket.socket.connect_ex = _blocked\n"
    "socket.socket.sendto = _blocked\n"
    "socket.create_connection = _blocked\n"
)


def verify_siteguard(pythonpath_dir: Path, run_cwd: Path) -> None:
    env = make_offline_env(pythonpath_dir)
    pr = run_process(
        [sys.executable, "-c", "import socket; socket.create_connection(('127.0.0.1', 9), timeout=2)"],
        env, run_cwd, run_cwd / "_guard_check",
    )
    if pr.rc == 0 or "network disabled by break_test" not in pr.stderr:
        raise RuntimeError(f"offline socket guard failed to engage: rc={pr.rc} err={pr.stderr[-300:]}")


def top5_lines(rows: list[Row] | None = None) -> list[str]:
    by_case = {r.case: r for r in (rows or [])}

    def summary(case_part: str) -> str:
        hits = [r for c, r in by_case.items() if case_part in c]
        if not hits:
            return f"`{case_part}` row not present"
        return "; ".join(f"`{r.cls}` — {r.cause}" for r in hits)

    silent_label = 'silent audio -> edit/render "cut the pauses and add captions"'
    return [
        "## Measured outcomes after break-point fixes (round 2)",
        "",
        f"1. **Over-removal guard + zero-speech caption warning**: non-trim cuts removing >50% are skipped with `warning: skipped '<step>': ... --allow-large-cut` unless `--allow-large-cut` is passed; zero-word transcripts with a caption request emit `warning: no speech found; captions not added` (exit 0). Measured: silent-audio cut pauses+captions = {summary(silent_label)}; ASR-empty fake = {summary('ASR returns no words')}",
        f"2. **Groq ASR no-key and HTTP 429 now raise typed `AsrError` mapped to one-line `error:` exit 2**: no more tracebacks on missing `GROQ_API_KEY` or repeated 429 (LLM planner 429 still falls back cleanly via `FallbackPlanner`). Measured: {summary('no API key (Groq ASR')} / {summary('HTTP 429 (Groq ASR')}",
        f"3. **Indic ASR failures are typed `AsrError` and one-line setup hints**: worker crash exits `error:` on 1 stderr line with `see README ASR engines` and exit 2; missing `.venv-indic` prints a 1-line hint plus README pointer. Measured: {summary('Indic worker crash')} / {summary('missing .venv-indic')}",
        f"4. **Indic words measured by visible characters; captions chunked and wrapped**: `clean_words` keeps combining-mark-heavy words unless visible length >40 or a repeated-char glitch; `add_captions` respects word and visible-char budgets and `to_srt` wraps at word boundaries into at most 2 lines. Measured: {summary('Telugu very long')} / {summary('Hindi very long')}",
        "5. **`DeleteRange`/`PatchError` edge cases and space-path Indic render**: `ValidationError` from tool-built patch ops is converted to `PatchError` inside `run_tool`/`_execute` so the loop rejects and keeps the timeline; cuts fully outside a source raise `PatchError`; no-op patches do not bump `edl.version`. Indic burned-in captions render into a directory and filename containing spaces.",
        "",
    ]


def write_report(
    path: Path,
    rows: list[Row],
    fixtures: list[Fixture],
    elapsed_s: float,
) -> None:
    counts = {c: sum(1 for r in rows if r.cls == c) for c in RESULT_CLASSES}
    lines = [
        "# Break-point test report",
        "",
        f"Generated by `tools/break_test.py` on {time.strftime('%Y-%m-%d %H:%M:%S')} in {elapsed_s:.1f}s.",
        "",
        "## Safety / offline guarantees",
        "",
        "- Fixtures are 100% synthetic ffmpeg lavfi (`testsrc`/`testsrc2` video; `sine`/`anullsrc` audio). No real speech or music.",
        "- Subprocesses run with a strict environment whitelist: `EDITOR_SKIP_DOTENV=1`, no `GROQ_API_KEY`/`EDITOR_LLM_API_KEY`/`*_KEY` variables, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`. `.env` is never read.",
        "- A temporary `sitecustomize.py` on `PYTHONPATH` replaces `socket.connect`/`connect_ex`/`sendto`/`create_connection` with an error (verified at startup). Zero network calls or model downloads.",
        "- Every subprocess has a 120 s timeout (process tree killed on timeout). Rule-based planner is forced by leaving `EDITOR_LLM_PROVIDER` unset.",
        "",
        "## Result classes",
        "",
        "- `OK`: exit 0 (or library call succeeded) and output passes checks (index JSON present with non-zero `duration_s` close to source; rendered mp4 present with video stream and duration close to EDL timeline).",
        "- `FRIENDLY_ERROR`: non-zero exit ending in a handled CLI error line (`error:`/`config error:`/`indic ASR error:` etc.) with no Python traceback and no raw crash dump (CLI rows); or clean typed domain/schema rejection (`PatchError` / pydantic `ValidationError`) for library EDL rows, or typed `AsrError` that `friendly_error_message` maps to one-line `error:` exit 2. Single-line stderr compliance is flagged in the cause column whenever stderr has >1 non-empty line.",
        "- `TRACEBACK`: unhandled crash/failure — Python traceback in stderr, an unhandled non-domain exception escaping library calls that `friendly_error_message` does not map (e.g. unexpected internal errors), or any non-zero exit dumping raw multi-line failure output instead of a handled error (if such a non-traceback dump occurs, the cause column says so explicitly).",
        f"- `HANG`: subprocess exceeded the {TIMEOUT_S} s timeout.",
        "- `SILENT_BAD_OUTPUT`: command exited 0 (or returned normally) but output was missing, empty, zero-duration, far from the expected duration, or violated a checked invariant (e.g. over-limit SRT line or missing expected caption warning).",
        "",
        "## Summary counts",
        "",
        "| result class | count |",
        "| --- | --- |",
        *[f"| {c} | {counts[c]} |" for c in RESULT_CLASSES],
        f"| **total** | **{len(rows)}** |",
        "",
        *top5_lines(rows),
        "## Break table",
        "",
        "| fixture/case | result class | one-line cause |",
        "| --- | --- | --- |",
    ]
    for r in rows:
        case = r.case.replace("|", "/")
        lines.append(f"| {case} | {r.cls} | {one_line(r.cause, 300)} |")

    lines += [
        "",
        "## Generated fixture probes",
        "",
        "| fixture | file size | expected duration | streams | rotation metadata |",
        "| --- | --- | --- | --- | --- |",
    ]
    for fx in fixtures:
        size = f"{fx.path.stat().st_size} B" if fx.path.exists() else "missing (intentional)"
        dur = f"{fx.expected_duration:.3f}s" if fx.expected_duration is not None else "n/a"
        streams = "; ".join(fx.info.get("streams", [])) or "n/a"
        rot = str(fx.info.get("rotations")) if fx.info.get("rotations") else "none"
        lines.append(f"| {fx.name} | {size} | {dur} | {streams} | {rot} |")
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results" / "break_report.md"), help="report markdown path")
    ap.add_argument("--keep", action="store_true", help="keep temporary fixture/log directory")
    args = ap.parse_args(argv)

    global WORKDIR_FOR_LABELS
    t0 = time.monotonic()
    work = Path(tempfile.mkdtemp(prefix="editor_break_"))
    WORKDIR_FOR_LABELS = work
    print(f"break_test workdir: {work}", flush=True)
    rows: list[Row] = []
    fixtures: list[Fixture] = []

    def on_row(row: Row) -> None:
        rows.append(row)
        print(f"[{len(rows):3d}] {row.case} -> {row.cls} | {row.cause[:110]}", flush=True)

    try:
        guard_dir = work / "siteguard"
        guard_dir.mkdir()
        (guard_dir / "sitecustomize.py").write_text(SITEGUARD, encoding="utf-8")
        run_cwd = work / "cli_cwd"
        run_cwd.mkdir()
        verify_siteguard(guard_dir, run_cwd)

        print("generating lavfi fixtures...", flush=True)
        fixtures = build_fixtures(work)
        for fx in fixtures:
            print(f"  fixture {fx.name}: exists={fx.path.exists()} dur={fx.expected_duration} info={fx.info['streams']} rot={fx.info['rotations']}", flush=True)

        t_matrix = time.monotonic()
        run_fixture_matrix(fixtures, work, guard_dir, on_row)
        print(f"fixture matrix done in {time.monotonic() - t_matrix:.1f}s", flush=True)

        t_fake = time.monotonic()
        run_fake_cases(work, guard_dir, make_offline_env(guard_dir), run_cwd, on_row)
        print(f"fake/EDL cases done in {time.monotonic() - t_fake:.1f}s", flush=True)

        out_path = Path(args.out)
        write_report(out_path, rows, fixtures, time.monotonic() - t0)
        print(f"wrote {out_path} with {len(rows)} rows in {time.monotonic() - t0:.1f}s", flush=True)
        return 0
    finally:
        if args.keep:
            print(f"kept workdir: {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
