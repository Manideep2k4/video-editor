## WHY: Bad input paths and missing ffmpeg/ffprobe must not dump Python tracebacks in CLIs
## WHAT: Maps AsrError and missing/unreadable input or ffmpeg/ffprobe failures to one-line messages
## RAISES: FriendlyCliError from explicit checks; friendly_error_message returns None for other errors
## CHANGE HERE: Which exception types count as user-facing input/tool errors
"""One-line CLI errors (exit code 2) for missing/unreadable input and missing ffmpeg/ffprobe."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from .errors import AsrError

TOOLS = ("ffmpeg", "ffprobe")
INSTALL_HINT = "install ffmpeg (which provides ffmpeg and ffprobe) and make sure it is on PATH"

# RuntimeError prefixes raised when an ffmpeg child process exits non-zero on an input.
_FFMPEG_DECODE_PREFIXES = ("ffmpeg could not decode audio:", "ffmpeg silencedetect failed:")


class FriendlyCliError(Exception):
    """One-line user-facing CLI error; callers print it with an `error:` prefix and return 2."""


def one_line(text: object, limit: int = 300) -> str:
    """Collapse all whitespace (including newlines) to single spaces and cap length."""
    compact = " ".join(str(text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 3)].rstrip() + "..."


def check_tools_available(*tools: str) -> None:
    """Raise FriendlyCliError if any named tool (e.g. ffmpeg/ffprobe) is not on PATH."""
    for tool in tools:
        if shutil.which(tool) is None:
            raise FriendlyCliError(f"{tool} not found on PATH; {INSTALL_HINT}")


def check_readable_file(path: str, label: str) -> None:
    """Raise FriendlyCliError unless `path` is an existing, readable regular file."""
    p = Path(path)
    if not p.exists():
        raise FriendlyCliError(f"{label} not found: {path}")
    if not p.is_file():
        raise FriendlyCliError(f"{label} is not a regular file: {path}")
    try:
        with open(p, "rb"):
            pass
    except OSError as exc:
        raise FriendlyCliError(
            f"cannot read {label} {path}: {one_line(exc.strerror or exc)}"
        ) from exc


def _cmd_tool(exc: subprocess.CalledProcessError) -> str:
    cmd = exc.cmd
    first = cmd[0] if isinstance(cmd, (list, tuple)) and cmd else str(cmd or "")
    return Path(str(first)).name.lower()


def friendly_error_message(exc: BaseException, *, input_path: str | None = None) -> str | None:
    """One-line message for ASR errors, missing/unreadable input or missing ffmpeg/ffprobe, else None.

    Returning None leaves unrelated exceptions untouched so real bugs still surface.
    """
    if isinstance(exc, AsrError):
        return one_line(exc, limit=500)
    if isinstance(exc, FriendlyCliError):
        return one_line(exc)

    if isinstance(exc, subprocess.CalledProcessError) and any(
        t in _cmd_tool(exc) for t in TOOLS
    ):
        lines = [ln for ln in str(exc.stderr or "").splitlines() if ln.strip()]
        detail = one_line(lines[-1], 200) if lines else f"exit code {exc.returncode}"
        target = f" '{input_path}'" if input_path else ""
        return f"cannot read input media{target}: {detail}"

    if isinstance(exc, FileNotFoundError):
        fn = getattr(exc, "filename", None)
        base = Path(str(fn)).name.lower() if fn else ""
        for tool in TOOLS:
            if base in (tool, f"{tool}.exe"):
                return f"{tool} not found on PATH; {INSTALL_HINT}"
        if fn is None:
            # On Windows a failed CreateProcess for ffmpeg/ffprobe raises WinError(2)
            # mapped to FileNotFoundError with filename=None.
            missing = [t for t in TOOLS if shutil.which(t) is None]
            name = "/".join(missing) or "ffmpeg/ffprobe"
            return f"{name} not found on PATH; {INSTALL_HINT}"
        return f"input file not found: {one_line(fn)}"

    if isinstance(exc, OSError):
        where = one_line(exc.filename or input_path or "input file")
        reason = one_line(exc.strerror or exc, 200)
        return f"cannot read {where}: {reason}"

    if isinstance(exc, RuntimeError):
        msg = str(exc)
        for prefix in _FFMPEG_DECODE_PREFIXES:
            if msg.startswith(prefix):
                target = f"'{input_path}'" if input_path else "input"
                tail = msg[len(prefix):].strip()
                if tail.startswith("b'") and tail.endswith("'"):
                    tail = tail[2:-1]
                parts = [p.strip() for p in re.split(r"\\[rn]|\r?\n", tail) if p.strip()]
                detail = one_line(parts[-1] if parts else tail, 180)
                return f"ffmpeg could not read audio from {target}: {detail}"

    return None
