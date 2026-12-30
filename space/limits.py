## WHY: Validate Space inputs without importing Gradio or making network calls
## WHAT: Pure checks for upload, instruction, API key and media limits
## RAISES: ValueError with a friendly message when validation fails
## CHANGE HERE: Limits and validation rules

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable

MAX_MB = 40
MAX_SECONDS = 60.0
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}


def friendly_error(exc: BaseException, api_key: str = "") -> str:
    msg = str(exc)
    if api_key:
        msg = msg.replace(api_key, "[redacted]")
    low = msg.lower()
    if "401" in low or "invalid api key" in low or "unauthorized" in low:
        return "Invalid Groq API key. Check the key and try again."
    if "429" in low or "rate limit" in low or "too many requests" in low:
        return "Groq rate limit reached. Please try again in a minute."
    if isinstance(exc, (subprocess.CalledProcessError, OSError)) and "ffmpeg" in low:
        return "Video processing failed. Try a shorter MP4 file."
    if "ffmpeg" in low and ("failed" in low or "error" in low or "exit" in low):
        return "Video processing failed. Try a shorter MP4 file."
    # keep it short and never leak internals/key
    clean = " ".join(msg.split())
    if len(clean) > 160:
        clean = clean[:157] + "..."
    return clean or "Something went wrong. Please try again."


def validate_instruction(instruction: str) -> str:
    text = (instruction or "").strip()
    if not text:
        raise ValueError("Enter an instruction, e.g. 'cut silences and add captions'.")
    return text


def validate_api_key(api_key: str) -> str:
    key = (api_key or "").strip()
    if not key:
        raise ValueError("Enter your Groq API key. It is used only for this request and never stored.")
    return key


def validate_video_path(path: str | None, *, max_mb: int = MAX_MB) -> str:
    if not path:
        raise ValueError("Upload a video file first.")
    if not os.path.isfile(path):
        raise ValueError("Upload a video file first.")
    ext = os.path.splitext(path)[1].lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise ValueError("Unsupported file type. Please upload a video (mp4, mov, mkv, webm, m4v, or avi).")
    size_mb = os.path.getsize(path) / (1024 * 1024)
    if size_mb > max_mb:
        raise ValueError(f"File is too large ({size_mb:.1f} MB). The limit is {max_mb} MB.")
    return path


def probe_duration_seconds(path: str, *, ffprobe: str = "ffprobe", runner: Callable = subprocess.run) -> float:
    done = runner(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
        capture_output=True,
        text=True,
        check=False,
    )
    if getattr(done, "returncode", 1) != 0:
        raise ValueError("Could not read that video. Please upload a valid video file.")
    try:
        data = json.loads(done.stdout or "{}")
        return float(data["format"]["duration"])
    except Exception as exc:
        raise ValueError("Could not read that video. Please upload a valid video file.") from exc


def validate_duration(path: str, *, max_seconds: float = MAX_SECONDS, ffprobe: str = "ffprobe", runner: Callable = subprocess.run) -> float:
    seconds = probe_duration_seconds(path, ffprobe=ffprobe, runner=runner)
    if seconds <= 0:
        raise ValueError("Could not read that video. Please upload a valid video file.")
    if seconds > max_seconds:
        raise ValueError(f"Video is too long ({seconds:.1f} s). The limit is {int(max_seconds)} seconds.")
    return seconds


def validate_upload(path: str | None, instruction: str, api_key: str, *, max_mb: int = MAX_MB, max_seconds: float = MAX_SECONDS, ffprobe: str = "ffprobe", runner: Callable = subprocess.run) -> tuple[str, str, str, float]:
    video = validate_video_path(path, max_mb=max_mb)
    text = validate_instruction(instruction)
    key = validate_api_key(api_key)
    duration = validate_duration(video, max_seconds=max_seconds, ffprobe=ffprobe, runner=runner)
    return video, text, key, duration
