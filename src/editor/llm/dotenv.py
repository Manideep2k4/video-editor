## WHY: Let a local .env win over stale shell variables
## WHAT: Loads simple KEY=value lines without a dependency
## RAISES: no raises; missing files are ignored
## CHANGE HERE: Parsing rules only; never log values
"""Tiny .env loader (no dependency). Values in the file win over stale shell variables."""

from __future__ import annotations

import os
from pathlib import Path


def parse_dotenv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip().lstrip("\ufeff")
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        name, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].strip()
        if name.strip():
            out[name.strip()] = value
    return out


def load_dotenv(path: str | Path | None = None) -> Path | None:
    """Load .env into os.environ. Looks in the working directory, then the repo root.

    Empty values are skipped so a blank template line never wipes a real variable.
    Returns the file used, or None.
    """
    if path is None and os.environ.get("EDITOR_SKIP_DOTENV"):
        return None
    candidates = [Path(path)] if path else [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[3] / ".env",
    ]
    for file in candidates:
        if file.is_file():
            for name, value in parse_dotenv(file.read_text(encoding="utf-8-sig")).items():
                if value:
                    os.environ[name] = value
            return file
    return None
