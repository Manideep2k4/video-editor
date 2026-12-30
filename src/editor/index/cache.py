## WHY: Avoid recomputing expensive index stages on unchanged media
## WHAT: File-hash keyed JSON cache for index stage outputs
## RAISES: never for corrupt/mismatched entries (ignored)
## CHANGE HERE: cache root, key fields, payload schema
"""Small on-disk cache for index stage results.

Keys are sha256(media bytes streamed) + stage + params + version. Corrupt or
incompatible entries are ignored, never raised.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

CACHE_VERSION = "1"
DEFAULT_CACHE_DIR = Path(".cache/editor")


def cache_root() -> Path:
    return Path(os.environ.get("EDITOR_CACHE_DIR") or DEFAULT_CACHE_DIR)


def file_sha256(path: str | Path, *, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def make_key(*, media_hash: str, stage: str, params: dict[str, Any], version: str = CACHE_VERSION) -> str:
    payload = {"media_hash": media_hash, "stage": stage, "params": params, "version": version}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _entry_path(root: Path, key: str) -> Path:
    return root / key[:2] / f"{key}.json"


def get(root: Path, key: str) -> Any | None:
    path = _entry_path(root, key)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(data, dict) or data.get("key") != key:
        return None
    return data.get("value")


def put(root: Path, key: str, value: Any) -> Path | None:
    path = _entry_path(root, key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": key, "value": value}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return path
    except Exception:  # noqa: BLE001
        return None
