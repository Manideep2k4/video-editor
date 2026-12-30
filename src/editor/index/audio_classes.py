## WHY: Classify 3 s audio windows with the chosen trained head, opt-in only
## WHAT: Lazy-loads head + MIT AST, returns merged {start,end,label,conf} segments
## RAISES: nothing for missing deps/head/checksum - prints one warning and returns []
## CHANGE HERE: Head path, window/hop, merge tolerance, warning text
"""Opt-in speech/music/noise audio classification for MediaIndex.

Uses the trained head (default: research/audio_classifier/models/head.joblib, or
EDITOR_AUDIO_HEAD / explicit path) on MIT/ast-finetuned-audioset-10-10-0.4593
hidden-state mean embeddings (3 s windows, 1.5 s hop). Heavy ML packages are
imported lazily; if deps/model/checksum are missing, one warning is printed and
classification is skipped.
"""
from __future__ import annotations

import sys
from pathlib import Path

from .audio_head import DEFAULT_ENCODER, default_head_path, label_audio

WIN_S = 3.0
HOP_S = 1.5


def merge_segments(segments: list[dict], *, tol: float = 1e-3) -> list[dict]:
    """Merge overlapping or adjacent same-label segments, averaging confidence."""
    out: list[dict] = []
    for seg in segments:
        label = seg["label"]
        start, end = float(seg["start"]), float(seg["end"])
        conf = float(seg.get("conf", 0.0))
        if out and out[-1]["label"] == label and start <= out[-1]["end"] + tol:
            prev = out[-1]
            n = prev.pop("_n")
            n += 1
            out[-1] = {
                "start": min(prev["start"], start), "end": max(prev["end"], end),
                "label": label, "conf": (prev["conf"] * (n - 1) + conf) / n, "_n": n,
            }
        else:
            out.append({"start": start, "end": end, "label": label, "conf": conf, "_n": 1})
    for seg in out:
        seg.pop("_n", None)
    return out


def classify_audio(
    path: str,
    *,
    head_path: str | Path | None = None,
    device: str = "cpu",
) -> list[dict]:
    """Return merged [{start, end, label, conf}] segments, or [] when skipped."""
    hp = Path(head_path) if head_path is not None else default_head_path()
    try:
        import joblib  # noqa: F401 - probe optional dependency
        import numpy  # noqa: F401 - probe optional dependency
        import sklearn  # noqa: F401 - probe optional dependency
        import torch  # noqa: F401 - probe optional dependency
        import transformers  # noqa: F401 - probe optional dependency
    except ImportError as exc:
        print(
            f"warning: audio classification skipped (missing dependency: {exc}); "
            "install `pip install -e '.[audio]'`",
            file=sys.stderr,
        )
        return []
    if not hp.is_file():
        print(f"warning: audio classification skipped (head file missing: {hp})", file=sys.stderr)
        return []
    try:
        spans = label_audio(
            str(path), hp, win_s=WIN_S, hop_s=HOP_S,
            device=device, encoder_model=DEFAULT_ENCODER,
        )
        return merge_segments([
            {"start": s, "end": e, "label": lab, "conf": conf}
            for s, e, lab, conf in spans
        ])
    except Exception as exc:  # noqa: BLE001
        print(f"warning: audio classification skipped ({str(exc)[:160]})", file=sys.stderr)
        return []
