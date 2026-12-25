## WHY: Build training targets from QVHighlights records
## WHAT: Loads jsonl records, maps relevant clip ids + annotator scores to a per-clip vector
## RAISES: nothing (out-of-range clip ids ignored)
## CHANGE HERE: Target mapping, clip length
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CLIP_LEN = 2


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_target(duration: float, relevant_clip_ids: list[int], saliency_scores: list[list[float]],
                 clip_len: int = CLIP_LEN) -> np.ndarray:
    """Mean of 3 annotator scores on relevant clips, 0 elsewhere. Length = floor(duration/clip_len)."""
    n = int(float(duration) / clip_len)
    target = np.zeros(n, dtype=np.float32)
    for cid, scores in zip(relevant_clip_ids, saliency_scores):
        i = int(cid)
        if 0 <= i < n and scores:
            target[i] = float(np.mean(scores))
    return target
