## WHY: One-shot confirmation of smoothed CLIP-cosine on QVHighlights test split
## WHAT: Computes k=1 and k=3 scores, evaluates with official standalone_eval
## RAISES: FileNotFoundError if test features/annotations missing
## CHANGE HERE: Smoothing kernels, input path
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from features import DATA_ROOT, FEAT_ROOT, load_jsonl
from improvements import eval_hl, make_preds, smooth


def main() -> int:
    gt = DATA_ROOT / "highlight_test_with_gt.jsonl"
    recs = load_jsonl(gt)
    scores = []
    for r in recs:
        vid, qid = r["vid"], int(r["qid"])
        with np.load(FEAT_ROOT / "clip_features" / f"{vid}.npz", allow_pickle=False) as z:
            v = np.asarray(z["features"], dtype=np.float32)
        with np.load(FEAT_ROOT / "clip_text_features" / f"qid{qid}.npz", allow_pickle=False) as z:
            t = np.asarray(z["pooler_output"], dtype=np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
        t /= np.linalg.norm(t) + 1e-8
        scores.append(v @ t)
    for k in (1, 3):
        preds = make_preds(recs, [smooth(s, k) for s in scores])
        m, h = eval_hl(preds, recs)
        print(f"TEST k={k} mAP={m:.2f} Hit1={h:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
