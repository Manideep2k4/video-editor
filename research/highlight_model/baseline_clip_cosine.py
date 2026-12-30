## WHY: Baseline highlight scorer for QVHighlights val
## WHAT: Cosine similarity between CLIP text pooler_output and per-clip video features
## RAISES: FileNotFoundError for missing data
## CHANGE HERE: Feature paths, normalization, output path
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def cosine_scores(video: np.ndarray, text: np.ndarray) -> list[float]:
    # video [T,D], text [D]
    v = video.astype(np.float32)
    t = text.astype(np.float32)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
    t = t / (np.linalg.norm(t) + 1e-8)
    return (v @ t).tolist()


def predict(records: list[dict], feat_root: Path) -> list[dict]:
    out = []
    for r in records:
        vid, qid = r["vid"], int(r["qid"])
        with np.load(feat_root / "clip_features" / f"{vid}.npz", allow_pickle=False) as z:
            v = np.asarray(z["features"])
        with np.load(feat_root / "clip_text_features" / f"qid{qid}.npz", allow_pickle=False) as z:
            t = np.asarray(z["pooler_output"])
        out.append({
            "qid": qid, "query": r.get("query", ""), "vid": vid,
            "pred_relevant_windows": [[0.0, float(r["duration"]), 1.0]],
            "pred_saliency_scores": cosine_scores(v, t),
        })
    return out


def evaluate(preds: list[dict], gt_path: Path, save_path: Path) -> dict:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")
    metrics_path = save_path.with_suffix(".metrics.json")
    eval_py = ROOT / "data" / "moment_detr" / "standalone_eval" / "eval.py"
    # eval.py imports `standalone_eval.utils`, so run from moment_detr repo root.
    cwd = eval_py.parents[1]
    env = dict(**os.environ)
    env["PYTHONPATH"] = str(cwd) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, str(eval_py), "--submission_path", str(save_path),
                           "--gt_path", str(gt_path), "--save_path", str(metrics_path)],
                          capture_output=True, text=True, cwd=str(cwd), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError((proc.stdout + "\n" + proc.stderr)[-1500:])
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-root", default=str(ROOT / "data" / "qvh_features"))
    ap.add_argument("--gt", default=str(ROOT / "data" / "moment_detr" / "data" / "highlight_val_release.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "baseline_val_preds.jsonl"))
    args = ap.parse_args()
    preds = predict(load_jsonl(Path(args.gt)), Path(args.feat_root))
    metrics = evaluate(preds, Path(args.gt), Path(args.out))
    brief = metrics["brief"]
    print(json.dumps({k: brief[k] for k in ["HL-min-VeryGood-mAP", "HL-min-VeryGood-Hit1"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
