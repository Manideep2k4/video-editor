# Query-conditioned highlight scorer (QVHighlights)

Research-only experiments on precomputed QVHighlights features (no video decoding, no training of feature extractors). All feature/annotation data is git-ignored.

## Setup

Features live under `research/highlight_model/data/qvh_features/`, annotations under `research/highlight_model/data/moment_detr/data/highlight_{train,val}_release.jsonl`. The official evaluator is `data/moment_detr/standalone_eval/eval.py` (run from the `moment_detr` repo root with `PYTHONPATH` set to that root, as done in `train_scorer.py` / `baseline_clip_cosine.py`). Predictions use `qid`, `query`, `vid`, `pred_saliency_scores` (one score per 2 s clip), plus a dummy `pred_relevant_windows` required by the evaluator; only highlight-detection metrics are reported (`HL-min-VeryGood-mAP` and `HL-min-VeryGood-Hit1`).

## Run commands

From the repo root (using the project venv):

```powershell
$env:PYTHONPATH='research/highlight_model'
python -m pytest -q research/highlight_model/tests

python research/highlight_model/baseline_clip_cosine.py
python research/highlight_model/train_scorer.py --epochs 8 --batch-size 64 --seeds 0,1,2
python research/highlight_model/train_scorer.py --epochs 8 --batch-size 64 --seeds 0,1,2 --use-sf --skip-baselines
```

`train_scorer.py` also computes the random and CLIP-cosine baselines unless `--skip-baselines` is passed. MSE loss on the target vector (mean of the 3 annotator scores on `relevant_clip_ids`, 0 elsewhere), masked to valid clips; best epoch selected on val by HL mAP; 3 seeds.

## Results (HL-min-VeryGood, val)

Device: NVIDIA GeForce GTX 1650 (CUDA). Loss: MSE on the per-clip target (mean of 3 annotator scores on `relevant_clip_ids`, 0 elsewhere), masked to valid clips. Best epoch selected on val by HL mAP. Features cached in RAM on first use (epoch 1 includes cache load + CUDA warmup; epochs 2-8 are ~2-9 s).

| method | HL mAP | HIT@1 | seeds mean±std (mAP / HIT@1) | params | time/epoch* |
| --- | ---: | ---: | --- | ---: | ---: |
| random scores | 15.43 | 21.61 | - | - | - |
| CLIP cosine | 37.01 | 63.03 | - | - | - |
| trained (CLIP, cosine-prior+conv head) | 36.47 | 61.05 | 36.47±0.34 / 61.05±1.02 | 525,570 | 61.8-91.0 s (mean incl. epoch 1) |
| trained (CLIP+SlowFast) | not run | not run | - | 1,115,394 (model) | - |

\*Per-seed best epochs: seed0 e2 (mAP 36.80, Hit1 61.87), seed1 e5 (36.00, 59.61), seed2 e7 (36.61, 61.68).

Notes:
- The trained head (1D pointwise conv, d=256, 2 layers) uses a cosine-similarity prior (`scale*cos + residual`) over CLIP video features conditioned on the query CLIP `pooler_output`; it does **not** beat the CLIP-cosine baseline on this val split (slightly below on mAP/Hit@1). This is a negative/neutral result, not a regression in the main editor.
- CLIP+SlowFast was not run: loading SlowFast (4.34 GB on disk, ~8.8 GB float32 in RAM) plus CLIP/text caches would exceed the 8 GB RAM budget on this machine. The `--use-sf` path is implemented and shape-tested.
- The "trained (CLIP)" row reported is the cosine-prior+residual model above (525k params). An earlier plain-concat baseline (328k params) scored lower (mAP 33.48±0.16, Hit1 54.71±1.05), confirming the cosine prior matters but is still insufficient to exceed the baseline.
