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

## Improvements round 1 (capped: 3 variants × 3 seeds)

Run via `python research/highlight_model/improvements.py cache` (one-time disk-backed memmap cache) then `... A`, `... B`, `... C`.

Evaluator check: in `standalone_eval/eval.py`, `gt_saliency_score_min` is a per-annotator score threshold in [0, 4]; `HL-min-VeryGood` uses `>= 4` and a clip is positive if **any** of the 3 annotators rated it ≥ 4.

| variant | HL mAP | HIT@1 | trainable params | extra features needed at inference |
| --- | ---: | ---: | ---: | --- |
| A: BLIP cosine alone (`blip_video_features` 768 ↔ `blip_aug_text_features_openai` 768) | 39.29 | 65.74 | 0 | needs BLIP |
| A: z-scored CLIP+BLIP cosine fusion | 40.52 | 68.19 | 0 | needs BLIP |
| B: ranking loss (pairwise logistic on mean annotator score) + MSE + cosine prior, seeds mean±std: 36.60±0.13 / 60.36±0.22 | 36.60 | 60.36 | 525,570 | CLIP only |
| C: contrastive 512→512 projection (identity init) on CLIP text+video, cosine scoring, seeds mean±std: 27.74±0.07 / 40.60±0.15 | 27.74 | 40.60 | 262,657 | CLIP only |

**Decision (report only):** a win requires mean mAP > 37.01 + seed std **and** no extra inference model beyond CLIP. **None wins** — A needs BLIP at inference, while B (36.60±0.13) and C (27.74±0.07) are below the 37.01 CLIP-cosine baseline.

## Improvements round 2 (CLIP features only, GTX 1650)

Run via `improvements.py smooth`, `... r2_2`, `... r2_3`, `... r2_4 --smooth-k 3`.

1. Smoothing (moving average over k clips, edge padding, no training): k=1 → 37.01 / 63.03; **k=3 → 39.90 / 67.03 (best)**; k=5 → 39.58 / 64.58; k=7 → 39.48 / 66.00.
2. Metric-aligned head: BCE on binary target (`any annotator ≥ 4`, matching `HL-min-VeryGood`) + 0.5 × pairwise ranking loss + cosine prior.
3. Text cross-attention: clips attend to CLIP `last_hidden_state` tokens (1 layer, padded tokens masked) + step-2 objective.
4. Temporal transformer: 2 layers over clips (dropout 0.25, AdamW weight decay 1e-2) + step-2 objective + best smoothing (k=3) post-process.

| variant | HL mAP | HIT@1 | seeds mean±std (mAP / HIT@1) | params | needs only CLIP at inference |
| --- | ---: | ---: | --- | ---: | --- |
| 1: CLIP-cosine + smoothing k=3 (no training) | 39.90 | 67.03 | - | 0 | yes |
| 2: metric-aligned head | 35.85 | 59.61 | 35.85±0.15 / 59.61±1.03 | 525,570 | yes |
| 3: text cross-attention | 35.54 | 59.37 | 35.54±0.20 / 59.37±0.25 | 1,116,930 | yes |
| 4: temporal transformer + k=3 smoothing | 37.99 | 63.36 | 37.99±0.19 / 63.36±0.37 | 2,236,162 | yes |

**Win rule:** mean mAP > 37.01 + seed std. **Step 4 is a WIN** (37.99 > 37.01 + 0.19 = 37.20, CLIP-only at inference); steps 2 and 3 are not. Per-seed best epochs for step 4: 37.85/63.68 (e8), 38.26/63.55 (e7), 37.87/62.84 (e7). Note: zero-training smoothing k=3 (39.90 / 67.03) still scores higher than every trained model, but has no seed std and is a post-process rather than a trained variant.

Compute: GTX 1650 (CUDA); disk-backed memmap CLIP cache (`data/cache/`, git-ignored) kept process RAM at ~0.7–0.9 GB; BLIP features read on the fly for round-1 variant A only. Official metric functions from `standalone_eval/eval.py` are called in-process with a serial pool wrapper (identical values to the CLI, e.g. k=1 reproduces 37.01 / 63.03), avoiding multiprocessing spawn overhead.


## Test-split confirmation (CLIP cosine, official eval, no tuning)

Run: `PYTHONPATH=research/highlight_model python research/highlight_model/confirm_test.py` (reads `highlight_test_with_gt.jsonl`, precomputed CLIP features).

| split/method | HL mAP | HIT@1 |
| --- | ---: | ---: |
| test, k=1 (no smoothing) | 36.68 | 61.28 |
| test, k=3 smoothing | 39.42 | 65.56 |

Val reference (same scorer): k=1 37.01/63.03, k=3 39.90/67.03. This confirms the zero-training smoothing gain carries to the held-out test split.
