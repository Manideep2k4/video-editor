## WHY: Train and evaluate a query-conditioned highlight scorer on QVHighlights
## WHAT: Small conv scorer (CLIP + optional SlowFast) trained with MSE, 3 seeds
## RAISES: FileNotFoundError for missing features
## CHANGE HERE: Model size, loss, epochs, batching
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from data import build_target, load_jsonl
from model import HighlightScorer
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
FEAT_ROOT = ROOT / "data" / "qvh_features"
DATA_ROOT = ROOT / "data" / "moment_detr" / "data"
EVAL_PY = ROOT / "data" / "moment_detr" / "standalone_eval" / "eval.py"


class QVHDataset(Dataset):
    def __init__(self, records: list[dict], feat_root: Path, use_sf: bool = False):
        self.records = records
        self.feat_root = feat_root
        self.use_sf = use_sf
        self._cache: dict[int, dict] = {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        if idx in self._cache:
            return self._cache[idx]
        r = self.records[idx]
        vid, qid = r["vid"], int(r["qid"])
        with np.load(self.feat_root / "clip_features" / f"{vid}.npz", allow_pickle=False) as z:
            v = np.asarray(z["features"], dtype=np.float32)
        with np.load(self.feat_root / "clip_text_features" / f"qid{qid}.npz", allow_pickle=False) as z:
            t = np.asarray(z["pooler_output"], dtype=np.float32)
        target = build_target(r["duration"], r.get("relevant_clip_ids", []), r.get("saliency_scores", []))
        n = min(len(v), len(target))
        item = {"qid": qid, "vid": vid, "duration": float(r["duration"]),
                "query": r.get("query", ""), "video": v[:n], "text": t, "target": target[:n], "n": n}
        if self.use_sf:
            with np.load(self.feat_root / "slowfast_features" / f"{vid}.npz", allow_pickle=False) as z:
                sf = np.asarray(z["features"], dtype=np.float32)
            n = min(n, len(sf))
            item["video"] = item["video"][:n]
            item["target"] = item["target"][:n]
            item["slowfast"] = sf[:n]
            item["n"] = n
        self._cache[idx] = item
        return item


def collate(batch: list[dict]) -> dict:
    max_t = max(b["n"] for b in batch)
    bsz = len(batch)
    vdim = batch[0]["video"].shape[1]
    video = np.zeros((bsz, max_t, vdim), np.float32)
    target = np.zeros((bsz, max_t), np.float32)
    mask = np.zeros((bsz, max_t), np.float32)
    text = np.stack([b["text"] for b in batch]).astype(np.float32)
    sf = None
    if "slowfast" in batch[0]:
        sdim = batch[0]["slowfast"].shape[1]
        sf = np.zeros((bsz, max_t, sdim), np.float32)
    meta = []
    for i, b in enumerate(batch):
        n = b["n"]
        video[i, :n] = b["video"]
        target[i, :n] = b["target"]
        mask[i, :n] = 1.0
        if sf is not None:
            sf[i, :n] = b["slowfast"]
        meta.append({k: b[k] for k in ("qid", "vid", "duration", "query", "n")})
    out = {"video": torch.from_numpy(video), "text": torch.from_numpy(text),
           "target": torch.from_numpy(target), "mask": torch.from_numpy(mask), "meta": meta}
    out["slowfast"] = torch.from_numpy(sf) if sf is not None else None
    return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_eval(preds: list[dict], gt_path: Path, save_path: Path) -> dict:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")
    metrics_path = save_path.with_suffix(".metrics.json")
    # eval.py imports `standalone_eval.utils`, so run from moment_detr repo root.
    cwd = EVAL_PY.parents[1]
    env = dict(**os.environ)
    env["PYTHONPATH"] = str(cwd) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, str(EVAL_PY), "--submission_path", str(save_path),
                           "--gt_path", str(gt_path), "--save_path", str(metrics_path)],
                          capture_output=True, text=True, cwd=str(cwd), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError((proc.stdout + "\n" + proc.stderr)[-1500:])
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> list[dict]:
    model.eval()
    preds = []
    for batch in loader:
        vid = batch["video"].to(device)
        txt = batch["text"].to(device)
        sf = batch["slowfast"].to(device) if batch["slowfast"] is not None else None
        scores = model(vid, txt, sf).cpu().numpy()
        for i, m in enumerate(batch["meta"]):
            n = m["n"]
            preds.append({
                "qid": m["qid"], "query": m["query"], "vid": m["vid"],
                "pred_relevant_windows": [[0.0, float(m["duration"]), 1.0]],
                "pred_saliency_scores": [float(x) for x in scores[i, :n]],
            })
    return preds


def train_one(seed: int, use_sf: bool, epochs: int, batch_size: int, lr: float,
              device: torch.device, feat_root: Path) -> dict:
    set_seed(seed)
    train_recs = load_jsonl(DATA_ROOT / "highlight_train_release.jsonl")
    val_recs = load_jsonl(DATA_ROOT / "highlight_val_release.jsonl")
    train_ds = QVHDataset(train_recs, feat_root, use_sf=use_sf)
    val_ds = QVHDataset(val_recs, feat_root, use_sf=use_sf)
    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    val_ld = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate)

    model = HighlightScorer(video_dim=512, text_dim=512, d=256, n_layers=2, use_sf=use_sf).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss(reduction="none")

    best = {"mAP": -1.0, "Hit1": -1.0, "epoch": -1}
    epoch_times = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        for batch in train_ld:
            vid = batch["video"].to(device)
            txt = batch["text"].to(device)
            tgt = batch["target"].to(device)
            mask = batch["mask"].to(device)
            sf = batch["slowfast"].to(device) if batch["slowfast"] is not None else None
            pred = model(vid, txt, sf)
            loss = (loss_fn(pred, tgt) * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        epoch_times.append(time.time() - t0)
        preds = predict(model, val_ld, device)
        metrics = run_eval(preds, DATA_ROOT / "highlight_val_release.jsonl",
                           ROOT / "data" / f"preds_{'sf_' if use_sf else ''}seed{seed}.jsonl")
        brief = metrics["brief"]
        mAP = float(brief["HL-min-VeryGood-mAP"])
        hit1 = float(brief["HL-min-VeryGood-Hit1"])
        if mAP > best["mAP"]:
            best = {"mAP": mAP, "Hit1": hit1, "epoch": epoch}
        print(f"seed={seed} epoch={epoch} mAP={mAP:.2f} Hit1={hit1:.2f} best={best['mAP']:.2f} t={epoch_times[-1]:.1f}s")
    best["epoch_time_s"] = sum(epoch_times) / len(epoch_times)
    best["params"] = sum(p.numel() for p in model.parameters())
    return best


def random_baseline(gt_path: Path, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    recs = load_jsonl(gt_path)
    preds = []
    for r in recs:
        n = int(float(r["duration"]) / 2)
        preds.append({"qid": int(r["qid"]), "query": r.get("query", ""), "vid": r["vid"],
                      "pred_relevant_windows": [[0.0, float(r["duration"]), 1.0]],
                      "pred_saliency_scores": rng.random(n).tolist()})
    m = run_eval(preds, gt_path, ROOT / "data" / "preds_random.jsonl")["brief"]
    return {"mAP": float(m["HL-min-VeryGood-mAP"]), "Hit1": float(m["HL-min-VeryGood-Hit1"])}


def cosine_baseline(gt_path: Path, feat_root: Path) -> dict:
    recs = load_jsonl(gt_path)
    preds = []
    for r in recs:
        vid, qid = r["vid"], int(r["qid"])
        with np.load(feat_root / "clip_features" / f"{vid}.npz", allow_pickle=False) as z:
            v = np.asarray(z["features"], dtype=np.float32)
        with np.load(feat_root / "clip_text_features" / f"qid{qid}.npz", allow_pickle=False) as z:
            t = np.asarray(z["pooler_output"], dtype=np.float32)
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        t = t / (np.linalg.norm(t) + 1e-8)
        scores = (v @ t).tolist()
        preds.append({"qid": qid, "query": r.get("query", ""), "vid": vid,
                      "pred_relevant_windows": [[0.0, float(r["duration"]), 1.0]],
                      "pred_saliency_scores": scores})
    m = run_eval(preds, gt_path, ROOT / "data" / "preds_cosine.jsonl")["brief"]
    return {"mAP": float(m["HL-min-VeryGood-mAP"]), "Hit1": float(m["HL-min-VeryGood-Hit1"])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-root", default=str(FEAT_ROOT))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--use-sf", action="store_true")
    ap.add_argument("--skip-baselines", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_root = Path(args.feat_root)
    gt_val = DATA_ROOT / "highlight_val_release.jsonl"
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    print(f"device={device} cuda={torch.cuda.is_available()}")
    rows = []
    if not args.skip_baselines and not args.use_sf:
        rand = random_baseline(gt_val)
        cos = cosine_baseline(gt_val, feat_root)
        rows.append(("random scores", rand["mAP"], rand["Hit1"], "-"))
        rows.append(("CLIP cosine", cos["mAP"], cos["Hit1"], "-"))
        print(f"random mAP={rand['mAP']:.2f} Hit1={rand['Hit1']:.2f}")
        print(f"cosine mAP={cos['mAP']:.2f} Hit1={cos['Hit1']:.2f}")

    results = []
    for seed in seeds:
        r = train_one(seed, args.use_sf, args.epochs, args.batch_size, args.lr, device, feat_root)
        results.append(r)
    mAPs = [r["mAP"] for r in results]
    hits = [r["Hit1"] for r in results]
    label = "trained (CLIP+SlowFast)" if args.use_sf else "trained (CLIP)"
    print(f"RESULT {label} params={results[0]['params']} epoch_time_s={results[0]['epoch_time_s']:.1f}")
    print(f"RESULT {label} mAP mean={np.mean(mAPs):.2f} std={np.std(mAPs):.2f} Hit1 mean={np.mean(hits):.2f} std={np.std(hits):.2f}")
    print(f"RESULT per_seed={results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
