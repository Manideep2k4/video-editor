## WHY: Capped improvement experiments for the QVHighlights highlight scorer
## WHAT: Variant A (BLIP fusion), B (ranking loss), C (contrastive projection), round2 steps 1-4
## RAISES: FileNotFoundError if feature cache missing (run features.py first)
## CHANGE HERE: Loss weights, model depth, smoothing kernel
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import build_target
from features import CACHE, DATA_ROOT, FEAT_ROOT, FeatureCache, MAX_L, MAX_T, _read, load_jsonl

ROOT = Path(__file__).resolve().parent
MOMENT_DETR = ROOT / "data" / "moment_detr"
sys.path.insert(0, str(MOMENT_DETR))
import standalone_eval.eval as official_eval  # noqa: E402

# Run official metric functions serially in-process (avoids spawn overhead / DLL pressure).
class _SerialPool:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def imap_unordered(self, fn, iterable, chunksize=1):
        yield from (fn(x) for x in iterable)

official_eval.mp = type("_MP", (), {"Pool": _SerialPool})


def eval_highlight(submission, ground_truth, verbose=False):
    return official_eval.eval_highlight(submission, ground_truth, verbose=verbose)

TRAIN_RECS = load_jsonl(DATA_ROOT / "highlight_train_release.jsonl")
VAL_RECS = load_jsonl(DATA_ROOT / "highlight_val_release.jsonl")


def eval_hl(preds: list[dict], gt: list[dict]) -> tuple[float, float]:
    m = eval_highlight(preds, gt, verbose=False)["HL-min-VeryGood"]
    return float(m["HL-mAP"]), float(m["HL-Hit1"])


def make_preds(recs: list[dict], scores: list[np.ndarray]) -> list[dict]:
    out = []
    for r, s in zip(recs, scores):
        out.append({
            "qid": int(r["qid"]), "query": r.get("query", ""), "vid": r["vid"],
            "pred_relevant_windows": [[0.0, float(r["duration"]), 1.0]],
            "pred_saliency_scores": [float(x) for x in s],
        })
    return out


def cosine_np(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32)
    t = t.astype(np.float32)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
    t = t / (np.linalg.norm(t) + 1e-8)
    return v @ t


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-8)


def smooth(scores: np.ndarray, k: int) -> np.ndarray:
    """Centered moving average with edge padding, same length as input."""
    if k == 1:
        return scores
    pad = k // 2
    padded = np.pad(scores, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(k, np.float32) / k, mode="valid")


def binary_target(rec: dict) -> np.ndarray:
    """1 if ANY annotator gave >= 4 (matches eval.py: (scores >= 4).astype(float) -> any)."""
    n = int(float(rec["duration"]) / 2)
    y = np.zeros(n, np.float32)
    for cid, scores in zip(rec.get("relevant_clip_ids", []), rec.get("saliency_scores", [])):
        if 0 <= int(cid) < n and scores and max(scores) >= 4:
            y[int(cid)] = 1.0
    return y


class Split:
    """Indexed view over RAM-cached features for one split."""

    def __init__(self, recs: list[dict], cache: FeatureCache):
        self.recs = recs
        self.cache = cache
        self.lhs_len = np.asarray(cache.arr["clip_lhs_len"], dtype=np.int64)
        self.vid_i = np.array([cache.vid_idx[r["vid"]] for r in recs], dtype=np.int64)
        self.qid_i = np.array([cache.qid_idx[int(r["qid"])] for r in recs], dtype=np.int64)
        self.mean_y = []
        self.bin_y = []
        self.n = []
        for r in recs:
            my = build_target(r["duration"], r.get("relevant_clip_ids", []), r.get("saliency_scores", []))
            by = binary_target(r)
            n = min(int(cache.arr["clip_v_len"][cache.vid_idx[r["vid"]]]), len(my), len(by))
            self.mean_y.append(my[:n])
            self.bin_y.append(by[:n])
            self.n.append(n)

    def batch(self, idx: list[int], use_lhs: bool = False) -> dict:
        t_max = max(self.n[i] for i in idx)
        bsz = len(idx)
        vi, qi = self.vid_i[idx], self.qid_i[idx]
        a = self.cache.arr
        vid = torch.from_numpy(np.asarray(a["clip_v"][vi, :t_max], dtype=np.float32))
        text = torch.from_numpy(np.asarray(a["clip_t"][qi], dtype=np.float32))
        mask = torch.zeros((bsz, t_max), dtype=torch.float32)
        my = torch.zeros((bsz, t_max), dtype=torch.float32)
        by = torch.zeros((bsz, t_max), dtype=torch.float32)
        for j, i in enumerate(idx):
            n = self.n[i]
            mask[j, :n] = 1.0
            my[j, :n] = torch.from_numpy(self.mean_y[i])
            by[j, :n] = torch.from_numpy(self.bin_y[i])
        out = {"vid": vid, "text": text, "mask": mask, "mean_y": my, "bin_y": by, "idx": idx}
        if use_lhs:
            l_max = int(self.lhs_len[qi].max())
            out["lhs"] = torch.from_numpy(np.asarray(a["clip_lhs"][qi, :l_max], dtype=np.float32))
            lm = torch.zeros((bsz, l_max), dtype=torch.float32)
            for j, q in enumerate(qi):
                lm[j, :self.lhs_len[q]] = 1.0
            out["lhs_mask"] = lm
        return out


def clip_cosine_split(split: Split, use_blip: bool = False) -> list[np.ndarray]:
    """CLIP scores from cache; BLIP scores read on the fly (val only, no BLIP cache)."""
    a = split.cache.arr
    out = []
    for i, n in enumerate(split.n):
        if use_blip:
            r = split.recs[i]
            v = _read(FEAT_ROOT / "blip_video_features" / f"{r['vid']}.npz")[:n]
            t = _read(FEAT_ROOT / "blip_aug_text_features_openai" / f"qid{int(r['qid'])}.npz", "pooler_output")
        else:
            v = a["clip_v"][split.vid_i[i], :n]
            t = a["clip_t"][split.qid_i[i]]
        out.append(cosine_np(v, t))
    return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pairwise_rank(scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean softplus(-(s_i - s_j)) over ordered clip pairs with target_i > target_j."""
    gt = (target[:, :, None] > target[:, None, :]).float() * (mask[:, :, None] * mask[:, None, :])
    diff = scores[:, :, None] - scores[:, None, :]
    losses = torch.nn.functional.softplus(-diff) * gt
    return losses.sum() / gt.sum().clamp(min=1)


class ConvHead(nn.Module):
    def __init__(self, d: int = 256, n_layers: int = 2, extra_dim: int = 0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(5.0))
        self.proj = nn.Linear(512, d)
        in_dim = 1 + 512 + d + 512 + extra_dim
        layers: list[nn.Module] = []
        dim = in_dim
        for _ in range(n_layers):
            layers += [nn.Conv1d(dim, d, 1), nn.ReLU()]
            dim = d
        layers.append(nn.Conv1d(dim, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, vid: torch.Tensor, text: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        t = vid.shape[1]
        cos = nn.functional.cosine_similarity(vid, text[:, None, :].expand(-1, t, -1), dim=-1)
        parts = [cos[:, :, None], vid, self.proj(vid), text[:, None, :].expand(-1, t, -1)]
        if extra is not None:
            parts.append(extra)
        x = torch.cat(parts, dim=-1).transpose(1, 2)
        return self.scale * cos + self.net(x).squeeze(1)


class TextCrossAttnHead(nn.Module):
    def __init__(self, d: int = 256):
        super().__init__()
        self.vid_proj = nn.Linear(512, d)
        self.tok_proj = nn.Linear(512, d)
        self.attn = nn.MultiheadAttention(d, num_heads=4, dropout=0.1, batch_first=True)
        self.head = ConvHead(d=d, n_layers=2, extra_dim=d)

    def forward(self, vid: torch.Tensor, text: torch.Tensor,
                lhs: torch.Tensor, lhs_mask: torch.Tensor) -> torch.Tensor:
        t = vid.shape[1]
        q = self.vid_proj(vid)
        k = self.tok_proj(lhs)
        key_pad = lhs_mask < 0.5
        attn_out, _ = self.attn(q, k, k, key_padding_mask=key_pad, need_weights=False)
        return self.head(vid, text, attn_out)


class TemporalTransformerHead(nn.Module):
    def __init__(self, d: int = 256):
        super().__init__()
        self.vid_proj = nn.Linear(512, d)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=4 * d,
                                                   dropout=0.25, batch_first=True, activation="relu")
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = ConvHead(d=d, n_layers=1, extra_dim=d)

    def forward(self, vid: torch.Tensor, text: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.transformer(self.vid_proj(vid), src_key_padding_mask=mask < 0.5)
        return self.head(vid, text, h)


class ContrastiveProjection(nn.Module):
    """Shared linear projection (init identity) on CLIP text and video, cosine scoring."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(512, 512)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(512))
            self.proj.bias.zero_()
        self.logit_scale = nn.Parameter(torch.tensor(10.0))

    def forward(self, vid: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        t = vid.shape[1]
        v = self.proj(vid)
        q = self.proj(text)[:, None, :].expand(-1, t, -1)
        return self.logit_scale * nn.functional.cosine_similarity(v, q, dim=-1)


def run_variant_a(cache: FeatureCache) -> None:
    val = Split(VAL_RECS, cache)
    clip = clip_cosine_split(val, use_blip=False)
    blip = clip_cosine_split(val, use_blip=True)
    b_map, b_hit = eval_hl(make_preds(VAL_RECS, blip), VAL_RECS)
    fuse = [0.5 * (zscore(c) + zscore(b)) for c, b in zip(clip, blip)]
    f_map, f_hit = eval_hl(make_preds(VAL_RECS, fuse), VAL_RECS)
    print(f"VARIANT A BLIP-cosine mAP={b_map:.2f} Hit1={b_hit:.2f}")
    print(f"VARIANT A zscore-fusion mAP={f_map:.2f} Hit1={f_hit:.2f}")


def run_smoothing(cache: FeatureCache) -> None:
    val = Split(VAL_RECS, cache)
    clip = clip_cosine_split(val, use_blip=False)
    for k in (1, 3, 5, 7):
        sm = [smooth(s, k) for s in clip]
        m, h = eval_hl(make_preds(VAL_RECS, sm), VAL_RECS)
        print(f"SMOOTH k={k} mAP={m:.2f} Hit1={h:.2f}")


def train_variant(name: str, kind: str, seeds: list[int], epochs: int,
                  cache: FeatureCache, smooth_k: int = 1, params: dict | None = None) -> None:
    params = params or {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val = Split(TRAIN_RECS, cache), Split(VAL_RECS, cache)
    t0 = time.time()
    rows = []
    for seed in seeds:
        set_seed(seed)
        if kind == "contrastive":
            model = ContrastiveProjection()
        elif kind == "crossattn":
            model = TextCrossAttnHead()
        elif kind == "transformer":
            model = TemporalTransformerHead()
        else:
            model = ConvHead()
        model = model.to(device)
        wd = params.get("weight_decay", 1e-4)
        opt = torch.optim.AdamW(model.parameters(), lr=params.get("lr", 1e-3), weight_decay=wd)
        best = (-1.0, -1.0, -1)
        for epoch in range(1, epochs + 1):
            model.train()
            order = list(range(len(train.recs)))
            random.shuffle(order)
            for start in range(0, len(order), 64):
                b = train.batch(order[start:start + 64], use_lhs=(kind == "crossattn"))
                vid, text = b["vid"].to(device), b["text"].to(device)
                mask, my, by = b["mask"].to(device), b["mean_y"].to(device), b["bin_y"].to(device)
                if kind == "contrastive":
                    s = model(vid, text)
                    pos = (my > 0).float() * mask
                    valid = mask[:, None, :] > 0.5
                    logits = (s[:, :, None] - s[:, None, :]).masked_fill(~valid, -1e9)
                    log_probs = torch.log_softmax(logits, dim=-1)
                    loss = -(log_probs * pos[:, :, None]).sum() / pos.sum().clamp(min=1)
                else:
                    if kind == "crossattn":
                        s = model(vid, text, b["lhs"].to(device), b["lhs_mask"].to(device))
                    elif kind == "transformer":
                        s = model(vid, text, mask)
                    else:
                        s = model(vid, text)
                    if kind == "rank_mse":
                        loss = ((s - my) ** 2 * mask).sum() / mask.sum().clamp(min=1)
                        loss = loss + 0.5 * pairwise_rank(s, my, mask)
                    else:  # metric-aligned bce + rank
                        bce = nn.functional.binary_cross_entropy_with_logits(s, by, reduction="none")
                        loss = (bce * mask).sum() / mask.sum().clamp(min=1)
                        loss = loss + 0.5 * pairwise_rank(s, by, mask)
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            preds = []
            with torch.no_grad():
                for start in range(0, len(val.recs), 64):
                    b = val.batch(list(range(start, min(start + 64, len(val.recs)))), use_lhs=(kind == "crossattn"))
                    vid, text, mask = b["vid"].to(device), b["text"].to(device), b["mask"].to(device)
                    if kind == "contrastive":
                        s = model(vid, text)
                    elif kind == "crossattn":
                        s = model(vid, text, b["lhs"].to(device), b["lhs_mask"].to(device))
                    elif kind == "transformer":
                        s = model(vid, text, mask)
                    else:
                        s = model(vid, text)
                    s = s.cpu().numpy()
                    for j, rec_i in enumerate(b["idx"]):
                        n = val.n[rec_i]
                        sc = s[j, :n]
                        if smooth_k > 1:
                            sc = smooth(sc, smooth_k)
                        preds.append(sc)
            m, h = eval_hl(make_preds(VAL_RECS, preds), VAL_RECS)
            if m > best[0]:
                best = (m, h, epoch)
        rows.append(best)
        print(f"{name} seed={seed} best={best[0]:.2f}/{best[1]:.2f} e{best[2]}", flush=True)
    ms = [r[0] for r in rows]
    hs = [r[1] for r in rows]
    n_params = sum(p.numel() for p in model.parameters())
    print(f"RESULT {name} params={n_params} mAP={np.mean(ms):.2f}+-{np.std(ms):.2f} "
          f"Hit1={np.mean(hs):.2f}+-{np.std(hs):.2f} time={time.time()-t0:.1f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cache", "A", "smooth", "B", "C", "r2_2", "r2_3", "r2_4"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--smooth-k", type=int, default=3)
    args = ap.parse_args()
    if args.step == "cache":
        from features import build_cache
        build_cache()
        return 0
    cache = FeatureCache.ensure()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.step == "A":
        run_variant_a(cache)
    elif args.step == "smooth":
        run_smoothing(cache)
    elif args.step == "B":
        train_variant("VARIANT B", "rank_mse", seeds, args.epochs, cache)
    elif args.step == "C":
        train_variant("VARIANT C", "contrastive", seeds, args.epochs, cache)
    elif args.step == "r2_2":
        train_variant("R2-2 metric-aligned", "bce_rank", seeds, args.epochs, cache)
    elif args.step == "r2_3":
        train_variant("R2-3 text-crossattn", "crossattn", seeds, args.epochs, cache)
    elif args.step == "r2_4":
        train_variant("R2-4 temporal-transformer", "transformer", seeds, args.epochs,
                      cache, smooth_k=args.smooth_k, params={"weight_decay": 1e-2})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
