## WHY: Disk-backed memmap feature cache for QVHighlights (low RAM)
## WHAT: Builds indexed .npy arrays for CLIP video + text features (git-ignored)
## RAISES: FileNotFoundError if raw feature dirs missing
## CHANGE HERE: Cache layout, feature keys, max token length
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FEAT_ROOT = ROOT / "data" / "qvh_features"
DATA_ROOT = ROOT / "data" / "moment_detr" / "data"
CACHE = ROOT / "data" / "cache"
MAX_T = 75
MAX_L = 64


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _read(path: Path, key: str = "features") -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z[key])


def _mmap(name: str, shape: tuple, dtype) -> np.memmap:
    return np.lib.format.open_memmap(CACHE / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)


def build_cache() -> None:
    recs = load_jsonl(DATA_ROOT / "highlight_train_release.jsonl") + load_jsonl(DATA_ROOT / "highlight_val_release.jsonl")
    vids = sorted({r["vid"] for r in recs})
    qids = sorted({int(r["qid"]) for r in recs})
    vid_idx = {v: i for i, v in enumerate(vids)}
    qid_idx = {q: i for i, q in enumerate(qids)}
    nv, nq = len(vids), len(qids)
    print(f"cache build: {nv} vids, {nq} qids", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    clip_v = _mmap("clip_v", (nv, MAX_T, 512), np.float16)
    clip_v_len = np.zeros(nv, np.int16)
    for i, v in enumerate(vids):
        cv = _read(FEAT_ROOT / "clip_features" / f"{v}.npz")
        clip_v[i, :len(cv)] = cv
        clip_v_len[i] = len(cv)
        if (i + 1) % 2000 == 0:
            print(f"  video {i+1}/{nv}", flush=True)
    clip_v.flush()
    del clip_v
    np.save(CACHE / "clip_v_len.npy", clip_v_len)

    clip_t = np.zeros((nq, 512), np.float16)
    clip_lhs = _mmap("clip_lhs", (nq, MAX_L, 512), np.float16)
    clip_lhs_len = np.zeros(nq, np.int16)
    for i, q in enumerate(qids):
        with np.load(FEAT_ROOT / "clip_text_features" / f"qid{q}.npz", allow_pickle=False) as z:
            clip_t[i] = np.asarray(z["pooler_output"])
            lhs = np.asarray(z["last_hidden_state"])
        clip_lhs[i, :len(lhs)] = lhs
        clip_lhs_len[i] = len(lhs)
        if (i + 1) % 2000 == 0:
            print(f"  text {i+1}/{nq}", flush=True)
    clip_lhs.flush()
    del clip_lhs
    np.save(CACHE / "clip_t.npy", clip_t)
    np.save(CACHE / "clip_lhs_len.npy", clip_lhs_len)
    (CACHE / "meta.json").write_text(json.dumps({"vids": vids, "qids": qids}), encoding="utf-8")
    print("cache done", flush=True)


class FeatureCache:
    def __init__(self):
        meta = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
        self.vid_idx = {v: i for i, v in enumerate(meta["vids"])}
        self.qid_idx = {q: i for i, q in enumerate(meta["qids"])}
        self.arr = {k: np.load(CACHE / f"{k}.npy", mmap_mode="r")
                    for k in ("clip_v", "clip_v_len", "clip_t", "clip_lhs", "clip_lhs_len")}

    @staticmethod
    def ensure():
        if not (CACHE / "meta.json").exists():
            build_cache()
        return FeatureCache()
