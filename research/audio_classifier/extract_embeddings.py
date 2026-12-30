## WHY: Turn audio windows into cached embeddings for cheap classifier training
## WHAT: Reads manifest JSONL, loads audio, extracts frozen encoder embeddings, saves .npy
## RAISES: RuntimeError/ValueError on decode/model issues; skips existing outputs when resumable
## CHANGE HERE: Encoder choice, windowing, pooling, feature format
"""Extract frozen audio embeddings for the research classifier.

Resumable: existing .npy files are skipped unless --force.
Default encoder: facebook/wav2vec2-base (small, CPU-viable). Can be changed via --model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SR = 16000
WIN_S = 3.0


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """Load mono float32 audio via ffmpeg (handles wav/flac/mp3)."""
    import subprocess

    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-ac", "1", "-ar", str(sr), "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "ignore")[-300:])
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("empty audio")
    return arr


def windows(arr: np.ndarray, sr: int = SR, win_s: float = WIN_S, hop_s: float | None = None):
    win = int(sr * win_s)
    hop = int(sr * (hop_s or win_s))
    if len(arr) < win:
        pad = np.zeros(win, dtype=np.float32)
        pad[: len(arr)] = arr
        yield 0.0, pad
        return
    for start in range(0, len(arr) - win + 1, hop):
        yield start / sr, arr[start:start + win]


class Wav2Vec2Embedder:
    def __init__(self, model_name: str, device: str = "cpu"):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel

        self.torch = torch
        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained(model_name)
        try:
            self.model = AutoModel.from_pretrained(model_name, use_safetensors=True).to(device)
        except Exception:  # noqa: BLE001
            # Fallback for environments/models without safetensors; may require torch>=2.6.
            self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()
        self.dim = int(self.model.config.hidden_size)

    def embed(self, batch: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        inputs = self.fe([x.tolist() for x in batch], sampling_rate=SR, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model(**inputs)
            # mean-pool time dimension
            hidden = out.last_hidden_state  # [B, T, D]
            emb = hidden.mean(dim=1).cpu().numpy()
        return emb.astype(np.float32)


def feature_path(out_dir: Path, row: dict, start_s: float) -> Path:
    safe = row["group"].replace("/", "_").replace("\\", "_")
    label = row["label"]
    split = row["split"]
    name = f"{safe}__{start_s:.2f}.npy"
    return out_dir / split / label / name


def run(manifest: Path, out_dir: Path, *, model_name: str, device: str, limit: int | None,
        force: bool, max_windows_per_file: int = 3) -> dict:
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit:
        rows = rows[:limit]
    embedder = None
    done = skipped = errors = 0
    for row in rows:
        try:
            arr = load_audio(row["path"])
        except Exception:  # noqa: BLE001
            errors += 1
            continue
        for n, (start_s, chunk) in enumerate(windows(arr)):
            if n >= max_windows_per_file:
                break
            out = feature_path(out_dir, row, start_s)
            if out.exists() and not force:
                skipped += 1
                continue
            if embedder is None:
                embedder = Wav2Vec2Embedder(model_name, device=device)
            out.parent.mkdir(parents=True, exist_ok=True)
            emb = embedder.embed([chunk])[0]
            np.save(out, emb)
            meta = out.with_suffix(".json")
            meta.write_text(json.dumps({**row, "start_s": start_s, "win_s": WIN_S, "model": model_name}, ensure_ascii=False), encoding="utf-8")
            done += 1
    return {"done": done, "skipped": skipped, "errors": errors, "dim": None if embedder is None else embedder.dim}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="research/audio_classifier/data/manifest.jsonl")
    ap.add_argument("--out-dir", default="research/audio_classifier/features")
    ap.add_argument("--model", default="facebook/wav2vec2-base")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None, help="max manifest rows to process")
    ap.add_argument("--max-windows-per-file", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    summary = run(Path(args.manifest), Path(args.out_dir), model_name=args.model, device=args.device,
                  limit=args.limit, force=args.force, max_windows_per_file=args.max_windows_per_file)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
