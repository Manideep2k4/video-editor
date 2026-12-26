## WHY: Run the trained sklearn head on the exact AST embeddings used in training
## WHAT: Loads (StandardScaler, MLPClassifier, classes) and predicts 3 s windows
## RAISES: FileNotFoundError for missing head; RuntimeError for encoder/decode errors
## CHANGE HERE: Head path, AST checkpoint, window/hop, batch size
"""Trained head inference on MIT AST hidden-state embeddings.

Embedding = hidden_states[-1].mean(dim=1) from ASTForAudioClassification with
output_hidden_states=True (16 kHz mono, 3 s windows, fp32 CPU OK).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from editor.index.audio_head import ASTEmbedder, DEFAULT_ENCODER, SR, TrainedHead, label_audio, load_audio, windows
except Exception:  # research-script fallback
    from extract_embeddings import SR, load_audio, windows
    DEFAULT_ENCODER = "MIT/ast-finetuned-audioset-10-10-0.4593"

    class ASTEmbedder:  # type: ignore[no-redef]
        def __init__(self, model_name: str = DEFAULT_ENCODER, device: str = "cpu"):
            import torch
            from transformers import ASTFeatureExtractor, ASTForAudioClassification
            self.torch = torch
            self.device = device
            self.fe = ASTFeatureExtractor.from_pretrained(model_name)
            try:
                self.model = ASTForAudioClassification.from_pretrained(model_name, output_hidden_states=True, use_safetensors=True).to(device)
            except Exception:
                self.model = ASTForAudioClassification.from_pretrained(model_name, output_hidden_states=True).to(device)
            self.model.eval()
        def embed(self, chunks):
            inputs = self.fe([c.tolist() for c in chunks], sampling_rate=SR, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.no_grad():
                out = self.model(**inputs, output_hidden_states=True)
            hidden = out.hidden_states[-1]
            return hidden.mean(dim=1).detach().cpu().numpy().astype(np.float32)

    class TrainedHead:  # type: ignore[no-redef]
        def __init__(self, head_path=DEFAULT_HEAD, *, encoder_model: str = DEFAULT_ENCODER, device: str = "cpu", embedder=None):
            import joblib
            self.scaler, self.mlp, classes = joblib.load(head_path)
            self.classes = [str(c) for c in classes]
            self.embedder = embedder or ASTEmbedder(encoder_model, device=device)
        def predict(self, chunks):
            x = self.scaler.transform(self.embedder.embed(chunks))
            probs = self.mlp.predict_proba(x)
            best = probs.argmax(axis=1)
            return [self.classes[int(i)] for i in best], probs.max(axis=1).astype(np.float32)

    def label_audio(path, head_path=DEFAULT_HEAD, *, hop_s: float = WIN_S, win_s: float = WIN_S, device: str = "cpu", encoder_model: str = DEFAULT_ENCODER, batch_size: int = 4, head=None):  # type: ignore[no-redef]
        model = head or TrainedHead(head_path, encoder_model=encoder_model, device=device)
        arr = load_audio(path)
        dur = len(arr) / SR
        chunk_list = list(windows(arr, sr=SR, win_s=win_s, hop_s=hop_s))
        raw = []
        for i in range(0, len(chunk_list), batch_size):
            batch = chunk_list[i:i + batch_size]
            preds, confs = model.predict([c for _, c in batch])
            for (start_s, _), lab, conf in zip(batch, preds, confs):
                raw.append((float(start_s), float(min(dur, start_s + win_s)), lab, float(conf)))
        merged = []
        for s,e,lab,conf in raw:
            if merged and merged[-1][2]==lab and abs(merged[-1][1]-s)<1e-3:
                a,_,_,c=merged[-1]; merged[-1]=(a,e,lab,(c+conf)/2.0)
            else: merged.append((s,e,lab,conf))
        return merged


DEFAULT_HEAD = Path(__file__).resolve().parent / "models" / "head.joblib"
DEFAULT_ENCODER = "MIT/ast-finetuned-audioset-10-10-0.4593"
WIN_S = 3.0
LABELS = ("speech", "music", "noise")


class ASTEmbedder:
    """Frozen AST encoder producing 768-d token-mean hidden states."""

    def __init__(self, model_name: str = DEFAULT_ENCODER, device: str = "cpu"):
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        self.torch = torch
        self.device = device
        self.fe = ASTFeatureExtractor.from_pretrained(model_name)
        try:
            self.model = ASTForAudioClassification.from_pretrained(
                model_name, output_hidden_states=True, use_safetensors=True
            ).to(device)
        except Exception:
            self.model = ASTForAudioClassification.from_pretrained(
                model_name, output_hidden_states=True
            ).to(device)
        self.model.eval()

    def embed(self, chunks: list[np.ndarray]) -> np.ndarray:
        inputs = self.fe([c.tolist() for c in chunks], sampling_rate=SR,
                         return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            out = self.model(**inputs, output_hidden_states=True)
        hidden = out.hidden_states[-1]  # [B, T, D]
        return hidden.mean(dim=1).detach().cpu().numpy().astype(np.float32)


class TrainedHead:
    def __init__(self, head_path: str | Path = DEFAULT_HEAD, *,
                 encoder_model: str = DEFAULT_ENCODER, device: str = "cpu",
                 embedder: ASTEmbedder | None = None):
        import joblib

        self.scaler, self.mlp, classes = joblib.load(head_path)
        self.classes = [str(c) for c in classes]
        self.embedder = embedder or ASTEmbedder(encoder_model, device=device)

    def predict(self, chunks: list[np.ndarray]) -> tuple[list[str], np.ndarray]:
        x = self.scaler.transform(self.embedder.embed(chunks))
        probs = self.mlp.predict_proba(x)
        best = probs.argmax(axis=1)
        return [self.classes[int(i)] for i in best], probs.max(axis=1).astype(np.float32)


def label_audio(path: str, head_path: str | Path = DEFAULT_HEAD, *,
                hop_s: float = WIN_S, win_s: float = WIN_S, device: str = "cpu",
                encoder_model: str = DEFAULT_ENCODER, batch_size: int = 4,
                head: TrainedHead | None = None) -> list[tuple[float, float, str, float]]:
    """Return merged [(start, end, label, conf), ...] for an audio file."""
    model = head or TrainedHead(head_path, encoder_model=encoder_model, device=device)
    arr = load_audio(path)
    dur = len(arr) / SR
    chunk_list = list(windows(arr, sr=SR, win_s=win_s, hop_s=hop_s))
    raw: list[tuple[float, float, str, float]] = []
    for i in range(0, len(chunk_list), batch_size):
        batch = chunk_list[i:i + batch_size]
        preds, confs = model.predict([c for _, c in batch])
        for (start_s, _), lab, conf in zip(batch, preds, confs):
            end = min(dur, start_s + win_s)
            raw.append((float(start_s), float(end), lab, float(conf)))
    merged: list[tuple[float, float, str, float]] = []
    for s, e, lab, conf in raw:
        if merged and merged[-1][2] == lab and abs(merged[-1][1] - s) < 1e-3:
            a, _, _, c = merged[-1]
            merged[-1] = (a, e, lab, (c + conf) / 2.0)
        else:
            merged.append((s, e, lab, conf))
    return merged


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--head", default=str(DEFAULT_HEAD))
    ap.add_argument("--encoder", default=DEFAULT_ENCODER)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hop-s", type=float, default=WIN_S)
    args = ap.parse_args(argv)
    spans = label_audio(args.path, args.head, hop_s=args.hop_s,
                        device=args.device, encoder_model=args.encoder)
    print(json.dumps(spans, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
