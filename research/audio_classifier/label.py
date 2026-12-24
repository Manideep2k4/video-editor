## WHY: Expose a small runtime API for labeling audio content by time
## WHAT: Loads saved MLP + cached/online embeddings and returns (start,end,label) spans
## RAISES: FileNotFoundError for missing model; RuntimeError on decode/model errors
## CHANGE HERE: Window/hop, label smoothing, model loading
"""Label audio as speech/music/noise in time spans."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from extract_embeddings import SR, WIN_S, Wav2Vec2Embedder, load_audio, windows
from train_eval import LABELS, load_model


def _smooth(labels: list[str], min_run: int = 1) -> list[str]:
    if min_run <= 1 or not labels:
        return labels
    out = labels[:]
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and out[j] == out[i]:
            j += 1
        if j - i < min_run:
            left = out[i - 1] if i > 0 else None
            right = out[j] if j < len(out) else None
            fill = left or right or out[i]
            for k in range(i, j):
                out[k] = fill
        i = j
    return out


def label_audio(path: str, model_path: str, *, hop_s: float = 1.0, device: str = "cpu",
                encoder_model: str = "facebook/wav2vec2-base") -> list[tuple[float, float, str]]:
    model, mu, sd, labels = load_model(Path(model_path))
    embedder = Wav2Vec2Embedder(encoder_model, device=device)
    arr = load_audio(path)
    spans = []
    for start_s, chunk in windows(arr, sr=SR, win_s=WIN_S, hop_s=hop_s):
        emb = embedder.embed([chunk])
        x = (emb - mu) / (sd + 1e-9)
        pred = int(model.predict(x)[0])
        label = labels[pred] if pred < len(labels) else LABELS[pred]
        end = min(len(arr) / SR, start_s + WIN_S)
        spans.append((float(start_s), float(end), label))
    # merge adjacent same labels
    merged: list[tuple[float, float, str]] = []
    for s, e, lab in spans:
        if merged and merged[-1][2] == lab and abs(merged[-1][1] - s) < 1e-3:
            merged[-1] = (merged[-1][0], e, lab)
        else:
            merged.append((s, e, lab))
    return merged
