## WHY: Zero-shot speech/music/noise labels via a pretrained AudioSet classifier
## WHAT: Loads an AST AudioSet checkpoint, maps its 527 labels to 3 classes, labels 3 s windows
## RAISES: FileNotFoundError/RuntimeError on audio or model load failures
## CHANGE HERE: Model choices, AudioSet->class keyword map, window/hop, score pooling
"""Zero-shot speech/music/noise labelling with a pretrained AudioSet AST model.

Default: MIT/ast-finetuned-audioset-10-10-0.4593 (86M params, ~346 MB safetensors).
Small fallback when memory is low: bookbot/distil-ast-audioset (44M params, ~176 MB).
Both are ASTForAudioClassification checkpoints with AudioSet's 527 multi-label ontology.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from extract_embeddings import SR, load_audio, windows

DEFAULT_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
SMALL_MODEL = "bookbot/distil-ast-audioset"
WIN_S = 3.0
LABELS = ("speech", "music", "noise")

# Ordered rules: first match wins. Music (incl. singing) is checked before speech.
MUSIC_WORDS = (
    "music", "musical", "singing", "song", "singer", "choir", "choral", "chorus",
    "opera", "instrument", "guitar", "piano", "keyboard", "organ", "synthesizer",
    "drum", "percussion", "cymbal", "violin", "viola", "cello", "harp", "banjo",
    "ukulele", "mandolin", "flute", "clarinet", "saxophone", "trumpet", "trombone",
    "horn", "accordion", "harmonica", "orchestra", "band", "jazz", "blues", "rock",
    "pop", "rap", "hip hop", "classical", "reggae", "country", "disco", "techno",
    "melody", "rhythm", "beat", "karaoke", "lullaby", "fanfare", "tune",
)
SPEECH_WORDS = (
    "speech", "voice", "talk", "conversation", "narration", "monologue", "dialogue",
    "whisper", "shout", "scream", "laugh", "cry", "cough", "sneeze", "breath",
    "groan", "grunt", "cheer", "human", "telephone", "interview", "podcast",
    "announcement", "recitation", "reading", "babble", "murmur",
)


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    for w in words:
        if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", text):
            return True
    return False


def map_audioset_label(name: str) -> str:
    """Map one AudioSet ontology label to speech / music / noise.

    Singing and vocal music map to 'music' (never to 'speech').
    """
    t = name.lower().replace("_", " ")
    if "speech synthesizer" in t or "synthesizer" in t and "speech" in t:
        return "speech"
    if _has_word(t, MUSIC_WORDS):
        return "music"
    if _has_word(t, SPEECH_WORDS):
        return "speech"
    return "noise"


def group_indices(id2label: dict[int, str] | list[str]) -> dict[str, list[int]]:
    """Group AudioSet class indices into the three coarse labels."""
    items = id2label.items() if isinstance(id2label, dict) else enumerate(id2label)
    groups: dict[str, list[int]] = {c: [] for c in LABELS}
    for idx, name in items:
        groups[map_audioset_label(str(name))].append(int(idx))
    return groups


def class_scores(logits: np.ndarray, groups: dict[str, list[int]], top_k: int = 3) -> np.ndarray:
    """Turn [N, 527] multi-label logits into [N, 3] class scores.

    Uses sigmoid (AudioSet is multi-label BCE) and the mean of the top-k active
    labels per group, so groups with many similar labels do not dominate.
    """
    x = np.asarray(logits, dtype=np.float32)
    p = 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
    out = np.zeros((len(x), len(LABELS)), dtype=np.float32)
    for j, cls in enumerate(LABELS):
        idx = groups.get(cls, [])
        if not idx:
            continue
        sub = p[:, idx]
        k = min(top_k, sub.shape[1])
        if k == 1:
            out[:, j] = sub.max(axis=1)
        else:
            top = np.partition(sub, -k, axis=1)[:, -k:]
            out[:, j] = top.mean(axis=1)
    return out


class AudioSetZeroShot:
    """Thin wrapper around an AST AudioSet checkpoint."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu", *,
                 allow_small_fallback: bool = True):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self.torch = torch
        self.device = device
        self.model_name = model_name
        try:
            self.fe = AutoFeatureExtractor.from_pretrained(model_name)
            try:
                self.model = AutoModelForAudioClassification.from_pretrained(
                    model_name, use_safetensors=True
                ).to(device)
            except Exception:
                self.model = AutoModelForAudioClassification.from_pretrained(model_name).to(device)
        except (RuntimeError, MemoryError) as exc:
            msg = str(exc).lower()
            oom = any(k in msg for k in ("out of memory", "oom", "cuda", "memory"))
            if not (allow_small_fallback and oom and model_name == DEFAULT_MODEL):
                raise
            print(f"Low memory loading {model_name}; falling back to {SMALL_MODEL}", file=sys.stderr)
            self.model_name = SMALL_MODEL
            self.fe = AutoFeatureExtractor.from_pretrained(SMALL_MODEL)
            self.model = AutoModelForAudioClassification.from_pretrained(
                SMALL_MODEL, use_safetensors=True
            ).to(device)
        self.model.eval()
        self.id2label = self.model.config.id2label
        self.groups = group_indices(self.id2label)

    def predict(self, chunks: list[np.ndarray]) -> tuple[list[str], np.ndarray]:
        inputs = self.fe([c.tolist() for c in chunks], sampling_rate=SR,
                         return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            logits = self.model(**inputs).logits.detach().cpu().numpy()
        scores = class_scores(logits, self.groups)
        pred = scores.argmax(axis=1)
        return [LABELS[int(i)] for i in pred], scores


def label_audio(path: str, model_path: str = DEFAULT_MODEL, *, device: str = "cpu",
                win_s: float = WIN_S, hop_s: float | None = None,
                batch_size: int = 4,
                embedder: AudioSetZeroShot | None = None) -> list[tuple[float, float, str]]:
    """Label an audio file as [(start, end, label), ...]; same format as label.py."""
    model = embedder or AudioSetZeroShot(model_path, device=device)
    arr = load_audio(path)
    dur = len(arr) / SR
    spans: list[tuple[float, float, str]] = []
    chunk_list = list(windows(arr, sr=SR, win_s=win_s, hop_s=hop_s))
    for i in range(0, len(chunk_list), batch_size):
        batch = chunk_list[i:i + batch_size]
        preds, _ = model.predict([c for _, c in batch])
        for (start_s, _), lab in zip(batch, preds):
            end = min(dur, start_s + win_s)
            spans.append((float(start_s), float(end), lab))
    return _merge_spans(spans)


def _merge_spans(spans: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    merged: list[tuple[float, float, str]] = []
    for s, e, lab in spans:
        if merged and merged[-1][2] == lab and abs(merged[-1][1] - s) < 1e-3:
            merged[-1] = (merged[-1][0], e, lab)
        else:
            merged.append((s, e, lab))
    return merged


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="audio file to label")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--small", action="store_true", help=f"use {SMALL_MODEL}")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hop-s", type=float, default=WIN_S)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args(argv)
    model = SMALL_MODEL if args.small else args.model
    spans = label_audio(args.path, model, device=args.device, hop_s=args.hop_s,
                        batch_size=args.batch_size)
    print(json.dumps(spans, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
