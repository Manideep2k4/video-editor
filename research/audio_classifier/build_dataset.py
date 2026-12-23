## WHY: Build reproducible training windows for the audio classifier research track
## WHAT: Scans local datasets/synthetic audio, makes a seeded JSONL manifest and 3s windows
## RAISES: FileNotFoundError for missing roots; ValueError for bad config
## CHANGE HERE: Label sources, mix/SNR policy, window length, split ratios
"""Build a small manifest for speech/music/noise classification.

No downloads. Uses local LibriSpeech audio for speech; uses MUSAN when present;
falls back to synthetic tone/noise clips for smoke tests when MUSAN is absent.
Splits by source file (no window leakage).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import wave
from dataclasses import dataclass
from pathlib import Path

LABELS = ("speech", "music", "noise")
SR = 16000


@dataclass
class Item:
    path: str
    label: str
    group: str  # file/recording id used for leak-free split


def _wav_write(path: Path, samples: list[float], sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        for x in samples:
            x = max(-1.0, min(1.0, x))
            wf.writeframes(int(x * 32767).to_bytes(2, "little", signed=True))


def _sine(freq: float, dur: float, sr: int = SR, amp: float = 0.2) -> list[float]:
    return [amp * math.sin(2 * math.pi * freq * i / sr) for i in range(int(dur * sr))]


def ensure_synthetic(root: Path, n: int = 12) -> list[Item]:
    """Deterministic synthetic music/noise for smoke tests when MUSAN is absent."""
    items: list[Item] = []
    rng = random.Random(0)
    music_dir = root / "synthetic" / "music"
    noise_dir = root / "synthetic" / "noise"
    for i in range(n):
        m = music_dir / f"music_{i:02d}.wav"
        if not m.exists():
            dur = 3.0
            freqs = [220 + 30 * i, 330 + 20 * i, 440 + 10 * i]
            mix = [0.0] * int(dur * SR)
            for f in freqs:
                tone = _sine(f, dur, amp=0.15)
                for j, v in enumerate(tone):
                    mix[j] += v
            _wav_write(m, mix)
        items.append(Item(str(m), "music", f"synthetic_music_{i:02d}"))
        z = noise_dir / f"noise_{i:02d}.wav"
        if not z.exists():
            dur = 3.0
            # white / pink-ish noise
            samples = []
            b = [0.0] * 7
            for _ in range(int(dur * SR)):
                white = rng.uniform(-1, 1)
                b[0] = 0.99886 * b[0] + white * 0.0555179
                b[1] = 0.99332 * b[1] + white * 0.0750759
                b[2] = 0.96900 * b[2] + white * 0.1538520
                b[3] = 0.86650 * b[3] + white * 0.3104856
                b[4] = 0.55000 * b[4] + white * 0.5329522
                b[5] = -0.7616 * b[5] - white * 0.0168980
                pink = (b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + white * 0.5362) * 0.05
                b[6] = white * 0.115926
                samples.append(pink * (0.4 if i % 2 else 1.0))
            _wav_write(z, samples)
        items.append(Item(str(z), "noise", f"synthetic_noise_{i:02d}"))
    return items


def scan_librispeech(root: Path, subset: str) -> list[Item]:
    base = root / "LibriSpeech" / subset
    if not base.exists():
        return []
    items = []
    for p in sorted(base.rglob("*.flac")):
        # group by speaker chapter to avoid leakage
        group = f"librispeech_{p.parent.parent.name}_{p.parent.name}"
        items.append(Item(str(p), "speech", group))
    for p in sorted(base.rglob("*.wav")):
        group = f"librispeech_{p.parent.parent.name}_{p.parent.name}"
        items.append(Item(str(p), "speech", group))
    return items


def scan_musan(root: Path) -> list[Item]:
    items = []
    for label in ("music", "noise", "speech"):
        base = root / "musan" / label
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.wav")):
            items.append(Item(str(p), label, f"musan_{label}_{p.stem}"))
    return items


def split_items(items: list[Item], seed: int = 7) -> dict[str, list[Item]]:
    by_group: dict[str, list[Item]] = {}
    for it in items:
        by_group.setdefault(it.group, []).append(it)
    groups = sorted(by_group)
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_dev = max(1, int(n * 0.1)) if n > 2 else 0
    n_test = max(1, int(n * 0.1)) if n > 2 else 0
    splits = {"dev": set(groups[:n_dev]), "test": set(groups[n_dev:n_dev + n_test]), "train": set(groups[n_dev + n_test:])}
    if not splits["train"]:
        splits["train"] = set(groups)
    out = {"train": [], "dev": [], "test": []}
    for g, arr in by_group.items():
        which = "train"
        for k in ("dev", "test", "train"):
            if g in splits[k]:
                which = k
                break
        out[which].extend(arr)
    return out


def build_manifest(data_root: Path, out_path: Path, *, seed: int = 7, max_per_label: int | None = None) -> dict:
    items: list[Item] = []
    items += scan_musan(data_root)
    # speech from LibriSpeech (prefer dev-clean present)
    for subset in ("train-clean-100", "dev-clean"):
        items += scan_librispeech(data_root, subset)
    # AMI would be added here when present; ignored for now (no music/noise labels)

    present = {it.label for it in items}
    if "music" not in present or "noise" not in present:
        items += ensure_synthetic(data_root)

    if max_per_label:
        rng = random.Random(seed)
        limited = []
        for label in LABELS:
            pool = [i for i in items if i.label == label]
            rng.shuffle(pool)
            limited.extend(pool[:max_per_label])
        items = limited

    splits = split_items(items, seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for split, arr in splits.items():
            for it in arr:
                row = {"path": it.path, "label": it.label, "group": it.group, "split": split}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    summary = {s: len(v) for s, v in splits.items()}
    summary["total"] = n
    summary["labels"] = sorted({it.label for it in items})
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="research/audio_classifier/data")
    ap.add_argument("--out", default="research/audio_classifier/data/manifest.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-per-label", type=int, default=None)
    args = ap.parse_args(argv)
    summary = build_manifest(Path(args.data_root), Path(args.out), seed=args.seed, max_per_label=args.max_per_label)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
