## WHY: Build realistic seeded evaluation clips from speech, free songs and noise
## WHAT: Mixes 5-15 s labelled segments + short silence gaps into 8 mp4 clips + labels.csv
## RAISES: FileNotFoundError when speech or music sources are missing
## CHANGE HERE: Segment lengths, mix SNR, gap policy, ffmpeg mux settings
"""Create mp4 test clips and a labels.csv compatible with eval_clips.py.

Clip format: 320x240 black video (lavfi color) + 16 kHz AAC audio.
Labels CSV: `file,start,end,label` with label in speech/music/noise/silence.
`silence` is mapped to `noise` by eval_clips.py's ALIASES (3-class evaluation).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
from pathlib import Path

import numpy as np

from extract_embeddings import SR, load_audio

DEFAULT_SPEECH = Path("research/audio_classifier/data/LibriSpeech/dev-clean")
DEFAULT_MUSIC = Path("research/audio_classifier/music")
DEFAULT_OUT = Path("research/audio_classifier/my_clips")


def find_files(root: Path, exts: tuple[str, ...]) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"source folder missing: {root}")
    out = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not out:
        raise FileNotFoundError(f"no audio files in {root}")
    return out


def take_audio(arr: np.ndarray, length: int, rng: random.Random, *, loop: bool) -> np.ndarray:
    """Crop at a random offset, or loop/crop when source is shorter than needed."""
    if arr.size == 0:
        raise ValueError("empty source audio")
    if arr.size >= length:
        start = rng.randrange(0, arr.size - length + 1)
        return arr[start:start + length].astype(np.float32)
    if not loop:
        return np.pad(arr.astype(np.float32), (0, length - arr.size))
    parts = []
    filled = 0
    while filled < length:
        parts.append(arr)
        filled += arr.size
    cat = np.concatenate(parts)[:length].astype(np.float32)
    start = rng.randrange(0, min(arr.size, max(1, len(cat) - length + 1)))
    return np.roll(cat, start)[:length]


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, n).astype(np.float32)
    # Voss-McCartney-ish 7-pole approximation
    b = np.zeros(7, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        w = float(white[i])
        b[0] = 0.99886 * b[0] + w * 0.0555179
        b[1] = 0.99332 * b[1] + w * 0.0750759
        b[2] = 0.96900 * b[2] + w * 0.1538520
        b[3] = 0.86650 * b[3] + w * 0.3104856
        b[4] = 0.55000 * b[4] + w * 0.5329522
        b[5] = -0.7616 * b[5] - w * 0.0168980
        out[i] = (b.sum() + w * 0.5362) * 0.05
        b[6] = w * 0.115926
    return out


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9


def write_mp4(path: Path, audio: np.ndarray) -> None:
    """Mux mono float32 audio with a black 320x240 lavfi video track into mp4/AAC."""
    dur = len(audio) / SR
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=black:s=320x240:r=25",
        "-f", "f32le", "-ac", "1", "-ar", str(SR), "-i", "pipe:0",
        "-t", f"{dur:.3f}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", str(path),
    ]
    proc = subprocess.run(cmd, input=audio.astype(np.float32).tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed: {proc.stderr.decode('utf-8', 'ignore')[-400:]}")


def make_clip(idx: int, *, speech_paths: list[Path], music_paths: list[Path],
              out_dir: Path, rng: random.Random, np_rng: np.random.Generator,
              min_dur_s: float, max_dur_s: float, seg_min_s: float, seg_max_s: float,
              gap_min_s: float, gap_max_s: float, no_gap: bool,
              speech_cache: dict[Path, np.ndarray], music_cache: dict[Path, np.ndarray]):
    """Build one clip; return (name, audio, label_rows, segment_meta)."""
    target_dur = rng.uniform(min_dur_s, max_dur_s)
    chunks: list[np.ndarray] = []
    rows: list[tuple[float, float, str]] = []
    meta: list[dict] = []
    t = 0.0
    # Alternate through labels but randomize, ensuring all three appear when long enough.
    labels = ["speech", "music", "noise"]
    rng.shuffle(labels)
    k = 0
    no_gap_used = False
    while t < target_dur:
        lab = labels[k % len(labels)] if t < min_dur_s * 0.6 else rng.choice(labels)
        k += 1
        seg_s = rng.uniform(seg_min_s, seg_max_s)
        seg_s = min(seg_s, max(seg_min_s * 0.5, target_dur - t))
        length = int(round(seg_s * SR))
        if len(chunks) == 0:
            gap = 0.0
        else:
            # Force one speech -> music transition with no gap in designated clips.
            want_no_gap = no_gap and not no_gap_used and lab == "music" and rows[-1][2] == "speech"
            if want_no_gap:
                gap = 0.0
                no_gap_used = True
            else:
                gap = rng.uniform(gap_min_s, gap_max_s)
        if gap > 0:
            g = int(round(gap * SR))
            chunks.append(np.zeros(g, dtype=np.float32))
            rows.append((t, t + gap, "silence"))
            t += gap

        if lab == "speech":
            p = rng.choice(speech_paths)
            if p not in speech_cache:
                speech_cache[p] = load_audio(str(p))
            seg = take_audio(speech_cache[p], length, rng, loop=True)
            # Normalize speech to a consistent RMS (~-23 dBFS) for predictable mixing.
            seg = seg / rms(seg) * 10 ** (-23 / 20)
            with_music = rng.random() < 0.25
            if with_music:
                mp = rng.choice(music_paths)
                if mp not in music_cache:
                    music_cache[mp] = load_audio(str(mp))
                bed = take_audio(music_cache[mp], length, rng, loop=True)
                snr_db = rng.uniform(5.0, 15.0)
                bed = bed / rms(bed) * (rms(seg) * 10 ** (-snr_db / 20))
                seg = seg + bed
            meta.append({"start": t, "end": t + seg_s, "label": "speech",
                         "speech_with_music": with_music})
        elif lab == "music":
            p = rng.choice(music_paths)
            if p not in music_cache:
                music_cache[p] = load_audio(str(p))
            seg = take_audio(music_cache[p], length, rng, loop=True)
            # Keep music comfortably above the -35 dB silence threshold.
            seg = seg / rms(seg) * 10 ** (-21 / 20)
            meta.append({"start": t, "end": t + seg_s, "label": "music",
                         "speech_with_music": False})
        else:
            level_db = rng.uniform(-28.0, -16.0)
            if rng.random() < 0.5:
                seg = pink_noise(length, np_rng)
            else:
                seg = np_rng.normal(0.0, 1.0, length).astype(np.float32)
            seg = seg / rms(seg) * 10 ** (level_db / 20)
            meta.append({"start": t, "end": t + seg_s, "label": "noise",
                         "speech_with_music": False})
        chunks.append(seg.astype(np.float32))
        rows.append((t, t + seg_s, lab))
        t += seg_s

    audio = np.concatenate(chunks)
    peak = float(np.max(np.abs(audio))) + 1e-9
    if peak > 0.95:
        audio = audio * (0.95 / peak)
    name = f"clip_{idx:02d}.mp4"
    write_mp4(out_dir / name, audio)
    csv_rows = [(name, round(s, 3), round(e, 3), lab) for s, e, lab in rows]
    return name, audio, csv_rows, meta


def build_clips(*, speech_root: Path = DEFAULT_SPEECH, music_dir: Path = DEFAULT_MUSIC,
                out_dir: Path = DEFAULT_OUT, seed: int = 0, n: int = 8,
                min_dur_s: float = 45.0, max_dur_s: float = 60.0,
                seg_min_s: float = 5.0, seg_max_s: float = 15.0,
                gap_min_s: float = 0.3, gap_max_s: float = 0.8,
                no_gap_clip_indices: tuple[int, ...] = (0, 1)) -> dict:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    speech_paths = find_files(speech_root, (".flac", ".wav", ".mp3"))
    music_paths = find_files(music_dir, (".mp3", ".wav", ".flac"))
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[tuple[str, float, float, str]] = []
    all_meta: dict[str, list[dict]] = {}
    speech_cache: dict[Path, np.ndarray] = {}
    music_cache: dict[Path, np.ndarray] = {}
    for i in range(n):
        name, _, rows, meta = make_clip(
            i, speech_paths=speech_paths, music_paths=music_paths, out_dir=out_dir,
            rng=rng, np_rng=np_rng, min_dur_s=min_dur_s, max_dur_s=max_dur_s,
            seg_min_s=seg_min_s, seg_max_s=seg_max_s, gap_min_s=gap_min_s,
            gap_max_s=gap_max_s, no_gap=(i in no_gap_clip_indices),
            speech_cache=speech_cache, music_cache=music_cache,
        )
        all_rows.extend(rows)
        all_meta[name] = meta
    with (out_dir / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for row in all_rows:
            w.writerow(row)
    (out_dir / "meta.json").write_text(
        json.dumps({"seed": seed, "segments": all_meta}, indent=2), encoding="utf-8"
    )
    counts: dict[str, float] = {}
    for _, s, e, lab in all_rows:
        counts[lab] = counts.get(lab, 0.0) + (e - s)
    return {"clips": n, "rows": len(all_rows), "seconds_by_label": {k: round(v, 2) for k, v in counts.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speech-root", default=str(DEFAULT_SPEECH))
    ap.add_argument("--music-dir", default=str(DEFAULT_MUSIC))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--min-dur-s", type=float, default=45.0)
    ap.add_argument("--max-dur-s", type=float, default=60.0)
    args = ap.parse_args(argv)
    summary = build_clips(
        speech_root=Path(args.speech_root), music_dir=Path(args.music_dir),
        out_dir=Path(args.out_dir), seed=args.seed, n=args.n,
        min_dur_s=args.min_dur_s, max_dur_s=args.max_dur_s,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
