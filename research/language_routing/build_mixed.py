## WHY: Build mixed-language speech fixtures with known per-segment language labels
## WHAT: Concatenates FLEURS te/hi/en wavs with short pauses into mixed clips and a manifest
## RAISES: SystemExit(1) if references.jsonl or source wavs are missing
## CHANGE HERE: Language patterns, silence duration or sampling seed
"""Build mixed-language clips for evaluating `editor.index` router.

    python research/language_routing/build_mixed.py --n 6

Uses the local FLEURS wavs from research/asr_benchmark/data (run its fetch_fleurs.py
first). Output goes to research/language_routing/data (git-ignored). Never downloads.
"""

from __future__ import annotations

import argparse
import json
import random
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_FLEURS_DATA = ROOT.parent / "asr_benchmark" / "data"
PATTERNS = ("te_en", "hi_en", "te_hi_en")
SAMPLE_RATE = 16_000
PAUSE_S = 0.6


def _read_wav_mono_16k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        if wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1:
            raise ValueError(f"expected 16 kHz mono wav, got {path} ({wf.getframerate()} Hz, {wf.getnchannels()} ch)")
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit PCM wav, got {width * 8}-bit: {path}")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = np.clip(samples * 32768.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def build_clips(refs: list[dict], n_per_pattern: int, seed: int) -> list[dict]:
    by_lang: dict[str, list[dict]] = {lang: [] for lang in ("te", "hi", "en")}
    seen: set[tuple[str, str]] = set()
    for r in refs:
        lang = r.get("lang")
        key = (str(lang), str(r.get("wav")))
        if lang in by_lang and key not in seen and Path(str(r["wav"])).is_file():
            seen.add(key)
            by_lang[lang].append(r)
    for lang, pool in by_lang.items():
        if not pool:
            raise SystemExit(f"missing local FLEURS {lang} clips; run fetch_fleurs.py first")
    rng = random.Random(seed)
    pause = np.zeros(round(PAUSE_S * SAMPLE_RATE), dtype=np.float32)
    out: list[dict] = []
    for pattern in PATTERNS:
        pattern_langs = pattern.split("_")
        for idx in range(n_per_pattern):
            chosen = []
            for lang in pattern_langs:
                pool = by_lang[lang]
                chosen.append(pool[(idx + rng.randrange(len(pool))) % len(pool)])
            pieces: list[np.ndarray] = []
            segments: list[dict] = []
            cursor = 0.0
            for seg_i, (lang, ref) in enumerate(zip(pattern_langs, chosen)):
                audio = _read_wav_mono_16k(str(ref["wav"]))
                dur = len(audio) / float(SAMPLE_RATE)
                if seg_i > 0:
                    pieces.append(pause)
                    cursor += PAUSE_S
                segments.append({
                    "lang": lang,
                    "s": round(cursor, 4),
                    "e": round(cursor + dur, 4),
                    "text": ref.get("raw_transcription") or ref.get("transcription") or "",
                    "ref_id": str(ref.get("id")),
                })
                pieces.append(audio)
                cursor += dur
            out.append({
                "clip_id": f"{pattern}_{idx:03d}",
                "pattern": pattern,
                "duration_s": round(cursor, 4),
                "segments": segments,
                "_audio": np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32),
            })
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fleurs-data", default=str(DEFAULT_FLEURS_DATA))
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--n", type=int, default=2, help="clips per language pattern (3 patterns)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    refs_path = Path(args.fleurs_data) / "references.jsonl"
    if not refs_path.is_file():
        print(f"missing {refs_path}; run research/asr_benchmark/fetch_fleurs.py first")
        return 1
    refs = [json.loads(l) for l in refs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_dir = Path(args.out)
    wav_dir = out_dir / "mixed"
    wav_dir.mkdir(parents=True, exist_ok=True)
    clips = build_clips(refs, max(1, args.n), args.seed)
    manifest = []
    for c in clips:
        wav_path = wav_dir / f"{c['clip_id']}.wav"
        _write_wav(wav_path, c.pop("_audio"))
        c["wav"] = str(wav_path.resolve())
        manifest.append(c)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {len(manifest)} mixed clips and {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
