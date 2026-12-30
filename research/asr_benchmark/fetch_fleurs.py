## WHY: Get a reproducible multilingual ASR evaluation set
## WHAT: Save 16 kHz mono wav clips and reference transcripts from google/fleurs test splits
## RAISES: RuntimeError if no download strategy works
## CHANGE HERE: Configs, clip count, and fallback strategy
"""Fetch FLEURS test clips (te_in, hi_in, en_us) to data/.

    python research/asr_benchmark/fetch_fleurs.py --n 50

Tries the datasets streaming loader first; when the installed `datasets` version
cannot decode audio (e.g. missing torchcodec), falls back to the parquet branch
on the Hub using huggingface_hub + pyarrow (no torchcodec needed).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

CONFIGS = ("te_in", "hi_in", "en_us")
ROOT = Path(__file__).resolve().parent


def _to_16k_wav(raw_audio: bytes, out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src.wav"
        src.write_bytes(raw_audio)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src),
             "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out)],
            check=True,
        )


def _try_streaming(config: str, n: int) -> list[dict] | None:
    try:
        from datasets import load_dataset
    except ImportError:
        return None
    try:
        ds = load_dataset("google/fleurs", config, split="test", streaming=True)
        rows = []
        for row in ds:
            audio = row.get("audio") or {}
            data = audio.get("bytes")
            if data is None:
                return None
            rows.append({
                "id": str(row["id"]),
                "config": config,
                "lang": config.split("_")[0],
                "transcription": row.get("transcription", ""),
                "raw_transcription": row.get("raw_transcription", ""),
                "audio_bytes": data,
            })
            if len(rows) >= n:
                return rows
        return rows or None
    except Exception as exc:  # noqa: BLE001
        print(f"streaming failed for {config}: {type(exc).__name__}: {str(exc)[:160]}", file=sys.stderr)
        return None


def _parquet_rows(config: str, n: int) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(
        f for f in HfApi().list_repo_files("google/fleurs", repo_type="dataset")
        if f.startswith(f"parquet-data/{config}/test-") and f.endswith(".parquet")
    )
    if not files:
        raise RuntimeError(f"no parquet test files for {config}")
    rows: list[dict] = []
    for fname in files:
        local = hf_hub_download("google/fleurs", fname, repo_type="dataset")
        table = pq.read_table(local)
        for row in table.to_pylist():
            audio = row.get("audio") or {}
            data = audio.get("bytes")
            if not data:
                continue
            rows.append({
                "id": str(row["id"]),
                "config": config,
                "lang": config.split("_")[0],
                "transcription": row.get("transcription", ""),
                "raw_transcription": row.get("raw_transcription", ""),
                "audio_bytes": data,
            })
            if len(rows) >= n:
                return rows
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--strategy", choices=["auto", "streaming", "parquet"], default="auto")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    method = args.strategy
    refs: list[dict] = []

    for config in CONFIGS:
        rows = None
        if args.strategy in ("auto", "streaming"):
            rows = _try_streaming(config, args.n)
            if args.strategy == "auto" and rows is not None:
                method = "streaming"
        if rows is None:
            method = "parquet"
            rows = _parquet_rows(config, args.n)
        if len(rows) < args.n:
            print(f"warning: {config} yielded only {len(rows)}/{args.n} clips", file=sys.stderr)
        folder = out_dir / config
        folder.mkdir(parents=True, exist_ok=True)
        for row in rows:
            wav = folder / f"{row['id']}.wav"
            _to_16k_wav(row["audio_bytes"], wav)
            refs.append({
                "id": row["id"],
                "config": config,
                "lang": row["lang"],
                "wav": str(wav),
                "transcription": row["transcription"],
                "raw_transcription": row["raw_transcription"],
            })
        print(f"{config}: saved {len(rows)} clips to {folder}")

    with (out_dir / "references.jsonl").open("w", encoding="utf-8") as f:
        for r in refs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"strategy used: {method}; references: {out_dir / 'references.jsonl'} ({len(refs)} clips)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
