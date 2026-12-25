## WHY: Controlled quiet-music test for the cut_silence audio guard
## WHAT: 3 x 30 s song clips with 10-20 s attenuated to -40 dB
## RAISES: FileNotFoundError when songs are missing
## CHANGE HERE: Number of clips, source offset, quiet window, attenuation
"""Build 30 s clips from real songs, with 10-20 s at -40 dB (0.01x)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from extract_embeddings import SR, load_audio
from make_test_clips import find_files, write_mp4

MUSIC_DIR = Path(__file__).resolve().parent / "music"
OUT_DIR = Path(__file__).resolve().parent / "my_clips"
DUR_S = 30.0
SOURCE_OFFSET_S = 30.0
QUIET_START_S, QUIET_END_S = 10.0, 20.0
GAIN_DB = -40.0


def main() -> int:
    songs = find_files(MUSIC_DIR, (".mp3", ".wav", ".flac", ".mp4"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gain = 10.0 ** (GAIN_DB / 20.0)
    for i, song in enumerate(songs[:3]):
        arr = load_audio(str(song))
        start = int(SOURCE_OFFSET_S * SR)
        need = int(DUR_S * SR)
        if len(arr) < start + need:
            start = 0
        clip = arr[start:start + need].astype(np.float32).copy()
        clip[int(QUIET_START_S * SR):int(QUIET_END_S * SR)] *= gain
        write_mp4(OUT_DIR / f"quiet_{i:02d}.mp4", clip)
        print(f"quiet_{i:02d}.mp4 <- {song.name} (10-20 s at {GAIN_DB:.0f} dB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
