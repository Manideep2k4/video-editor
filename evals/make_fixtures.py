## WHY: Deterministic fixtures make quality checks reproducible without real media
## WHAT: Generates ffmpeg clips and reference/index JSON when missing
## RAISES: ffmpeg/stdout or file errors if a fixture cannot be created
## CHANGE HERE: Fixture definitions and generation logic
"""Generate deterministic ffmpeg fixtures and their hand-checked reference data.

    python -m evals.make_fixtures          # skip files that already exist
    python -m evals.make_fixtures --force  # regenerate everything

The .mp4 files are git-ignored. The small .index.json and .reference.json files
are committed so the harness is reproducible without network access.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"

GAP_WORDS = [
    "Today", "we", "test", "the", "edit", "pipeline",
    "Now", "we", "check", "the", "captions", "here",
    "Finally", "we", "verify", "the", "rendered", "result",
]
SPEECH_SPANS = [(0.0, 2.85), (5.15, 7.85), (9.15, 11.95)]
FACE_T = [0.5, 1.0, 2.0, 3.0, 3.5]


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _gap_words() -> list[dict]:
    words: list[dict] = []
    n = 0
    for s, e in SPEECH_SPANS:
        step = (e - s) / 6
        for i in range(6):
            start = s + i * step
            text = GAP_WORDS[n] if n < len(GAP_WORDS) else f"word{n}"
            if n == 3:
                text = "um"
            words.append(
                {
                    "w": text,
                    "s": round(start, 4),
                    "e": round(start + step * 0.9, 4),
                }
            )
            n += 1
    return words


def ensure_gaps(force: bool = False) -> dict[str, Path]:
    """12 s tone video with silence at 3-5 s and 8-9 s, plus a transcript."""
    video = FIXTURES / "gaps.mp4"
    index_path = FIXTURES / "gaps.index.json"
    reference_path = FIXTURES / "gaps.reference.json"
    if not force and all(p.exists() for p in (video, index_path, reference_path)):
        return {"video": video, "index": index_path, "reference": reference_path}

    FIXTURES.mkdir(parents=True, exist_ok=True)
    audio = (
        "sine=frequency=440:duration=12,"
        "volume=0:enable='between(t\\,3\\,5)+between(t\\,8\\,9)'"
    )
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=12",
            "-f", "lavfi", "-i", audio,
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video),
        ],
        check=True,
    )

    words = _gap_words()
    silences = [[3.0, 5.0], [8.0, 9.0]]
    fillers = [[1.55, 1.75]]
    captions = [
        [words[i]["s"], words[i + 5]["e"], " ".join(w["w"] for w in words[i : i + 6])]
        for i in (0, 6, 12)
    ]
    _write_json(
        index_path,
        {
            "source_id": "gaps",
            "duration_s": 12.0,
            "words": words,
            "silences": [{"s": s, "e": e} for s, e in silences],
            "fillers": [{"s": s, "e": e, "type": "um"} for s, e in fillers],
        },
    )
    _write_json(
        reference_path,
        {
            "duration_s": 12.0,
            "width": 640,
            "height": 360,
            "aspect": "9:16",
            "speech": [[words[i]["s"], words[i + 5]["e"]] for i in (0, 6, 12)],
            "silences": silences,
            "fillers": fillers,
            "captions": captions,
            "face_positions": [],
            "reference_transcript": " ".join(w["w"] for w in words),
        },
    )
    return {"video": video, "index": index_path, "reference": reference_path}


def ensure_moving(force: bool = False) -> dict[str, Path]:
    """10 s portrait clip with a bright box that steps left to right."""
    video = FIXTURES / "moving.mp4"
    index_path = FIXTURES / "moving.index.json"
    reference_path = FIXTURES / "moving.reference.json"
    if not force and all(p.exists() for p in (video, index_path, reference_path)):
        return {"video": video, "index": index_path, "reference": reference_path}

    FIXTURES.mkdir(parents=True, exist_ok=True)
    # Write raw frames so the box actually moves every frame. Static drawbox
    # steps would be detected as a freeze by the render-sanity check.
    width, height, fps, frames = 640, 360, 30, 300

    def left_edge(t: float) -> int:
        # Constant-speed triangle wave: no slow turn that freezedetect sees.
        phase = t % 4.0
        return 100 + round(280 * phase / 2.0) if phase < 2.0 else 380 - round(280 * (phase - 2.0) / 2.0)

    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
        "-pix_fmt", "yuv420p", str(video),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for n in range(frames):
            t = n / fps
            x0 = left_edge(t)
            frame = bytearray(b"\x28" * (width * height * 3))  # grey, not "black"
            white = b"\xff" * (60 * 3)
            for y in range(150, 210):
                start = y * width * 3 + x0 * 3
                frame[start : start + len(white)] = white
            # A small moving guide stays inside the crop, so a moment with the
            # face box outside it is neither black nor frozen.
            guide_x = 170 + (n % 180)
            guide = b"\x64" * (8 * 3)
            for y in range(20, 80):
                start = y * width * 3 + guide_x * 3
                frame[start : start + len(guide)] = guide
            proc.stdin.write(frame)
    finally:
        proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed while generating the moving fixture")

    positions = [
        {"t": t, "cx": round((left_edge(t) + 30) / width, 6),
         "cy": round(180 / height, 6), "size": round(60 / height, 6)}
        for t in FACE_T
    ]
    track_points = [
        {"t": p["t"], "cx": p["cx"], "cy": p["cy"], "size": p["size"]} for p in positions
    ]
    _write_json(
        index_path,
        {
            "source_id": "moving",
            "duration_s": 10.0,
            "faces": positions,
            "face_tracks": [
                {
                    "id": 1,
                    "s": 0.0,
                    "e": 10.0,
                    "cx": positions[2]["cx"],
                    "cy": positions[2]["cy"],
                    "size": positions[2]["size"],
                    "samples": len(positions),
                    "points": track_points,
                }
            ],
        },
    )
    _write_json(
        reference_path,
        {
            "duration_s": 10.0,
            "width": 640,
            "height": 360,
            "aspect": "9:16",
            "speech": [],
            "silences": [],
            "fillers": [],
            "captions": [],
            "face_positions": [[p["t"], p["cx"], p["cy"]] for p in positions],
        },
    )
    return {"video": video, "index": index_path, "reference": reference_path}


def ensure_all(force: bool = False) -> dict[str, dict[str, Path]]:
    return {"gaps": ensure_gaps(force), "moving": ensure_moving(force)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.make_fixtures", description=__doc__)
    parser.add_argument("--force", action="store_true", help="regenerate files even if they exist")
    args = parser.parse_args(argv)
    for name, files in ensure_all(args.force).items():
        print(f"{name}: {files['video'].name}, {files['index'].name}, {files['reference'].name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
