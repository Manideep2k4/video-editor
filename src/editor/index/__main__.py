"""Build a media index from a video and print or save it as JSON.

    python -m editor.index talk.mp4 --source-id v1 -o v1.index.json
    python -m editor.index talk.mp4 --asr --model large-v3-turbo --vad

The JSON can be passed to POST /projects in its "indexes" list.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .asr import FasterWhisperTranscriber
from .pipeline import build_index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m editor.index", description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--source-id", default="v1")
    parser.add_argument("--asr", action="store_true", help="transcribe with faster-whisper")
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--language", default=None)
    parser.add_argument("--vad", action="store_true", help="silences from speech detection")
    parser.add_argument("-o", "--out", default=None)
    args = parser.parse_args(argv)

    transcriber = (
        FasterWhisperTranscriber(args.model, language=args.language) if args.asr else None
    )
    index = build_index(args.source_id, args.video, transcriber, use_vad=args.vad)
    text = index.model_dump_json(indent=2)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
