"""Build a media index from a video and print or save it as JSON.

    python -m editor.index talk.mp4 --source-id v1 -o v1.index.json
    python -m editor.index talk.mp4 --asr --model large-v3-turbo --vad

The JSON can be passed to POST /projects in its "indexes" list.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .asr import FasterWhisperTranscriber
from .asr_groq import GroqTranscriber
from .pipeline import build_index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m editor.index", description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--source-id", default="v1")
    parser.add_argument("--asr", action="store_true", help="transcribe with faster-whisper")
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--language", default=None)
    parser.add_argument("--engine", default="local", choices=["local", "groq"],
                        help="local = faster-whisper on this PC; groq = hosted Whisper (free tier)")
    parser.add_argument(
        "--chunk-s", type=float, default=25.0,
        help="groq engine: transcribe in pieces of about this many seconds, each detecting "
        "its own language (0 = one request)",
    )
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda (cpu if no NVIDIA GPU)")
    parser.add_argument("--vad", action="store_true", help="silences from speech detection")
    parser.add_argument(
        "--faces", action="store_true", help="find the speaker's face (for a face-aware crop)"
    )
    parser.add_argument("-o", "--out", default=None)
    args = parser.parse_args(argv)

    transcriber = None
    if args.asr and args.engine == "groq":
        from ..llm.dotenv import load_dotenv

        load_dotenv()
        transcriber = GroqTranscriber(language=args.language, chunk_s=args.chunk_s or None)
    elif args.asr:
        transcriber = FasterWhisperTranscriber(
            args.model, language=args.language, device=args.device
        )
    print("working... (transcription of long videos takes minutes on CPU)", file=sys.stderr)
    index = build_index(args.source_id, args.video, transcriber, use_vad=args.vad)
    from .pipeline import transcript_gap

    gap = transcript_gap(index)
    if gap:
        print(
            f"WARNING: the transcript stops at {gap[0]:.0f}s but there is about {gap[1]:.0f}s of "
            "sound after it. Captions will be missing there. Try --language hi or --language te, "
            "or a smaller --chunk-s.",
            file=sys.stderr,
        )
    if args.faces:
        from .faces import detect_faces

        print("looking for faces...", file=sys.stderr)
        index.faces = detect_faces(args.video)
        print(f"faces found in {len(index.faces)} sampled frames", file=sys.stderr)
    text = index.model_dump_json(indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    if args.out:
        print(f"saved {args.out}: {len(index.words)} words, {len(index.silences)} silences", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())