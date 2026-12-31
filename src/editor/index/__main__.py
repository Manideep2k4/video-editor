## WHY: Build a MediaIndex once per source
## WHAT: Probes video, runs optional ASR/VAD/faces/highlights and writes JSON
## RAISES: CLI returns 2 with a one-line error for missing/unreadable input or missing ffmpeg/ffprobe
## CHANGE HERE: CLI flags and which analysis steps run
"""Build a media index from a video and print or save it as JSON.

    python -m editor.index talk.mp4 --source-id v1 -o v1.index.json
    python -m editor.index talk.mp4 --asr --model large-v3-turbo --vad

The JSON can be passed to POST /projects in its "indexes" list.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..cli_errors import friendly_error_message
from ..errors import AsrError
from .asr import FasterWhisperTranscriber
from .asr_groq import GroqTranscriber
from .asr_indic import IndicTranscriber
from .asr_router import RouterTranscriber, _validate_languages
from .pipeline import build_index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m editor.index", description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--source-id", default="v1")
    parser.add_argument("--asr", action="store_true", help="transcribe with faster-whisper")
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--language", default=None)
    parser.add_argument(
        "--transcript", default=None, metavar="FILE",
        help="UTF-8 .txt or .srt with the correct words; ASR supplies only the timings",
    )
    parser.add_argument(
        "--languages", default=None,
        help="groq/router engine: comma-separated ISO codes, e.g. te,hi,en (router needs >=2: te,hi,en)",
    )
    parser.add_argument("--engine", default="local", choices=["local", "groq", "indic", "router"],
                        help="local = faster-whisper on this PC; groq = hosted Whisper (free tier); "
                             "indic = IndicConformer in .venv-indic (te/hi only, one language per file); "
                             "router = per-segment LID + IndicConformer(te/hi) + faster-whisper(en)")
    parser.add_argument("--indic-python", default=None, metavar="PATH",
                        help="indic/router engine: path to .venv-indic python (default: EDITOR_INDIC_PYTHON "
                             "or ./.venv-indic/Scripts/python.exe)")
    parser.add_argument("--decoder", choices=["ctc", "rnnt"], default="ctc",
                        help="indic/router engine: IndicConformer decoding head (default: ctc)")
    parser.add_argument("--lid-model", default="small", metavar="MODEL",
                        help="router engine: faster-whisper model name for language ID (default: small)")
    parser.add_argument("--lid-min-conf", type=float, default=0.6, metavar="CONF",
                        help="router engine: min LID confidence before smoothing fallback (default: 0.6)")
    parser.add_argument(
        "--verify-model", default=None, metavar="MODEL",
        help="groq engine: second free model for word agreement, e.g. whisper-large-v3-turbo",
    )
    parser.add_argument(
        "--chunk-s", type=float, default=None,
        help="groq engine: transcribe in pieces of about this many seconds, each detecting "
        "its own language (0 = one request; default 10 s with multiple --languages, else 25 s)",
    )
    parser.add_argument(
        "--compare-indic", dest="compare_indic", action="store_true", default=None,
        help="groq engine: compare allowed Indic languages by mean avg_logprob "
        "(default on when 2 or more Indic languages are allowed)",
    )
    parser.add_argument(
        "--no-compare-indic", dest="compare_indic", action="store_false",
        help="groq engine: skip the extra Indic language comparison requests",
    )
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda (cpu if no NVIDIA GPU)")
    parser.add_argument("--jobs", type=int, default=2, help="max parallel index stages (default: 2; 1 = sequential)")
    parser.add_argument("--no-cache", action="store_true", help="ignore and do not write the on-disk stage cache")
    parser.add_argument("--vad", action="store_true", help="silences from speech detection")
    parser.add_argument(
        "--audio-classes", nargs="?", const="", default=None, metavar="HEAD_PATH",
        help="opt-in: label speech/music/noise with the trained head (default path, or HEAD_PATH); "
        "silence ranges overlapping music are never cut",
    )
    parser.add_argument(
        "--visual-importance", action="store_true",
        help="opt-in: embed one mid-clip frame per 2 s with CLIP ViT-B/32 into <video>.clip.npz "
        "for query-conditioned reel ranking (no embeddings in the JSON)",
    )
    parser.add_argument(
        "--faces", action="store_true", help="find the speaker's face (for a face-aware crop)"
    )
    parser.add_argument(
        "--face-detector", choices=["haar", "mediapipe"], default="haar",
        help="face detector: bundled Haar (default) or optional MediaPipe",
    )
    parser.add_argument(
        "--face-model", default=None, metavar="PATH",
        help="local blaze_face_short_range.tflite for --face-detector mediapipe (no downloads)",
    )
    parser.add_argument(
        "--face-confidence", type=float, default=0.5,
        help="minimum MediaPipe detection confidence (default: 0.5)",
    )
    parser.add_argument(
        "--face-fps", type=float, default=2.0, help="faces sampled per second (default: 2)",
    )
    parser.add_argument(
        "--face-gap-s", type=float, default=1.25,
        help="join face samples into a track across gaps up to this many seconds",
    )
    parser.add_argument(
        "--highlights", action="store_true",
        help="score the transcript for the best reel moments and main points (needs --asr and an LLM key)",
    )
    parser.add_argument("-o", "--out", default=None)
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    try:
        return _run(args)
    except Exception as exc:
        msg = friendly_error_message(exc, input_path=args.video)
        if msg is None:
            raise
        print(f"error: {msg}", file=sys.stderr)
        return 2


class _CliExit(Exception):
    """Internal early exit carrying a CLI return code; caught only inside `_run`."""

    def __init__(self, code: int) -> None:
        super().__init__(str(code))
        self.code = code


def _parse_transcript_arg(args: argparse.Namespace) -> list[str] | None:
    if not args.transcript:
        return None
    from .align_text import parse_transcript

    path = Path(args.transcript)
    try:
        return parse_transcript(
            path.read_text(encoding="utf-8"), is_srt=path.suffix.lower() == ".srt"
        )
    except ValueError as exc:
        print(f"transcript error: {exc}", file=sys.stderr)
        raise _CliExit(1) from None


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _build_indic_transcriber(args: argparse.Namespace):
    if args.language not in ("te", "hi"):
        print(
            f"--engine indic requires --language te or --language hi "
            f"(one language per file; got {args.language!r})",
            file=sys.stderr,
        )
        raise _CliExit(2)
    if not args.asr:
        return None
    try:
        return IndicTranscriber(
            language=args.language,
            decoder=args.decoder,
            python=args.indic_python,
        )
    except ValueError as exc:
        print(f"indic ASR error: {exc}", file=sys.stderr)
        raise _CliExit(2) from None


def _parse_router_languages(raw: str | None) -> list[str]:
    return [code.strip().lower() for code in (raw or "").split(",") if code.strip()]


def _build_router_transcriber(args: argparse.Namespace):
    try:
        languages = _parse_router_languages(args.languages)
        _validate_languages(tuple(languages))
        if not args.asr:
            return None
        return RouterTranscriber(
            languages=languages,
            decoder=args.decoder,
            python=args.indic_python,
            lid_model=args.lid_model,
            min_conf=args.lid_min_conf,
            english_model=args.model,
        )
    except (ValueError, AsrError) as exc:
        print(f"router ASR error: {exc}", file=sys.stderr)
        raise _CliExit(2) from None


def _groq_chunk_s(chunk_s_arg: float | None, languages: list[str] | None) -> float | None:
    if chunk_s_arg == 0:
        return None  # explicitly one request
    if chunk_s_arg is not None:
        return chunk_s_arg
    return 10.0 if languages and len(languages) >= 2 else 25.0


def _build_groq_transcriber(args: argparse.Namespace):
    from ..llm.dotenv import load_dotenv

    load_dotenv()
    if args.verify_model and args.verify_model == args.model:
        print("--verify-model must differ from --model; ignoring", file=sys.stderr)
        args.verify_model = None
    languages = (
        [code.strip().lower() for code in args.languages.split(",") if code.strip()]
        if args.languages else None
    )
    chunk_s = _groq_chunk_s(args.chunk_s, languages)
    transcriber = GroqTranscriber(
        language=args.language,
        allowed_languages=languages if not args.language else None,
        verify_model=args.verify_model,
        chunk_s=chunk_s,
        max_attempts=4,
        compare_indic=args.compare_indic,
    )
    groq_cache = {
        "engine": "groq",
        "model": "whisper-large-v3",
        "verify_model": args.verify_model,
        "chunk_s": chunk_s,
        "languages": languages,
        "language": args.language,
        "compare_indic": args.compare_indic,
    }
    return transcriber, groq_cache


def _build_transcriber(args: argparse.Namespace):
    """Return (transcriber or None, groq cache extras or None)."""
    if args.engine == "indic":
        return _build_indic_transcriber(args), None
    if args.engine == "router":
        return _build_router_transcriber(args), None
    if args.asr and args.engine == "groq":
        return _build_groq_transcriber(args)
    if args.asr:
        if args.verify_model:
            print("--verify-model only applies to --engine groq; ignoring", file=sys.stderr)
        return (
            FasterWhisperTranscriber(args.model, language=args.language, device=args.device),
            None,
        )
    return None, None


def _build_classifier(args: argparse.Namespace):
    if args.audio_classes is None:
        return None
    from .audio_classes import classify_audio, default_head_path

    device = _resolve_device(args.device)
    head_path = args.audio_classes or str(default_head_path())
    print(f"labelling audio content with {head_path} ({device})...", file=sys.stderr)

    def _classify(p):
        return classify_audio(p, head_path=head_path, device=device)

    _classify.head_path = head_path
    return _classify


def _make_visual_job(args: argparse.Namespace, cache_mod):
    if not args.visual_importance:
        return None
    from .visual_importance import embed_video_to_sidecar

    device = _resolve_device(args.device)
    print(f"embedding visual clips with CLIP ({device})...", file=sys.stderr)

    def _job(media_hash: str | None = None):
        return embed_video_to_sidecar(
            args.video, device=device, cache=cache_mod, cache_params={"v": 1},
            media_hash=media_hash,
        )

    return _job


def _build_cache_params(
    args: argparse.Namespace, transcriber, classifier, groq_extra: dict | None
) -> dict:
    asr_params: dict = {"enabled": bool(transcriber)}
    if transcriber is not None:
        if groq_extra is not None:
            asr_params.update(groq_extra)
        elif args.asr and args.engine == "indic":
            asr_params.update({
                "engine": "indic", "decoder": args.decoder, "language": args.language,
                "model": "indic-conformer-600m-multilingual",
            })
        elif args.asr and args.engine == "router":
            asr_params.update({
                "engine": "router",
                "languages": sorted(_parse_router_languages(args.languages)),
                "decoder": args.decoder,
                "lid_model": args.lid_model,
                "lid_min_conf": args.lid_min_conf,
                "model": "indic-conformer-600m-multilingual",
                "english_model": args.model,
            })
        else:
            asr_params.update({
                "engine": "local", "model": args.model, "language": args.language,
                "device": args.device, "lib": "faster-whisper",
            })
    from .audio_head import default_head_path

    head_str = "" if classifier is None else str(
        getattr(classifier, "head_path", "") or args.audio_classes or default_head_path()
    )
    audio_params = {
        "enabled": bool(classifier), "head_path": head_str,
        "device": args.device, "encoder": "MIT/ast-finetuned-audioset-10-10-0.4593",
    }
    return {"asr": asr_params, "audio_classes": audio_params}


def _run_build_index(
    args: argparse.Namespace, transcriber, classifier, cache_mod, cache_params: dict, visual_job
):
    # run visual sidecar in parallel with the main index stages when jobs>1;
    # when visual_job also needs the video hash, compute it once on this thread
    # up front so worker threads never hash concurrently. Otherwise build_index
    # hashes once on its own calling thread before its worker pool starts.
    from concurrent.futures import ThreadPoolExecutor

    video_hash = (
        cache_mod.file_sha256(args.video)
        if visual_job is not None and cache_mod is not None and Path(args.video).is_file()
        else None
    )
    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        vis_f = (
            ex.submit(visual_job, video_hash)
            if visual_job and int(args.jobs) > 1 else None
        )
        index = build_index(
            args.source_id, args.video, transcriber, use_vad=args.vad,
            audio_classifier=classifier, cache=cache_mod, cache_params=cache_params,
            jobs=args.jobs, media_hash=video_hash,
        )
        if visual_job and vis_f is None:
            visual_job(video_hash)
        elif vis_f is not None:
            vis_f.result()
    return index


def _apply_supplied_transcript(index, supplied: list[str] | None) -> None:
    if supplied is None:
        return
    from .align_text import align_transcript

    index.words, matched = align_transcript(index.words, supplied)
    from .pipeline import detect_fillers

    index.fillers = detect_fillers(index.words)
    pct = 100.0 * matched / len(supplied)
    print(
        f"transcript: {matched}/{len(supplied)} words matched ASR ({pct:.0f}%)",
        file=sys.stderr,
    )
    if pct < 40.0:
        print(
            "WARNING: transcript may not match the audio; check the file and --language",
            file=sys.stderr,
        )


def _warn_transcript_gap(index) -> None:
    from .pipeline import transcript_gap

    gap = transcript_gap(index)
    if gap:
        print(
            f"WARNING: the transcript stops at {gap[0]:.0f}s but there is about {gap[1]:.0f}s of "
            "sound after it. Captions will be missing there. Try --language hi or --language te, "
            "or a smaller --chunk-s.",
            file=sys.stderr,
        )


def _add_faces(args: argparse.Namespace, index, cache_mod) -> None:
    if not args.faces:
        return
    from .faces import analyze_faces

    print(f"looking for faces with {args.face_detector}...", file=sys.stderr)
    face_params = {
        "v": 1, "detector": args.face_detector, "model_path": args.face_model,
        "min_confidence": args.face_confidence, "fps": args.face_fps,
        "max_gap_s": args.face_gap_s,
    }
    analysis = None
    if cache_mod is not None:
        h = cache_mod.file_sha256(args.video)
        fk = cache_mod.make_key(media_hash=h, stage="faces", params=face_params)
        cached = cache_mod.get(cache_mod.cache_root(), fk)
        if cached is not None:
            from .faces import FaceAnalysis

            analysis = FaceAnalysis(**cached)
    if analysis is None:
        analysis = analyze_faces(
            args.video,
            detector=args.face_detector,
            model_path=args.face_model,
            min_confidence=args.face_confidence,
            fps=args.face_fps,
            max_gap_s=args.face_gap_s,
        )
        if cache_mod is not None:
            h = cache_mod.file_sha256(args.video)
            fk = cache_mod.make_key(media_hash=h, stage="faces", params=face_params)
            cache_mod.put(cache_mod.cache_root(), fk, analysis.model_dump())
    index.faces = analysis.faces
    index.face_tracks = analysis.face_tracks
    print(
        f"faces found in {len(index.faces)} of {analysis.sampled_frames} sampled frames, "
        f"{len(index.face_tracks)} tracks",
        file=sys.stderr,
    )


def _add_highlights(args: argparse.Namespace, index):
    if not args.highlights:
        return index
    from ..llm import ConfigError, client_from_env
    from ..llm.dotenv import load_dotenv
    from .highlights import build_highlights, report

    if not index.words:
        print("--highlights needs a transcript: add --asr", file=sys.stderr)
        return index
    load_dotenv()
    try:
        client = client_from_env()
    except ConfigError as exc:
        print(f"no LLM configured ({exc}); highlights will use speech density", file=sys.stderr)
        client = None
    print("scoring highlights...", file=sys.stderr)
    index, by_llm, total = build_highlights(index, client)
    print(report(index, by_llm, total), file=sys.stderr)
    return index


def _write_output(args: argparse.Namespace, index) -> None:
    text = index.model_dump_json(indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    fillers = getattr(index, "fillers", None) or []
    hes = sum(1 for f in fillers if (f.kind or "hesitation") == "hesitation")
    mark = sum(1 for f in fillers if f.kind == "marker")
    prefix = f"saved {args.out}: " if args.out else ""
    print(
        f"{prefix}{len(index.words)} words, {len(index.silences)} silences, "
        f"{len(getattr(index, 'audio_classes', []))} audio classes, "
        f"fillers: {hes} hesitations, {mark} markers",
        file=sys.stderr,
    )


def _run(args: argparse.Namespace) -> int:
    try:
        supplied = _parse_transcript_arg(args)
        transcriber, groq_extra = _build_transcriber(args)
    except _CliExit as exit_err:
        return exit_err.code
    classifier = _build_classifier(args)
    cache_mod = None
    if not args.no_cache:
        from . import cache as cache_mod
    visual_job = _make_visual_job(args, cache_mod)
    cache_params = _build_cache_params(args, transcriber, classifier, groq_extra)
    index = _run_build_index(
        args, transcriber, classifier, cache_mod, cache_params, visual_job
    )
    if transcriber is not None and hasattr(transcriber, "last_lang_segments"):
        index.lang_segments = list(transcriber.last_lang_segments or [])
    _apply_supplied_transcript(index, supplied)
    _warn_transcript_gap(index)
    _add_faces(args, index, cache_mod)
    index = _add_highlights(args, index)
    _write_output(args, index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
