## WHY: Add IndicConformer ASR without mixing its GPU/torch stack into the main venv
## WHAT: VAD-slices 16 kHz mono audio and transcribes pieces in one .venv-indic worker call
## RAISES: ValueError for unbenchmarked language/decoder; AsrError (a RuntimeError) for venv/worker errors
## CHANGE HERE: Span merge/split rules, worker command contract and approximate word timing
"""IndicConformer transcriber running in a separate `.venv-indic` (stage A: one language per file).

Supported languages: `te` and `hi` (the languages benchmarked against Whisper on
FLEURS). Word timings are approximate: IndicConformer returns segment text without
timestamps, so each speech piece's words are spread across the piece in proportion
to normalised token length (minimum 0.02 s each when the piece allows it).
"""

from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Sequence
from pathlib import Path

from ..errors import AsrError
from . import vad
from .align_text import normalise_token
from .schema import Word

SUPPORTED_LANGUAGES = ("te", "hi")
DECODERS = ("ctc", "rnnt")
MERGE_GAP_S = 0.3
MAX_SPAN_S = 20.0
MIN_WORD_S = 0.02
WORKER_PATH = Path(__file__).resolve().with_name("indic_worker.py")

VENV_SETUP_HINT = (
    "Run python -m venv .venv-indic (Python 3.10) in the repo root "
    "(or set --indic-python / EDITOR_INDIC_PYTHON); see README ASR engines"
)


def _one_line(text: object, limit: int = 400) -> str:
    return " ".join(str(text).split())[:limit]


def _python_exists(candidate: str) -> bool:
    return Path(candidate).is_file() or shutil.which(candidate) is not None


def _resolve_python(python: str | None, worker_cmd: Sequence[str] | None) -> str | None:
    """Resolve the .venv-indic interpreter per spec; AsrError if missing/invalid."""
    if worker_cmd is not None:
        # Test hook replaces the whole subprocess command: only validate an explicit
        # python argument; ambient EDITOR_INDIC_PYTHON is irrelevant in that case.
        if python is not None and not _python_exists(python):
            raise AsrError(f"Indic ASR python not found: {python}. {VENV_SETUP_HINT}")
        return None
    explicit = python or os.environ.get("EDITOR_INDIC_PYTHON") or None
    if explicit is not None:
        if not _python_exists(explicit):
            raise AsrError(f"Indic ASR python not found: {explicit}. {VENV_SETUP_HINT}")
        return explicit
    for rel in (Path(".venv-indic/Scripts/python.exe"), Path(".venv-indic/bin/python")):
        if rel.is_file():
            return str(rel.resolve())
    raise AsrError("Indic ASR .venv-indic python not found. " + VENV_SETUP_HINT)


def _merge_spans(
    spans: list[tuple[float, float]], gap_s: float = MERGE_GAP_S, max_s: float = MAX_SPAN_S
) -> list[tuple[float, float]]:
    """Merge sorted speech spans separated by less than gap_s, up to max_s long."""
    merged: list[tuple[float, float]] = []
    for s, e in sorted((float(s), float(e)) for s, e in spans if e > s):
        if merged:
            cs, ce = merged[-1]
            if s - ce < gap_s and max(ce, e) - cs <= max_s + 1e-9:
                merged[-1] = (cs, max(ce, e))
                continue
        merged.append((s, e))
    return merged


def _split_span(s: float, e: float, max_s: float = MAX_SPAN_S) -> list[tuple[float, float]]:
    """Split a span longer than max_s into equal contiguous pieces <= max_s."""
    dur = e - s
    if dur <= max_s + 1e-9:
        return [(s, e)]
    n = math.ceil(dur / max_s)
    step = dur / n
    return [(s + i * step, e if i == n - 1 else s + (i + 1) * step) for i in range(n)]


def _plan_pieces(spans: list, duration_s: float | None = None) -> list[tuple[float, float]]:
    intervals = []
    for sp in spans:
        s = max(0.0, float(sp.s))
        e = float(sp.e) if duration_s is None else min(duration_s, float(sp.e))
        if e > s:
            intervals.append((s, e))
    pieces: list[tuple[float, float]] = []
    for s, e in _merge_spans(intervals):
        pieces.extend(_split_span(s, e))
    return pieces


def _write_piece_wav(path: Path, samples, sample_rate: int) -> None:
    import numpy as np

    pcm = np.clip(np.asarray(samples, dtype=np.float32) * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _words_for_text(text: str, piece_s: float, piece_e: float, lang: str) -> list[Word]:
    tokens = [t for t in str(text or "").split() if t.strip()]
    if not tokens or piece_e <= piece_s:
        return []
    weights = [max(1, len(normalise_token(t))) for t in tokens]
    total_w = sum(weights)
    dur = piece_e - piece_s
    n = len(tokens)
    floor = min(MIN_WORD_S, dur / n)
    extra = max(0.0, dur - floor * n)

    words: list[Word] = []
    cursor = piece_s
    for i, tok in enumerate(tokens):
        start = cursor
        end = piece_e if i == n - 1 else min(piece_e, start + floor + extra * weights[i] / total_w)
        end = max(start, end)
        words.append(Word(w=tok, s=start, e=end, lang=lang))
        cursor = end
    return words


def _parse_worker_json(stdout: str) -> dict:
    raw = stdout.strip()
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    # Tolerate stray library log lines before the JSON object on stdout.
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
    raise AsrError("Indic ASR worker did not print a JSON object on stdout; see README ASR engines")


class IndicTranscriber:
    """Implements the Transcriber protocol via IndicConformer in .venv-indic.

    `worker_cmd` is a test hook replacing the subprocess command (e.g.
    `[sys.executable, "fake_worker.py"]`); the worker arguments `--lang`,
    `--decoder` and `--manifest` (path to a JSON file of wav paths) are appended to it.
    """

    def __init__(self, language, decoder="ctc", python=None, worker_cmd=None):
        lang = str(language).strip().lower() if language is not None else ""
        if lang not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"IndicConformer language {language!r} is not benchmarked; "
                "supported languages are te, hi (one language per file)"
            )
        if decoder not in DECODERS:
            raise ValueError(f"decoder must be 'ctc' or 'rnnt', got {decoder!r}")
        if worker_cmd is not None and isinstance(worker_cmd, str):
            worker_cmd = shlex.split(worker_cmd)
        self.language = lang
        self.decoder = str(decoder)
        self.worker_cmd = [str(c) for c in worker_cmd] if worker_cmd is not None else None
        if self.worker_cmd is None and not WORKER_PATH.is_file():
            raise AsrError(f"Indic ASR worker script missing at {WORKER_PATH}. {VENV_SETUP_HINT}")
        self.python = _resolve_python(python, self.worker_cmd)
        self.timeout = 3600.0

    def transcribe_pieces(
        self, wav_paths: list[str], windows: list[tuple[float, float]]
    ) -> list[Word]:
        """Transcribe pre-cut wav pieces and map words back to their source windows.

        `wav_paths` and `windows` must be the same length. Temp manifest files are
        written next to the pieces and cleaned up; the piece wavs themselves are
        left to the caller (who owns their temp directory).
        """
        if len(wav_paths) != len(windows):
            raise ValueError("wav_paths and windows must have the same length")
        if not wav_paths:
            return []

        tmp_dir = Path(tempfile.mkdtemp(prefix="editor_indic_manifest_"))
        try:
            cmd = (
                list(self.worker_cmd)
                if self.worker_cmd is not None
                else [str(self.python), str(WORKER_PATH)]
            )
            # Pass a manifest file path, not inline JSON: thousands of piece paths
            # would exceed OS argv length limits.
            manifest_path = tmp_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps(wav_paths, ensure_ascii=False), encoding="utf-8"
            )
            cmd += [
                "--lang", self.language,
                "--decoder", self.decoder,
                "--manifest", str(manifest_path),
            ]
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    timeout=self.timeout,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                raise AsrError(
                    f"Indic ASR worker timed out after {self.timeout:.0f}s; see README ASR engines"
                ) from exc
            except OSError as exc:
                raise AsrError(
                    f"Indic ASR worker could not be started ({_one_line(exc, 200)}); "
                    "see README ASR engines"
                ) from exc

            if proc.returncode != 0:
                lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
                detail = lines[-1] if lines else f"no stderr (exit {proc.returncode})"
                raise AsrError(
                    f"Indic ASR worker failed: {_one_line(detail, 200)}; see README ASR engines"
                )

            payload = _parse_worker_json(proc.stdout or "")
            results = payload.get("results")
            if not isinstance(results, list):
                raise AsrError("Indic ASR worker JSON is missing a 'results' list; see README ASR engines")

            by_wav: dict[str, str] = {}
            for item in results:
                if isinstance(item, dict) and "wav" in item:
                    key = os.path.normcase(os.path.abspath(str(item["wav"])))
                    by_wav[key] = str(item.get("text") or "")

            words: list[Word] = []
            for i, (wpath, (s, e)) in enumerate(zip(wav_paths, windows)):
                key = os.path.normcase(os.path.abspath(wpath))
                if key in by_wav:
                    text = by_wav[key]
                elif i < len(results) and isinstance(results[i], dict):
                    text = str(results[i].get("text") or "")
                else:
                    text = ""
                words.extend(_words_for_text(text, s, e, self.language))
            words.sort(key=lambda w: (w.s, w.e))
            return words
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def transcribe(self, path: str) -> list[Word]:
        audio = vad._decode_audio(str(path))  # 16 kHz mono float32 (same helper VAD uses)
        sr = vad.SAMPLE_RATE
        audio_s = len(audio) / float(sr) if len(audio) else None
        spans = vad.detect_speech_spans(str(path))
        pieces = _plan_pieces(spans, audio_s)
        if not pieces:
            return []

        tmp_dir = Path(tempfile.mkdtemp(prefix="editor_indic_"))
        try:
            wav_paths: list[str] = []
            windows: list[tuple[float, float]] = []
            for i, (s, e) in enumerate(pieces):
                start_idx = max(0, round(s * sr))
                end_idx = min(len(audio), round(e * sr))
                if end_idx <= start_idx:
                    continue
                wav_path = tmp_dir / f"piece_{i:04d}.wav"
                _write_piece_wav(wav_path, audio[start_idx:end_idx], sr)
                wav_paths.append(str(wav_path))
                windows.append((s, e))
            if not wav_paths:
                return []
            return self.transcribe_pieces(wav_paths, windows)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
