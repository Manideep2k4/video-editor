## WHY: Mixed Telugu/Hindi/English audio needs the right ASR engine per segment
## WHAT: VAD-slice router that language-IDs each piece, routes te/hi to IndicConformer and en to faster-whisper
## RAISES: AsrError for bad config, missing Indic venv, or LID failures
## CHANGE HERE: Supported languages, piece split sizes, engine mapping, confidence defaults
"""Per-segment language router (stage B).

Pieces come from VAD speech spans split to short windows so language can change
between pieces. Each piece gets a language label from a local LID model
restricted to the requested allowlist; te/hi go to IndicConformer in .venv-indic,
en goes to local faster-whisper. Words are merged in source-time order and carry
`Word.lang`.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..errors import AsrError
from . import vad
from .asr import FasterWhisperTranscriber
from .asr_indic import (
    IndicTranscriber,
    _merge_spans,
    _resolve_python,
    _split_span,
    _write_piece_wav,
)
from .lang_id import LangId, WhisperLangId, smooth_labels
from .schema import LangSpan, Word

ROUTER_LANGUAGES = ("te", "hi", "en")
ROUTER_MAX_PIECE_S = 8.0
ROUTER_SPLIT_GAP_S = 0.15


def _one_line(text: object, limit: int = 400) -> str:
    return " ".join(str(text).split())[:limit]


def _validate_languages(languages: tuple[str, ...]) -> tuple[str, ...]:
    if len(languages) < 2:
        raise AsrError(
            "router: --languages must list at least 2 codes (supported: te,hi,en; "
            "other languages are not benchmarked)"
        )
    seen: set[str] = set()
    out: list[str] = []
    for raw in languages:
        code = str(raw).strip().lower()
        if code not in ROUTER_LANGUAGES:
            raise AsrError(
                f"router: language {raw!r} is not supported (supported: te,hi,en; "
                "other languages are not benchmarked)"
            )
        if code in seen:
            raise AsrError(f"router: duplicate language {code!r} in --languages")
        seen.add(code)
        out.append(code)
    return tuple(out)


def _route_engine(lang: str, decoder: str) -> str:
    if lang == "en":
        return "whisper"
    return f"indic-{decoder}"


def _merge_lang_segments(spans: list[LangSpan]) -> list[LangSpan]:
    if not spans:
        return []
    merged: list[LangSpan] = [spans[0].model_copy()]
    for sp in spans[1:]:
        last = merged[-1]
        if sp.lang == last.lang and sp.engine == last.engine and abs(sp.s - last.e) < 1e-6:
            last.e = max(last.e, sp.e)
            # keep confidence of the longer/first segment; they are the same route
            last.conf = min(last.conf, sp.conf)
        else:
            merged.append(sp.model_copy())
    return merged


class RouterTranscriber:
    """Route VAD pieces to IndicConformer (te/hi) or faster-whisper (en)."""

    def __init__(
        self,
        languages: Sequence[str],
        lid: LangId | None = None,
        *,
        decoder: str = "ctc",
        python: str | None = None,
        worker_cmd: list[str] | None = None,
        min_conf: float = 0.6,
        english: Any = None,
        english_model: str = "large-v3-turbo",
        lid_model: str = "small",
    ) -> None:
        self.languages = _validate_languages(tuple(languages))
        self.decoder = str(decoder)
        if self.decoder not in ("ctc", "rnnt"):
            raise ValueError(f"decoder must be 'ctc' or 'rnnt', got {decoder!r}")
        self.python = python
        self.worker_cmd = worker_cmd
        self.min_conf = float(min_conf)
        self.last_lang_segments: list[LangSpan] = []
        self.lid_model = lid_model
        self.lid = lid or WhisperLangId(model=lid_model)

        indic_langs = [lang for lang in self.languages if lang in ("te", "hi")]
        self._indic_python: str | None = None
        if indic_langs:
            # Validate/resolves the Indic venv once at construction (clear error).
            self._indic_python = _resolve_python(python, worker_cmd)

        if english is not None:
            self.english = english
        elif "en" in self.languages:
            self.english = FasterWhisperTranscriber(english_model, language="en")
        else:
            self.english = None

    def _group_runs(self, pieces: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Group consecutive pieces by resolved language (for segment boundaries)."""
        runs: list[list[dict[str, Any]]] = []
        for piece in pieces:
            if runs and runs[-1][0]["lang"] == piece["lang"]:
                runs[-1].append(piece)
            else:
                runs.append([piece])
        return runs

    def _transcribe_english_piece(self, wav_path: str, piece_s: float) -> list[Word]:
        if self.english is None:
            raise AsrError("router: English ASR is not configured")
        try:
            words = self.english.transcribe(wav_path)
        except AsrError:
            raise
        except Exception as exc:
            raise AsrError(f"router: English ASR failed: {_one_line(exc, 200)}") from exc
        out: list[Word] = []
        for word in words:
            out.append(Word(w=word.w, s=float(word.s) + piece_s, e=float(word.e) + piece_s, lang="en"))
        return out

    def _transcribe_indic_group(self, lang: str, pieces: list[dict[str, Any]]) -> list[Word]:
        transcriber = IndicTranscriber(
            language=lang,
            decoder=self.decoder,
            python=self._indic_python or self.python,
            worker_cmd=self.worker_cmd,
        )
        wav_paths = [p["wav_path"] for p in pieces]
        windows = [(float(p["s"]), float(p["e"])) for p in pieces]
        words = transcriber.transcribe_pieces(wav_paths, windows)
        for word in words:
            word.lang = lang
        return words

    def transcribe(self, path: str) -> list[Word]:
        audio = vad._decode_audio(str(path))
        sr = vad.SAMPLE_RATE
        audio_s = len(audio) / float(sr) if len(audio) else None
        spans = vad.detect_speech_spans(str(path))
        # Only merge across tiny (<0.15 s) gaps so language switches separated by a
        # normal pause stay in separate pieces; never merge past 20 s before splitting.
        intervals = [
            (max(0.0, float(sp.s)), min(audio_s, float(sp.e)) if audio_s is not None else float(sp.e))
            for sp in spans
            if (float(sp.e) > 0.0 and float(sp.s) < (audio_s if audio_s is not None else float(sp.e)))
        ]
        merged_spans = _merge_spans(intervals, gap_s=ROUTER_SPLIT_GAP_S, max_s=20.0)
        pieces_windows = [(s, e) for s, e in merged_spans if e > s]
        # Further split to keep language ID / routing responsive to switches.
        split_windows: list[tuple[float, float]] = []
        for s, e in pieces_windows:
            split_windows.extend(_split_span(s, e, max_s=ROUTER_MAX_PIECE_S))
        if not split_windows:
            self.last_lang_segments = []
            return []

        tmp_dir = Path(tempfile.mkdtemp(prefix="editor_router_"))
        try:
            pieces: list[dict[str, Any]] = []
            for i, (s, e) in enumerate(split_windows):
                start_idx = max(0, round(s * sr))
                end_idx = min(len(audio), round(e * sr))
                if end_idx <= start_idx:
                    continue
                wav_path = tmp_dir / f"piece_{i:04d}.wav"
                piece_audio = audio[start_idx:end_idx]
                _write_piece_wav(wav_path, piece_audio, sr)
                try:
                    lang, conf = self.lid.identify(piece_audio, self.languages)
                except AsrError:
                    raise
                except Exception as exc:
                    raise AsrError(f"router: language ID failed: {_one_line(exc, 200)}") from exc
                lang = str(lang).strip().lower()
                if lang not in self.languages:
                    raise AsrError(
                        f"router: language ID returned unsupported label {lang!r} "
                        f"(allowed: {','.join(self.languages)})"
                    )
                conf = float(conf)
                conf = 0.0 if conf < 0.0 else min(conf, 1.0)
                pieces.append(
                    {
                        "s": float(s),
                        "e": float(e),
                        "wav_path": str(wav_path),
                        "raw_lang": lang,
                        "conf": conf,
                    }
                )

            labels = smooth_labels(
                [(p["raw_lang"], p["conf"]) for p in pieces],
                min_conf=self.min_conf,
                default=self.languages[0],
            )
            for piece, label in zip(pieces, labels):
                piece["lang"] = label

            # Transcribe: batch Indic pieces per language (one worker call per lang),
            # transcribe English per piece (needs per-piece time offset). Preserve
            # per-run segments for the index while keeping words in source-time order.
            runs = self._group_runs(pieces)
            segments: list[LangSpan] = []
            for run in runs:
                lang = str(run[0]["lang"])
                segments.append(
                    LangSpan(
                        s=float(run[0]["s"]),
                        e=float(run[-1]["e"]),
                        lang=lang,
                        conf=min(float(p["conf"]) for p in run),
                        engine=_route_engine(lang, self.decoder),
                    )
                )

            words: list[Word] = []
            indic_groups: dict[str, list[dict[str, Any]]] = {}
            for piece in pieces:
                lang = str(piece["lang"])
                if lang == "en":
                    words.extend(self._transcribe_english_piece(piece["wav_path"], float(piece["s"])))
                elif lang in ("te", "hi"):
                    indic_groups.setdefault(lang, []).append(piece)
                else:
                    raise AsrError(
                        f"router: no ASR engine for language {lang!r} (supported: te,hi,en)"
                    )

            for lang, group in indic_groups.items():
                words.extend(self._transcribe_indic_group(lang, group))

            words.sort(key=lambda w: (w.s, w.e))
            self.last_lang_segments = _merge_lang_segments(segments)
            return words
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
