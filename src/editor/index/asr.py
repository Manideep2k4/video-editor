## WHY: Provide local word-level transcription without a hosted API
## WHAT: Wraps faster-whisper in the Transcriber interface
## RAISES: ImportError when the asr extra is missing; backend audio/model errors
## CHANGE HERE: Model options and word normalization
"""Word-level speech recognition with faster-whisper (optional dependency).

Install:  pip install -e ".[asr]"

Whisper tends to clean up speech and drop fillers like "um". Seeding it with a
prompt full of disfluencies is a commonly used way to make it keep them. That is
a heuristic, not a guarantee: measure filler recall on your own labeled clips
before trusting `remove_fillers`, and look at verbatim-focused models (for
example CrisperWhisper, whose standard weights are non-commercial) if recall
is too low.
"""

from __future__ import annotations

import logging
from typing import Any

from .schema import Word

VERBATIM_PROMPT = "Umm, let me think like, hmm... Okay, here's what I'm, like, thinking."
log = logging.getLogger(__name__)
MIN_WORD_S = 0.02
MAX_WORD_S = 1.5  # Whisper sometimes stretches a word over a long stretch of audio


class FasterWhisperTranscriber:
    """Implements the Transcriber protocol.

    `model` can be injected (any object with a faster-whisper style
    `transcribe`), which is how the tests run without downloading weights.
    """

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        *,
        device: str = "auto",
        compute_type: str = "auto",
        language: str | None = None,
        keep_fillers: bool = True,
        vad_filter: bool = True,
        model: Any = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.keep_fillers = keep_fillers
        self.vad_filter = vad_filter
        self._model = model
        self._model_injected = model is not None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    'faster-whisper is not installed: pip install -e ".[asr]"'
                ) from exc
            self._model = WhisperModel(
                self.model_size, device=self.device, compute_type=self.compute_type
            )
        return self._model

    def _run(self, path: str) -> list[Word]:
        segments, _info = self._load().transcribe(
            path,
            word_timestamps=True,
            vad_filter=self.vad_filter,
            language=self.language,
            initial_prompt=VERBATIM_PROMPT if self.keep_fillers else None,
        )
        words: list[Word] = []
        for segment in segments:
            for w in segment.words or []:
                text = w.word.strip()
                if not text:
                    continue
                start = max(0.0, float(w.start))
                end = float(w.end)
                if end <= start:
                    end = start + MIN_WORD_S
                end = min(end, start + MAX_WORD_S)
                words.append(Word(w=text, s=start, e=end))
        return words

    def transcribe(self, path: str) -> list[Word]:
        try:
            words = self._run(path)
        except RuntimeError as exc:
            # "auto" picks the GPU when CUDA looks present, but the NVIDIA libraries
            # (cublas/cudnn) are often missing. Fall back to CPU instead of crashing.
            gpu_problem = any(k in str(exc).lower() for k in ("cublas", "cudnn", "cuda"))
            if self.device != "auto" or not gpu_problem or self._model_injected:
                raise
            print(f"ASR: CUDA unavailable ({exc}); falling back to CPU int8. Install `pip install -e .[gpu]` for CTranslate2 CUDA libs.")
            log.warning("GPU unavailable (%s); retrying on CPU", exc)
            self.device, self.compute_type, self._model = "cpu", "int8", None
            words = self._run(path)
        return words