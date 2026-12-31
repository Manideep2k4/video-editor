## WHY: Route mixed-language audio to the right ASR engine per piece
## WHAT: Protocol plus Whisper detect_language wrapper (restricted/renormalised) and label smoothing
## RAISES: RuntimeError/AsrError from underlying Whisper model loading; no network
## CHANGE HERE: Allowed-language handling, confidence renormalisation, smoothing heuristics
"""Local language identification for short 16 kHz mono audio pieces.

The router uses this to decide which ASR engine should transcribe each piece.
Only languages in the allowlist are considered; probabilities are renormalised
over that allowlist so the result is meaningful for mixed-language work.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np


class LangId(Protocol):
    def identify(self, audio: np.ndarray, allowed: Sequence[str]) -> tuple[str, float]:
        """Return (language_code, confidence in 0..1) for 16 kHz mono float32 audio."""
        ...


def _renormalise_allowed(
    probs: Sequence[tuple[str, float]], allowed: Sequence[str]
) -> tuple[str, float]:
    """Keep allowed codes only, renormalise to sum 1, and return the argmax."""
    allowed_set = {str(code) for code in allowed}
    kept = [(str(code), float(prob)) for code, prob in probs if str(code) in allowed_set]
    if not kept:
        # detect_language did not return any allowed code: pick first allowed deterministically.
        return str(allowed[0]), 0.0
    total = sum(max(0.0, prob) for _, prob in kept)
    if total <= 0.0:
        return str(allowed[0]), 0.0
    normed = [(code, max(0.0, prob) / total) for code, prob in kept]
    lang, conf = max(normed, key=lambda item: item[1])
    return lang, conf


def smooth_labels(
    labels: list[tuple[str, float]], min_conf: float, default: str
) -> list[str]:
    """Resolve per-piece (label, conf) into stable labels.

    - conf >= min_conf keeps its label.
    - low-conf: use neighbour label if previous and next confident labels agree.
    - low-conf otherwise: previous resolved label, else next confident label, else default.
    """
    resolved: list[str | None] = []
    confident: list[str | None] = []
    for label, conf in labels:
        if conf >= min_conf:
            resolved.append(str(label))
            confident.append(str(label))
        else:
            resolved.append(None)
            confident.append(None)

    # Forward fill / neighbour agreement for unresolved pieces.
    for i, value in enumerate(resolved):
        if value is not None:
            continue
        prev_conf = next((confident[j] for j in range(i - 1, -1, -1) if confident[j] is not None), None)
        next_conf = next((confident[j] for j in range(i + 1, len(confident)) if confident[j] is not None), None)
        prev_resolved = next((resolved[j] for j in range(i - 1, -1, -1) if resolved[j] is not None), None)
        if prev_conf is not None and next_conf is not None and prev_conf == next_conf:
            resolved[i] = prev_conf
        elif prev_resolved is not None:
            resolved[i] = prev_resolved
        elif next_conf is not None:
            resolved[i] = next_conf
        else:
            resolved[i] = str(default)

    return [str(v) for v in resolved]


class WhisperLangId:
    """Language-ID using faster-whisper's WhisperModel.detect_language.

    `model_obj` can be injected for tests (any object with a compatible
    `detect_language(audio, ...)` method). When not injected, the faster-whisper
    model is loaded lazily and falls back from GPU to CPU int8 on CUDA errors.
    """

    def __init__(
        self,
        model: str = "small",
        device: str = "auto",
        compute_type: str | None = None,
        model_obj: Any = None,
    ) -> None:
        self.model = model
        self.device = device
        self.compute_type = "auto" if compute_type is None else compute_type
        self._model = model_obj
        self._model_injected = model_obj is not None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    'faster-whisper is not installed: pip install -e ".[asr]"'
                ) from exc
            self._model = WhisperModel(
                self.model, device=self.device, compute_type=self.compute_type
            )
        return self._model

    def _detect(self, audio: np.ndarray):
        model = self._load()
        return model.detect_language(audio=audio)

    def _run_detect(self, audio: np.ndarray):
        try:
            return self._detect(audio)
        except RuntimeError as exc:
            gpu_problem = any(k in str(exc).lower() for k in ("cublas", "cudnn", "cuda"))
            if self.device != "auto" or not gpu_problem or self._model_injected:
                raise
            self.device, self.compute_type, self._model = "cpu", "int8", None
            return self._detect(audio)

    def identify(self, audio: np.ndarray, allowed: Sequence[str]) -> tuple[str, float]:
        allowed_codes = [str(code) for code in allowed]
        if not allowed_codes:
            raise ValueError("allowed languages must not be empty")
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.shape[0] < 8000:  # < 0.5 s at 16 kHz
            return allowed_codes[0], 0.0
        result = self._run_detect(audio)
        # faster-whisper returns (language, language_probability, all_language_probs)
        # where all_language_probs is list[tuple[str, float]].
        if not isinstance(result, (tuple, list)) or len(result) < 3:
            raise RuntimeError(f"unexpected detect_language result: {type(result)!r}")
        all_probs = result[2]
        return _renormalise_allowed(all_probs, allowed_codes)
