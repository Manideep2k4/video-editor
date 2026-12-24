## WHY: Give the index builder a content classifier for speech/music/noise
## WHAT: Wraps the research zero-shot AST or a trained MLP head as label_audio(path)
## RAISES: ImportError/RuntimeError when the research modules or model are unavailable
## CHANGE HERE: Model aliases, default checkpoint, device selection
"""Audio content labelling for MediaIndex (`--audio-classes`).

Heavy ML imports stay lazy so ordinary indexing needs no torch/transformers.
`model_path` accepts:
  - "ast" / "audioset": MIT/ast-finetuned-audioset-10-10-0.4593 (zero-shot, no training)
  - "ast-small" / "audioset-small": bookbot/distil-ast-audioset (smaller fallback)
  - a path to a trained head `model.npz` (research/audio_classifier/label.py)
  - any HF AST AudioSet checkpoint id
"""
from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

DEFAULT_AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
SMALL_AST_MODEL = "bookbot/distil-ast-audioset"


def _research_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "research" / "audio_classifier"


def label_audio(
    path: str,
    model_path: str = "ast",
    *,
    device: str = "cpu",
) -> list[tuple[float, float, str]]:
    """Return [(start, end, label), ...] with label in speech/music/noise."""
    rdir = _research_dir()
    if not rdir.is_dir():
        raise FileNotFoundError(f"research classifier folder missing: {rdir}")
    if str(rdir) not in sys.path:
        sys.path.insert(0, str(rdir))

    name = model_path.strip()
    if name in ("ast", "audioset"):
        from zero_shot_audioset import DEFAULT_MODEL, label_audio as zs_label
        return zs_label(path, DEFAULT_MODEL, device=device)
    if name in ("ast-small", "audioset-small"):
        from zero_shot_audioset import SMALL_MODEL, label_audio as zs_label
        return zs_label(path, SMALL_MODEL, device=device)
    if Path(name).suffix.lower() == ".npz":
        from label import label_audio as head_label
        return head_label(path, name, device=device)
    from zero_shot_audioset import label_audio as zs_label
    return zs_label(path, name, device=device)


def make_classifier(model_path: str, *, device: str = "cpu"):
    """Callable taking a media path and returning (start, end, label) spans."""
    return partial(label_audio, model_path=model_path, device=device)
