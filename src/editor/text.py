## WHY: Measure Indic words by visible glyphs, not raw code points (combining marks)
## WHAT: visible_len() counts characters excluding Mn/Mc/Me marks and zero-width joiners
## RAISES: no raises
## CHANGE HERE: Shared text-length helpers only; keep free of editor imports
"""Unicode-aware text length shared by ASR cleanup, captions and SRT wrapping."""

from __future__ import annotations

import unicodedata

_SKIP_CATEGORIES = frozenset({"Mn", "Mc", "Me"})


def visible_len(text: str) -> int:
    """Character count ignoring combining marks (Mn, Mc, Me) and ZWJ (U+200D)."""
    return sum(
        1
        for ch in text
        if ch != "\u200d" and unicodedata.category(ch) not in _SKIP_CATEGORIES
    )
