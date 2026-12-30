## WHY: Detect Telugu, Hindi and English fillers without flagging real common words
## WHAT: Holds per-language filler lists and matches timed words to hesitation/marker kinds
## RAISES: no raises; pure string and Word matching
## CHANGE HERE: Starter filler lists (need native review) or elongation patterns
"""Filler lists and matching for English, Hindi and Telugu (plus romanized forms).

Hesitations ("um", "उम", "ఉమ్") are the default removal target; discourse markers
("basically", "matlab", "అంటే", "you know") are opt-in via level="all".
Matching uses align_text.normalise_token and allows elongated spellings of hesitations.
"""

from __future__ import annotations

import re

from .align_text import normalise_token
from .schema import Filler, Word

# starter list, needs native review (hi/te include romanized forms alongside native script)
HESITATIONS: dict[str, tuple[str, ...]] = {
    "en": ("um", "uh", "umm", "uhh", "erm", "er", "ah", "hmm", "hm", "mm", "mmm"),
    "hi": ("उम", "उम्म", "अम्म", "हम्म", "हम्", "um", "umm"),
    "te": ("ఉమ్", "ఉమ్మ్", "హమ్", "హ్మ్", "um", "umm"),
}

# starter list, needs native review (matlab / ante / yani are romanized Hindi/Telugu forms)
MARKERS: dict[str, tuple[str, ...]] = {
    "en": ("basically", "actually", "you know"),
    "hi": ("मतलब", "matlab", "यानी", "बेसिकली", "एक्चुअली", "yani"),
    "te": ("అంటే", "ante"),
}

# Real common words that must never be flagged even if a pattern is loosened later.
NEVER_FILLERS = frozenset({"आ", "तो", "हूं", "ఆ", "తో"})

# Code-point `c+` repetition would split virama-built conjuncts (e.g. उम्म = उ+म+्+म),
# so Indic hesitations use syllable-aware patterns. None match आ, तो, हूं or हम ("we").
_INDIC_PATTERNS: dict[str, str] = {
    "उम": r"उ+(?:म्)*म",
    "उम्म": r"उ+(?:म्)*म",
    "अम्म": r"अ+(?:म्)*म",
    "हम्म": r"ह+(?:म्)+म?",
    "हम्": r"ह+(?:म्)+म?",
    "ఉమ్": r"ఉ+(?:మ్)+మ?",
    "ఉమ్మ్": r"ఉ+(?:మ్)+మ?",
    "హమ్": r"హ+(?:మ్)+మ?",
    "హ్మ్": r"హ్+(?:మ్)+",
}


def _clean(token: str) -> str:
    """normalise_token plus collapsed inner whitespace (for 'you know')."""
    return " ".join(normalise_token(token).split())


def _latin_pattern(word: str) -> str:
    """Build an anchored-friendly regex allowing repeated-letter elongation."""
    parts: list[str] = []
    i = 0
    while i < len(word):
        j = i + 1
        while j < len(word) and word[j] == word[i]:
            j += 1
        parts.append(f"{re.escape(word[i])}+")
        i = j
    pat = "".join(parts)
    return r"m{2,}" if pat == "m+" else pat  # never flag a bare "m" token


def _build_hesitation_patterns() -> tuple[re.Pattern[str], ...]:
    seen: dict[str, re.Pattern[str]] = {}
    for words in HESITATIONS.values():
        for word in words:
            norm = _clean(word)
            pat = _INDIC_PATTERNS.get(norm) if not norm.isascii() else _latin_pattern(norm)
            if pat is not None and pat not in seen:
                seen[pat] = re.compile(pat)
    return tuple(seen.values())


_HESITATION_RE = _build_hesitation_patterns()


def _build_marker_maps() -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    single: dict[str, str] = {}
    double: dict[tuple[str, str], str] = {}
    for words in MARKERS.values():
        for word in words:
            norm = _clean(word)
            parts = norm.split(" ")
            single[norm] = norm
            if len(parts) == 2:
                double[(parts[0], parts[1])] = norm
    return single, double


_SINGLE_MARKERS, _DOUBLE_MARKERS = _build_marker_maps()


def is_hesitation(token: str) -> bool:
    """True when the normalised token is a listed (or elongated) hesitation."""
    norm = _clean(token)
    if not norm or norm in NEVER_FILLERS:
        return False
    return any(p.fullmatch(norm) for p in _HESITATION_RE)


def detect_fillers(words: list[Word]) -> list[Filler]:
    """Return hesitation and marker spans found in `words` (kind set on each)."""
    fillers: list[Filler] = []
    i = 0
    while i < len(words):
        w = words[i]
        tok = _clean(w.w)
        found: Filler | None = None
        step = 1
        if tok and tok not in NEVER_FILLERS:
            if tok in _SINGLE_MARKERS:
                found = Filler(s=w.s, e=w.e, type=tok, kind="marker")
            elif i + 1 < len(words):
                nxt = _clean(words[i + 1].w)
                two = _DOUBLE_MARKERS.get((tok, nxt))
                if two:
                    found = Filler(s=w.s, e=words[i + 1].e, type=two, kind="marker")
                    step = 2
            if found is None and is_hesitation(tok):
                found = Filler(s=w.s, e=w.e, type=tok, kind="hesitation")
        if found is not None:
            fillers.append(found)
        i += step
    return fillers
