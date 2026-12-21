## WHY: Keep supplied transcripts correct while reusing ASR word timings
## WHAT: Pure NFC/punctuation-insensitive word alignment with difflib
## RAISES: no I/O; raises ValueError only when a transcript has no words
## CHANGE HERE: Normalisation rules, interpolation and opcode handling
"""Pure helpers for mapping a trusted transcript onto timed ASR words."""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections.abc import Sequence

from .schema import Word

_SRT_TAG = re.compile(r"<[^>]+>")


def normalise_token(text: str) -> str:
    """Fold case and punctuation so Telugu/Devanagari spelling variants compare."""
    cleaned = unicodedata.normalize("NFC", str(text)).lower()
    return "".join(
        ch for ch in cleaned if not unicodedata.category(ch).startswith("P")
    ).strip()


def parse_transcript(text: str, *, is_srt: bool = False) -> list[str]:
    """Split UTF-8 transcript text into words; skip SRT indexes/timestamps if asked."""
    if is_srt:
        kept = []
        for raw in text.splitlines():
            line = _SRT_TAG.sub("", raw).strip()
            if not line or line.isdigit() or "-->" in line:
                continue
            kept.append(line)
        text = "\n".join(kept)
    words = text.split()
    if not words:
        raise ValueError("transcript has no words")
    return words


def _interpolate(
    times: list[tuple[float, float] | None], step: float, start: float
) -> list[tuple[float, float]]:
    known = [n for n, value in enumerate(times) if value is not None]
    out: list[tuple[float, float]] = []
    for n, value in enumerate(times):
        if value is not None:
            out.append(value)
            continue
        prev = next((k for k in reversed(known) if k < n), None)
        nxt = next((k for k in known if k > n), None)
        if prev is not None and nxt is not None:
            slots = nxt - prev - 1
            span = max(times[nxt][0] - times[prev][1], 0.0)
            gap = max(span / slots, 0.01) if slots else 0.01
            duration = min(step, gap)
            s = times[prev][1] + gap * (n - prev - 1)
        else:
            duration = step
            if prev is not None:
                s = times[prev][1] + step * (n - prev)
            elif nxt is not None:
                s = times[nxt][0] - step * (nxt - n)
            else:
                s = start + step * n
        s = max(0.0, s)
        out.append((s, s + duration))
    return out


def align_transcript(
    asr_words: Sequence[Word], supplied_words: Sequence[str]
) -> tuple[list[Word], int]:
    """Return supplied words with ASR timings and how many exactly matched."""
    if not supplied_words:
        raise ValueError("transcript has no words")
    asr_norm = [normalise_token(w.w) for w in asr_words]
    supplied_norm = [normalise_token(w) for w in supplied_words]
    matcher = difflib.SequenceMatcher(None, asr_norm, supplied_norm, autojunk=False)

    times: list[tuple[float, float] | None] = [None] * len(supplied_words)
    agrees: list[bool | None] = [None] * len(supplied_words)
    matched = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            continue
        for offset in range(i2 - i1):
            timed = asr_words[i1 + offset]
            times[j1 + offset] = (timed.s, timed.e)
            agrees[j1 + offset] = timed.agree
            matched += 1

    durations = [max(w.e - w.s, 0.01) for w in asr_words]
    step = sum(durations) / len(durations) if durations else 0.3
    start = asr_words[0].s if asr_words else 0.0
    aligned = [
        Word(w=str(word), s=s, e=e, agree=agrees[n])
        for n, (word, (s, e)) in enumerate(
            zip(supplied_words, _interpolate(times, step, start))
        )
    ]
    return aligned, matched
