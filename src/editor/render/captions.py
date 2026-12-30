## WHY: Burn captions at edited times without shifting source words
## WHAT: Maps source-time captions to timeline cues and writes wrapped SRT (<=2 lines)
## RAISES: no raises; empty caption lists yield empty SRT output
## CHANGE HERE: Cue math, line wrap limit and SRT escaping/style
"""Map source-time captions onto the edited timeline and write SRT."""

from __future__ import annotations

from ..edl import Edl
from ..text import visible_len


def default_max_chars(aspect: str) -> int:
    """Default visible-character budget per line: 32 for 16:9, 24 for 9:16 (and square)."""
    return 32 if aspect == "16:9" else 24


def _wrap_text(text: str, limit: int) -> str:
    """Wrap caption text into at most 2 lines at word boundaries.

    Picks the split that fits both lines under `limit` when one exists (most balanced
    of the fitting splits); otherwise minimises total overflow without splitting a word.
    A single over-long word is left alone on its line and may overflow.
    """
    words = text.split()
    if not words:
        return ""
    if len(words) == 1 or visible_len(text) <= limit:
        return " ".join(words)
    best_pair: tuple[str, str] | None = None
    best_score: tuple[int, int] | None = None
    for k in range(1, len(words)):
        l1 = " ".join(words[:k])
        l2 = " ".join(words[k:])
        len1, len2 = visible_len(l1), visible_len(l2)
        overflow = max(0, len1 - limit) + max(0, len2 - limit)
        cand_score = (overflow, abs(len1 - len2))
        if best_score is None or cand_score < best_score:
            best_score = cand_score
            best_pair = (l1, l2)
    if best_pair is None:
        return " ".join(words)
    return f"{best_pair[0]}\n{best_pair[1]}"


def program_cues(edl: Edl) -> list[tuple[float, float, str]]:
    """Captions in program time. A caption spanning a cut shows only in its first clip."""
    spans = []
    offset = 0.0
    for clip in edl.clips:
        spans.append((offset, clip))
        offset += clip.program_duration_s
    cues: list[tuple[float, float, str]] = []
    for cap in edl.captions:
        for offset, clip in spans:
            if cap.source_id != clip.source_id:
                continue
            if not (clip.start <= cap.start < clip.end):
                continue
            lo, hi = max(cap.start, clip.start), min(cap.end, clip.end)
            if hi > lo:
                cues.append(
                    (
                        offset + (lo - clip.start) / clip.speed,
                        offset + (hi - clip.start) / clip.speed,
                        cap.text,
                    )
                )
            break
    return sorted(cues)


def _ts(t: float) -> str:
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(edl: Edl, max_chars: int | None = None) -> str:
    limit = max_chars or default_max_chars(edl.output.aspect)
    blocks = []
    for i, (start, end, text) in enumerate(program_cues(edl), 1):
        blocks.append(f"{i}\n{_ts(start)} --> {_ts(end)}\n{_wrap_text(text, limit)}\n")
    return "\n".join(blocks)
