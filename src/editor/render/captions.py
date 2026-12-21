## WHY: Burn captions at edited times without shifting source words
## WHAT: Maps source-time captions to timeline cues and writes SRT
## RAISES: no raises; empty caption lists yield empty SRT output
## CHANGE HERE: Cue math and SRT escaping/style
"""Map source-time captions onto the edited timeline and write SRT."""

from __future__ import annotations

from ..edl import Edl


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


def to_srt(edl: Edl) -> str:
    blocks = []
    for i, (start, end, text) in enumerate(program_cues(edl), 1):
        blocks.append(f"{i}\n{_ts(start)} --> {_ts(end)}\n{text}\n")
    return "\n".join(blocks)
