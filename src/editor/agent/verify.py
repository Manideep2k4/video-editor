## WHY: Catch bad edits before paying for a final render
## WHAT: Checks missing edits, clipped words, face framing and preview findings
## RAISES: no raises; returns Finding records instead
## CHANGE HERE: Finding codes, thresholds and feedback text
"""Verify an edit against the request and the media index, before anything is rendered.

Pure code, no LLM and no video: every check reads the EDL and the index. Findings come
in two kinds. "error" means the result does not do what was asked, so the loop asks the
planner for a corrected plan. "warn" is reported to the user but never triggers a retry.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from ..edl import Edl
from ..index import MediaIndex
from ..preview import PreviewResult, inspect_preview

# The user asked for a shorter video, so removing most of it is the point.
_TRIM_INTENT = re.compile(
    r"reel|short|highlight|best (part|moment)|trim|summar|\d+\s*(s\b|sec|second|min)", re.IGNORECASE
)
_CAPTION_INTENT = re.compile(r"caption|subtitle", re.IGNORECASE)
_ASPECT_INTENT = {
    "9:16": re.compile(r"reel|vertical|9:16|shorts|tiktok|story|stories|portrait", re.IGNORECASE),
    "1:1": re.compile(r"square|1:1", re.IGNORECASE),
}


class Finding(BaseModel):
    severity: Literal["error", "warn"]
    code: str
    message: str


PREVIEW_FINDING_CODES = {
    "render_duration_mismatch",
    "frozen_preview",
    "black_frame",
    "missing_audio",
    "caption_out_of_range",
}


def preview_findings(
    edl: Edl,
    path: str,
    *,
    preview: PreviewResult | None = None,
) -> list[Finding]:
    """Turn cheap proxy-render checks into the same Finding type as check_edit."""
    return [
        Finding(**item)
        for item in inspect_preview(edl, path, preview=preview)
        if item["code"] in PREVIEW_FINDING_CODES
    ]


def check_edit(
    intent: str, before: Edl, after: Edl, indexes: dict[str, MediaIndex]
) -> list[Finding]:
    found: list[Finding] = []
    has_transcript = any(i.words for i in indexes.values())

    # 1. Did it throw away most of the video without being asked to?
    if before.duration_s > 0 and not _TRIM_INTENT.search(intent):
        removed = 1 - after.duration_s / before.duration_s
        if removed > 0.5:
            found.append(
                Finding(
                    severity="error",
                    code="over_removal",
                    message=f"the edit removes {removed:.0%} of the video, but the request "
                    "did not ask for a much shorter result",
                )
            )

    # 2. Did every part of the request happen?
    if _CAPTION_INTENT.search(intent) and has_transcript and not after.captions:
        found.append(
            Finding(severity="error", code="missing_captions", message="captions were asked for but none were added")
        )
    for aspect, pattern in _ASPECT_INTENT.items():
        if pattern.search(intent) and after.output.aspect != aspect:
            found.append(
                Finding(
                    severity="error",
                    code="missing_aspect",
                    message=f"the output should be {aspect} but is {after.output.aspect}",
                )
            )
            break

    # 3. Warnings: cuts through a word, and the speaker leaving the crop.
    for clip in after.clips:
        idx = indexes.get(clip.source_id)
        if idx is None:
            continue
        source = next((s for s in after.sources if s.id == clip.source_id), None)
        for t, side in ((clip.start, "start"), (clip.end, "end")):
            edge = t <= 0.01 or (source is not None and t >= source.duration_s - 0.01)
            if edge:
                continue
            hit = next((w for w in idx.words if w.s + 0.05 < t < w.e - 0.05), None)
            if hit:
                found.append(
                    Finding(
                        severity="warn",
                        code="clipped_word",
                        message=f"clip {clip.id} {side} at {t:.1f}s cuts through the word '{hit.w}'",
                    )
                )
        if clip.crop:
            faces = [f for f in idx.face_samples(clip.start, clip.end) if clip.start <= f.t < clip.end]
            if faces:
                c = clip.crop
                out = sum(
                    1
                    for f in faces
                    if not (c.x <= f.cx <= c.x + c.w and c.y <= f.cy <= c.y + c.h)
                )
                if out / len(faces) > 0.2:
                    found.append(
                        Finding(
                            severity="warn",
                            code="face_out_of_frame",
                            message=f"clip {clip.id}: the speaker is outside the crop in "
                            f"{out / len(faces):.0%} of sampled frames (they move within the clip)",
                        )
                    )
    return found


def score(findings: list[Finding]) -> tuple[int, int]:
    return (sum(f.severity == "error" for f in findings), sum(f.severity == "warn" for f in findings))


def feedback(findings: list[Finding]) -> str:
    errors = [f.message for f in findings if f.severity == "error"]
    warnings = [f.message for f in findings if f.severity == "warn"][:3]
    problems = "; ".join(errors + warnings)
    return (
        f"A previous attempt had these problems: {problems}. "
        "Plan again with different tools or parameters so the result matches the request."
    )