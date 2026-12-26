## WHY: Stop invalid timelines before they reach ffmpeg
## WHAT: Validates ids, ranges, speeds, empty timelines and caption bounds
## RAISES: no raises; returns ValidationIssue records
## CHANGE HERE: Validation rules and issue codes
"""Hard checks every EDL must pass before it is shown, saved or rendered."""

from __future__ import annotations

from pydantic import BaseModel

from .schema import GRADE_NAMES, MAX_SPEED, MIN_CLIP_S, MIN_SPEED, Edl

EPS = 1e-6


class ValidationIssue(BaseModel):
    code: str
    message: str
    path: str = ""


def validate_edl(edl: Edl) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    durations: dict[str, float] = {}
    for i, s in enumerate(edl.sources):
        if s.id in durations:
            issues.append(
                ValidationIssue(
                    code="duplicate_source",
                    message=f"source id '{s.id}' appears more than once",
                    path=f"sources[{i}]",
                )
            )
        durations[s.id] = s.duration_s

    if not edl.clips:
        issues.append(
            ValidationIssue(code="empty_timeline", message="the edit has no clips")
        )

    if edl.output.grade is not None and edl.output.grade not in GRADE_NAMES:
        issues.append(
            ValidationIssue(
                code="unknown_grade",
                message=f"unknown colour grade '{edl.output.grade}' (choose from {', '.join(GRADE_NAMES)})",
                path="output.grade",
            )
        )

    seen_clip_ids: set[str] = set()
    for i, c in enumerate(edl.clips):
        path = f"clips[{i}]"
        if c.id in seen_clip_ids:
            issues.append(
                ValidationIssue(
                    code="duplicate_clip",
                    message=f"clip id '{c.id}' appears more than once",
                    path=path,
                )
            )
        seen_clip_ids.add(c.id)

        if c.source_id not in durations:
            issues.append(
                ValidationIssue(
                    code="unknown_source",
                    message=f"clip '{c.id}' uses missing source '{c.source_id}'",
                    path=path,
                )
            )
            continue

        if c.end <= c.start:
            issues.append(
                ValidationIssue(
                    code="bad_range",
                    message=f"clip '{c.id}' ends ({c.end}) before it starts ({c.start})",
                    path=path,
                )
            )
        elif c.end - c.start < MIN_CLIP_S - EPS:
            issues.append(
                ValidationIssue(
                    code="clip_too_short",
                    message=f"clip '{c.id}' is {c.end - c.start:.3f}s, under {MIN_CLIP_S}s",
                    path=path,
                )
            )
        if c.end > durations[c.source_id] + EPS:
            issues.append(
                ValidationIssue(
                    code="out_of_range",
                    message=(
                        f"clip '{c.id}' ends at {c.end}s but source "
                        f"'{c.source_id}' is {durations[c.source_id]}s long"
                    ),
                    path=path,
                )
            )
        if c.crop and (c.crop.x + c.crop.w > 1 + EPS or c.crop.y + c.crop.h > 1 + EPS):
            issues.append(
                ValidationIssue(
                    code="crop_out_of_bounds",
                    message=f"clip '{c.id}' crop window extends outside the frame",
                    path=path,
                )
            )
        if not (MIN_SPEED - EPS <= c.speed <= MAX_SPEED + EPS):
            issues.append(
                ValidationIssue(
                    code="bad_speed",
                    message=f"clip '{c.id}' speed {c.speed} is outside {MIN_SPEED}-{MAX_SPEED}",
                    path=path,
                )
            )

    for i, cap in enumerate(edl.captions):
        path = f"captions[{i}]"
        if cap.source_id not in durations:
            issues.append(
                ValidationIssue(
                    code="unknown_source",
                    message=f"caption uses missing source '{cap.source_id}'",
                    path=path,
                )
            )
            continue
        if cap.end <= cap.start:
            issues.append(
                ValidationIssue(
                    code="bad_range",
                    message="caption ends before it starts",
                    path=path,
                )
            )
        if cap.end > durations[cap.source_id] + EPS:
            issues.append(
                ValidationIssue(
                    code="out_of_range",
                    message="caption extends past the end of its source",
                    path=path,
                )
            )

    return issues