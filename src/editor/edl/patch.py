## WHY: Make every edit an immutable, validated patch
## WHAT: Defines patch ops and apply_patch, the only mutator of an EDL
## RAISES: PatchError for unknown sources, out-of-source/invalid ranges or bad captions
## CHANGE HERE: Patch op models and application rules
"""Patches: the only way an edit changes.

Tools return a Patch. apply_patch() applies it to a copy of the EDL, validates
the result, and either returns the new version or raises PatchError. The
original EDL is never mutated, which is what makes undo and diffs cheap.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from .schema import MIN_CLIP_S, AspectName, Caption, Clip, Crop, DenoiseLevel, Edl
from .validator import ValidationIssue, validate_edl


class DeleteRange(BaseModel):
    """Remove [start, end) of a source from every clip that uses it."""

    op: Literal["delete_range"] = "delete_range"
    source_id: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> DeleteRange:
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        return self


class AddCaptions(BaseModel):
    op: Literal["add_captions"] = "add_captions"
    captions: list[Caption]
    replace: bool = False


class SetOutput(BaseModel):
    op: Literal["set_output"] = "set_output"
    aspect: AspectName


class SetClipCrops(BaseModel):
    """Crop window for every clip, in timeline order (None = no crop)."""

    op: Literal["set_clip_crops"] = "set_clip_crops"
    crops: list[Crop | None]


class SetGrade(BaseModel):
    """Apply one named colour grade to the whole output."""

    op: Literal["set_grade"] = "set_grade"
    look: str


class SetDenoise(BaseModel):
    """Set background-noise reduction applied to output audio at render time."""

    op: Literal["set_denoise"] = "set_denoise"
    level: DenoiseLevel = "medium"


PatchOp = Annotated[
    DeleteRange | AddCaptions | SetOutput | SetClipCrops | SetGrade | SetDenoise,
    Field(discriminator="op"),
]


class Patch(BaseModel):
    ops: list[PatchOp] = Field(default_factory=list)
    note: str = ""


class PatchError(Exception):
    def __init__(self, issues: list[ValidationIssue]):
        self.issues = issues
        super().__init__("; ".join(f"{i.code}: {i.message}" for i in issues))

    @classmethod
    def from_validation(cls, exc: ValidationError) -> PatchError:
        """Convert a pydantic ValidationError on patch ops into a loop-catchable PatchError."""
        issues: list[ValidationIssue] = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = err.get("msg", "invalid patch operation")
            issues.append(
                ValidationIssue(
                    code="invalid_op",
                    message=f"{loc}: {msg}" if loc else str(msg),
                )
            )
        return cls(issues or [ValidationIssue(code="invalid_op", message=str(exc))])


def _delete_range(clips: list[Clip], op: DeleteRange) -> list[Clip]:
    out: list[Clip] = []
    for c in clips:
        if c.source_id != op.source_id or op.end <= c.start or op.start >= c.end:
            out.append(c)
            continue
        if op.start > c.start:
            out.append(c.model_copy(update={"end": op.start}))
        if op.end < c.end:
            out.append(c.model_copy(update={"start": op.end}))
    return [c for c in out if (c.end - c.start) >= MIN_CLIP_S]


def _check_delete_range(durations: dict[str, float], op: DeleteRange) -> None:
    dur = durations.get(op.source_id)
    if dur is None or op.start >= dur:
        raise PatchError(
            [
                ValidationIssue(
                    code="range_outside_source",
                    message=(
                        f"cut [{op.start:g}, {op.end:g}) is outside source '{op.source_id}' "
                        f"(duration {dur if dur is not None else 0.0:g}s)"
                    ),
                    path="ops",
                )
            ]
        )


def apply_patch(edl: Edl, patch: Patch) -> Edl:
    """Return a new, validated EDL. Raises PatchError if invalid; no-ops keep edl.version."""
    if not patch.ops:
        return edl.model_copy(deep=True)

    new = edl.model_copy(deep=True)
    durations = {s.id: s.duration_s for s in new.sources}
    for op in patch.ops:
        if isinstance(op, DeleteRange):
            _check_delete_range(durations, op)
            new.clips = _delete_range(new.clips, op)
        elif isinstance(op, AddCaptions):
            new.captions = list(op.captions) if op.replace else new.captions + list(op.captions)
        elif isinstance(op, SetOutput):
            new.output = new.output.model_copy(update={"aspect": op.aspect})
        elif isinstance(op, SetGrade):
            new.output = new.output.model_copy(update={"grade": op.look})
        elif isinstance(op, SetDenoise):
            new.output = new.output.model_copy(update={"denoise": op.level})
        elif isinstance(op, SetClipCrops):
            if len(op.crops) != len(new.clips):
                raise PatchError(
                    [
                        ValidationIssue(
                            code="crop_count",
                            message=f"{len(op.crops)} crops for {len(new.clips)} clips",
                        )
                    ]
                )
            new.clips = [c.model_copy(update={"crop": cr}) for c, cr in zip(new.clips, op.crops)]

    # Clip ids are renumbered when clips change (split clips share ids until then).
    # Stable ids are a TODO.
    if new.clips != edl.clips:
        new.clips = [c.model_copy(update={"id": f"c{i}"}) for i, c in enumerate(new.clips, 1)]
    issues = validate_edl(new)
    if issues:
        raise PatchError(issues)

    if new.model_dump(exclude={"version"}) == edl.model_dump(exclude={"version"}):
        return edl.model_copy(deep=True)
    new.version = edl.version + 1
    return new
