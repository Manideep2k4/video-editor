## WHY: Keep the EDL JSON shape stable for old files and new tools
## WHAT: Defines Source, Clip, Caption, Crop, DenoiseLevel, Output and new_edl
## RAISES: pydantic validation errors on malformed timeline data
## CHANGE HERE: New fields must remain optional/defaulted for old JSON
"""The EDL (edit decision list) is the single source of truth for an edit.

The agent never touches video. It reads the media index, calls tools, and the
tools return patches to this structure. Rendering turns a final EDL into a file.

Conventions:
- All times are seconds in SOURCE time.
- Ranges are half-open: [start, end).
- Clips play back-to-back in list order; program time is derived, not stored.
- Captions are anchored to source time so cuts never desync them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MIN_CLIP_S = 0.04  # about one frame at 25 fps; shorter slivers are dropped
MIN_SPEED = 0.5
MAX_SPEED = 2.0

AspectName = Literal["16:9", "9:16", "1:1"]
DenoiseLevel = Literal["off", "light", "medium", "strong"]
GRADE_NAMES = ("warm", "cool", "cinematic", "vintage", "bw", "vivid")


class Source(BaseModel):
    id: str
    path: str
    duration_s: float = Field(gt=0)
    fps: float = Field(default=30.0, gt=0)
    width: int | None = None  # source pixels; the renderer never upscales past these
    height: int | None = None
    has_audio: bool = True  # False: the renderer inserts silence instead of failing


class Crop(BaseModel):
    """Normalized crop window inside the source frame (0..1)."""

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)


class Clip(BaseModel):
    id: str
    source_id: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    speed: float = Field(default=1.0, gt=0)
    crop: Crop | None = None

    @property
    def program_duration_s(self) -> float:
        return (self.end - self.start) / self.speed


class Caption(BaseModel):
    source_id: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    text: str


class Output(BaseModel):
    aspect: AspectName = "16:9"
    grade: str | None = None
    denoise: DenoiseLevel = "off"  # render-time audio noise reduction; old EDL JSON loads as off


class Edl(BaseModel):
    version: int = 1
    sources: list[Source]
    clips: list[Clip]
    captions: list[Caption] = Field(default_factory=list)
    output: Output = Field(default_factory=Output)

    @property
    def duration_s(self) -> float:
        return sum(c.program_duration_s for c in self.clips)


def new_edl(sources: list[Source]) -> Edl:
    """An untouched edit: each source played in full, in order.

    A single portrait source (display height > width) defaults to 9:16 so an
    edit that never asks for an aspect ratio does not crop it to landscape.
    """
    clips = [
        Clip(id=f"c{i}", source_id=s.id, start=0.0, end=s.duration_s)
        for i, s in enumerate(sources, start=1)
    ]
    edl = Edl(sources=sources, clips=clips)
    src = sources[0] if len(sources) == 1 else None
    if src is not None and src.width and src.height and src.height > src.width:
        edl.output.aspect = "9:16"
    return edl