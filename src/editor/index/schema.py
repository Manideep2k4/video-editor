"""The media index: what the agent knows about a source, as text and timestamps.

Built once per upload. The agent reads this instead of raw frames.
All times are seconds in source time.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Span(BaseModel):
    s: float = Field(ge=0)
    e: float = Field(gt=0)


class Word(Span):
    w: str
    spk: int | None = None


class Filler(Span):
    type: str


class Shot(Span):
    id: int
    caption: str | None = None  # filled lazily by a VLM, only when a tool needs it


class Segment(Span):
    """A sentence-sized stretch of speech, scored for how well it would work in a short reel."""

    text: str
    score: float = Field(default=0.0, ge=0, le=10)
    reason: str = ""


class MainPoint(BaseModel):
    s: float = Field(ge=0)  # where in the source the point is made
    point: str


class Face(BaseModel):
    """Largest face seen at time `t`; positions are fractions of the frame (0..1)."""

    t: float = Field(ge=0)
    cx: float = Field(ge=0, le=1)
    cy: float = Field(ge=0, le=1)
    size: float = Field(gt=0, le=1)  # face height / frame height


class MediaIndex(BaseModel):
    source_id: str
    duration_s: float = Field(gt=0)
    words: list[Word] = Field(default_factory=list)
    silences: list[Span] = Field(default_factory=list)
    fillers: list[Filler] = Field(default_factory=list)
    shots: list[Shot] = Field(default_factory=list)
    faces: list[Face] = Field(default_factory=list)
    highlights: list[Segment] = Field(default_factory=list)
    main_points: list[MainPoint] = Field(default_factory=list)