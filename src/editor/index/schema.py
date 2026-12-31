## WHY: Keep the MediaIndex JSON shape stable for old files
## WHAT: Defines Word (with agree, lang), FaceTrack, highlights and MediaIndex
## RAISES: pydantic validation errors on malformed index data
## CHANGE HERE: Add only defaulted fields so old JSON keeps loading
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
    agree: bool | None = None  # optional second-model agreement; old indexes load without it
    lang: str | None = None  # ISO code of the language used for this word's chunk


class Filler(Span):
    type: str
    kind: str = "hesitation"  # "hesitation" or "marker"; default keeps old index JSON loading


class AudioClass(Span):
    """A time span labelled speech / music / noise by the audio classifier."""

    label: str
    conf: float = Field(default=0.0, ge=0, le=1)


class LangSpan(Span):
    """A time span labelled with a routed ASR language and engine."""

    lang: str
    conf: float = Field(default=0.0, ge=0, le=1)
    engine: str  # "indic-ctc" | "indic-rnnt" | "whisper"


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


class FaceTrack(BaseModel):
    """One subject followed across sampled frames; positions are frame fractions."""

    id: int = Field(gt=0)
    s: float = Field(ge=0)
    e: float = Field(gt=0)
    cx: float = Field(ge=0, le=1)
    cy: float = Field(ge=0, le=1)
    size: float = Field(gt=0, le=1)
    samples: int = Field(gt=0)
    points: list[Face] = Field(default_factory=list)


class MediaIndex(BaseModel):
    source_id: str
    duration_s: float = Field(gt=0)
    words: list[Word] = Field(default_factory=list)
    silences: list[Span] = Field(default_factory=list)
    audio_classes: list[AudioClass] = Field(default_factory=list)  # empty when classifier off
    fillers: list[Filler] = Field(default_factory=list)
    faces: list[Face] = Field(default_factory=list)
    face_tracks: list[FaceTrack] = Field(default_factory=list)
    highlights: list[Segment] = Field(default_factory=list)
    main_points: list[MainPoint] = Field(default_factory=list)
    lang_segments: list[LangSpan] = Field(default_factory=list)

    def face_samples(self, start: float, end: float) -> list[Face]:
        """Face samples inside a source range, preferring tracked points.

        Old index files have no `face_tracks`, so this falls back to the flat
        `faces` list and then to every sample (the previous crop behaviour).
        """
        points = [
            point
            for track in self.face_tracks
            for point in track.points
            if start <= point.t < end
        ]
        if not points and self.face_tracks:
            points = [point for track in self.face_tracks for point in track.points]
        if not points:
            points = [f for f in self.faces if start <= f.t < end]
        return points or self.faces