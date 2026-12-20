## WHY: Keep proxy metadata separate from the EDL
## WHAT: Defines PreviewResult fields such as volume and scan spans
## RAISES: pydantic validation errors on malformed metadata
## CHANGE HERE: Add only defaulted fields for old reports
"""Metadata returned by a cheap proxy render."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PreviewResult(BaseModel):
    path: str
    duration_s: float = Field(ge=0)
    width: int = 0
    height: int = 0
    frames: int = 0
    has_audio: bool = True
    frozen_spans: list[list[float]] = Field(default_factory=list)
    black_spans: list[list[float]] = Field(default_factory=list)
    mean_volume_db: float | None = None
