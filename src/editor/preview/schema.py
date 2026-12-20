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
