## WHY: Define the face detector extension point
## WHAT: Holds FaceDetector, VideoFrame and Detection
## RAISES: no raises; implementations decide their own failures
## CHANGE HERE: The detector contract only; keep it backend-agnostic
"""The detector contract: frames in, normalized face detections out."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

from ..schema import Face


@dataclass(frozen=True)
class VideoFrame:
    """One sampled RGB frame. `rgb` is a numpy uint8 array shaped (h, w, 3)."""

    t: float
    rgb: Any


@dataclass(frozen=True)
class Detection:
    """One face box, normalized to the frame (0..1)."""

    t: float
    cx: float
    cy: float
    size: float
    score: float = 1.0

    def to_face(self) -> Face:
        return Face(t=self.t, cx=self.cx, cy=self.cy, size=self.size)


class FaceDetector(Protocol):
    """Implementations only need a name and a `detect` generator."""

    name: str

    def detect(self, frames: Iterable[VideoFrame]) -> Iterable[Detection]: ...
