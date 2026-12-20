## WHY: Store face positions and tracks for face-aware crops
## WHAT: analyze_faces samples/detects/tracks; detect_faces is the old flat-list wrapper
## RAISES: detector/frame errors from the selected backend
## CHANGE HERE: Analysis defaults or the backward-compatible wrapper
"""Face positions and tracks over time, so a vertical crop can follow a speaker.

The default detector is OpenCV's bundled Haar cascade: free, offline, nothing to
download. MediaPipe is optional (`pip install -e ".[face-mediapipe]"`); the
Tasks API needs a local `blaze_face_short_range.tflite` passed as `--face-model`.

Detections are joined into tracks with a small nearest-neighbour matcher. The
crop itself is still one static window per clip; moving the crop within a clip
is intentionally left for a later milestone.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

from .face_detect import VideoFrame, build_detector, build_tracks, iter_video_frames
from .schema import Face, FaceTrack


class FaceAnalysis(BaseModel):
    """Everything the index stores about faces in one source."""

    faces: list[Face]
    face_tracks: list[FaceTrack]
    detector: str
    sampled_frames: int


def analyze_faces(
    path: str | Path,
    *,
    detector: str = "haar",
    model_path: str | Path | None = None,
    min_confidence: float = 0.5,
    fps: float = 2.0,
    width: int = 640,
    max_gap_s: float = 1.25,
    max_step: float = 0.25,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    detector_instance=None,
) -> FaceAnalysis:
    """Sample frames, detect faces and group them into subject tracks."""
    face_detector = detector_instance or build_detector(
        detector, model_path=model_path, min_confidence=min_confidence
    )
    frames = iter_video_frames(
        path, fps=fps, width=width, ffmpeg=ffmpeg, ffprobe=ffprobe
    )
    sampled = 0

    def counted() -> Iterable[VideoFrame]:
        nonlocal sampled
        for frame in frames:
            sampled += 1
            yield frame

    detections = list(face_detector.detect(counted()))
    faces = [d.to_face() for d in detections]
    tracks = build_tracks(detections, fps=fps, max_gap_s=max_gap_s, max_step=max_step)
    return FaceAnalysis(
        faces=faces,
        face_tracks=tracks,
        detector=getattr(face_detector, "name", detector),
        sampled_frames=sampled,
    )


def detect_faces(
    path: str | Path,
    **kwargs,
) -> list[Face]:
    """Backward-compatible entry point: just the flat face sample list."""
    return analyze_faces(path, **kwargs).faces
