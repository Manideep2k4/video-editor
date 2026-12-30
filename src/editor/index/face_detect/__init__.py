## WHY: Expose the pluggable face detector extension point
## WHAT: Exports Detection, FaceDetector, HaarDetector, MediaPipeLegacyDetector, MediaPipeTasksDetector, VideoFrame, build_detector, build_tracks and iter_video_frames
## RAISES: re-export errors follow the imported modules
## CHANGE HERE: Add a new backend here after implementing the FaceDetector interface
"""Pluggable face detection and simple subject tracking.

All detectors see the same small RGB frames and return normalized positions.
MediaPipe is optional and never downloads a model at runtime.
"""

from .base import Detection, FaceDetector, VideoFrame
from .detectors import (
    HaarDetector,
    MediaPipeLegacyDetector,
    MediaPipeTasksDetector,
    build_detector,
)
from .frames import iter_video_frames
from .tracking import build_tracks

__all__ = [
    "Detection",
    "FaceDetector",
    "HaarDetector",
    "MediaPipeLegacyDetector",
    "MediaPipeTasksDetector",
    "VideoFrame",
    "build_detector",
    "build_tracks",
    "iter_video_frames",
]
