## WHY: Offer a free offline default plus optional MediaPipe backends
## WHAT: Implements Haar and MediaPipe detectors behind FaceDetector
## RAISES: ImportError/file errors when MediaPipe or its local model is missing
## CHANGE HERE: Detector construction and result normalization
"""Haar (default, offline) and optional MediaPipe face detectors."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .base import Detection, FaceDetector, VideoFrame

CASCADE = "haarcascade_frontalface_alt2.xml"


def _largest(rgb, boxes) -> Detection | None:
    """Pick the largest box; detection scores are not comparable across backends."""
    if len(boxes) == 0:
        return None
    h, w = rgb.shape[:2]
    best = max(boxes, key=lambda r: float(r[2]) * float(r[3]))
    x, y, bw, bh = (float(v) for v in best[:4])
    return Detection(
        t=0.0,
        cx=min(1.0, max(0.0, (x + bw / 2) / w)),
        cy=min(1.0, max(0.0, (y + bh / 2) / h)),
        size=min(1.0, bh / h),
    )


class HaarDetector:
    """OpenCV's bundled cascade. No model download and no external service."""

    name = "haar"

    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5) -> None:
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors

    def detect(self, frames: Iterable[VideoFrame]) -> Iterable[Detection]:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError('OpenCV is not installed: pip install -e ".[vision]"') from exc
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError(
                "this OpenCV build has no face detector (OpenCV 5 removed it). Fix: "
                'pip uninstall -y opencv-python-headless && pip install "opencv-python-headless<5"'
            )
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + CASCADE)
        if cascade.empty():
            raise RuntimeError("OpenCV's face model was not found; reinstall opencv-python-headless")

        for frame in frames:
            gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
            gray = cv2.equalizeHist(gray)
            h, w = gray.shape
            boxes = cascade.detectMultiScale(
                gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=(int(w * 0.06), int(w * 0.06)),
            )
            found = _largest(frame.rgb, boxes)
            if found is not None:
                yield Detection(t=frame.t, cx=found.cx, cy=found.cy, size=found.size)


class MediaPipeTasksDetector:
    """MediaPipe Tasks API. Needs a local .tflite file; nothing is downloaded."""

    name = "mediapipe"

    def __init__(self, model_path: str | Path, min_confidence: float = 0.5) -> None:
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise RuntimeError(
                f"MediaPipe face model not found: {path}. Download "
                "blaze_face_short_range.tflite and pass --face-model <path>."
            )
        self.model_path = str(path.resolve())
        self.min_confidence = min_confidence

    def detect(self, frames: Iterable[VideoFrame]) -> Iterable[Detection]:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                'MediaPipe is not installed: pip install -e ".[face-mediapipe]"'
            ) from exc
        vision = getattr(getattr(mp, "tasks", None), "vision", None)
        if vision is None or not hasattr(vision, "FaceDetector"):
            raise RuntimeError("upgrade MediaPipe: tasks.vision.FaceDetector is unavailable")
        base_options = mp.tasks.BaseOptions(model_asset_path=self.model_path)
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=self.min_confidence,
        )
        with vision.FaceDetector.create_from_options(options) as detector:
            for frame in frames:
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.rgb)
                result = detector.detect(image)
                boxes = []
                scores = []
                for detection in getattr(result, "detections", []) or []:
                    box = detection.bounding_box
                    ox = getattr(box, "origin_x", getattr(box, "originX", 0))
                    oy = getattr(box, "origin_y", getattr(box, "originY", 0))
                    bw = getattr(box, "width", 0)
                    bh = getattr(box, "height", 0)
                    boxes.append((ox, oy, bw, bh))
                    cats = getattr(detection, "categories", []) or []
                    scores.append(float(getattr(cats[0], "score", 1.0)) if cats else 1.0)
                found = _largest(frame.rgb, boxes)
                if found is not None:
                    index = boxes.index(max(boxes, key=lambda r: float(r[2]) * float(r[3])))
                    yield Detection(
                        t=frame.t, cx=found.cx, cy=found.cy, size=found.size,
                        score=scores[index],
                    )


class MediaPipeLegacyDetector:
    """Legacy MediaPipe solutions API; its graph files ship with the wheel."""

    name = "mediapipe-legacy"

    def __init__(self, min_confidence: float = 0.5, model_selection: int = 0) -> None:
        self.min_confidence = min_confidence
        self.model_selection = model_selection

    def detect(self, frames: Iterable[VideoFrame]) -> Iterable[Detection]:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                'MediaPipe is not installed: pip install -e ".[face-mediapipe]"'
            ) from exc
        solutions = getattr(mp, "solutions", None)
        factory = getattr(getattr(solutions, "face_detection", None), "FaceDetection", None)
        if factory is None:
            raise RuntimeError(
                "this MediaPipe build has no legacy FaceDetection; pass --face-model <path>"
            )
        detector = factory(
            min_detection_confidence=self.min_confidence,
            model_selection=self.model_selection,
        )
        try:
            for frame in frames:
                result = detector.process(frame.rgb)
                found = []
                for detection in getattr(result, "detections", []) or []:
                    rel = detection.location_data.relative_bounding_box
                    score = float(getattr(detection, "score", [1.0])[0])
                    found.append(
                        (
                            rel.xmin + rel.width / 2,
                            rel.ymin + rel.height / 2,
                            rel.height,
                            score,
                        )
                    )
                if found:
                    cx, cy, size, score = max(found, key=lambda f: f[2])
                    yield Detection(t=frame.t, cx=cx, cy=cy, size=size, score=score)
        finally:
            close = getattr(detector, "close", None)
            if close is not None:
                close()


def build_detector(
    name: str = "haar",
    *,
    model_path: str | Path | None = None,
    min_confidence: float = 0.5,
) -> FaceDetector:
    """Build a detector. Missing optional packages fail with an install hint."""
    key = name.lower()
    if key == "haar":
        return HaarDetector()
    if key != "mediapipe":
        raise ValueError(f"unknown face detector: {name} (use haar or mediapipe)")

    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            'MediaPipe is not installed: pip install -e ".[face-mediapipe]"'
        ) from exc

    if model_path is not None:
        vision = getattr(getattr(mp, "tasks", None), "vision", None)
        if vision is None or not hasattr(vision, "FaceDetector"):
            raise RuntimeError("upgrade MediaPipe: tasks.vision.FaceDetector is unavailable")
        return MediaPipeTasksDetector(model_path, min_confidence)

    solutions = getattr(mp, "solutions", None)
    if getattr(getattr(solutions, "face_detection", None), "FaceDetection", None) is not None:
        return MediaPipeLegacyDetector(min_confidence)
    raise RuntimeError(
        "MediaPipe Tasks needs a local model: download blaze_face_short_range.tflite "
        "and pass --face-model <path>"
    )
