## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Tracking, fake detector, old-index fallback and MediaPipe parsing
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import sys
import types
from typing import ClassVar

import pytest

from editor.index import Face, FaceTrack, MediaIndex
from editor.index.face_detect import Detection, VideoFrame, build_detector, build_tracks
from editor.index.face_detect.detectors import MediaPipeTasksDetector
from editor.index.faces import analyze_faces


def test_build_tracks_joins_nearby_samples_and_starts_a_new_track_on_a_jump():
    detections = [
        Detection(t=0.0, cx=0.20, cy=0.5, size=0.2),
        Detection(t=0.5, cx=0.21, cy=0.5, size=0.2),
        Detection(t=2.0, cx=0.80, cy=0.5, size=0.2),
        Detection(t=2.5, cx=0.81, cy=0.5, size=0.2),
    ]
    tracks = build_tracks(detections, fps=2.0, max_gap_s=0.75, max_step=0.25)
    assert len(tracks) == 2
    assert [(t.id, t.samples, round(t.cx, 3)) for t in tracks] == [(1, 2, 0.205), (2, 2, 0.805)]
    assert tracks[0].e == pytest.approx(1.0)
    assert len(tracks[1].points) == 2


class FakeDetector:
    name = "fake"

    def __init__(self):
        self.seen = 0

    def detect(self, frames):
        for frame in frames:
            self.seen += 1
            if frame.t == 0.5:  # one missed detection must not break the track
                continue
            yield Detection(t=frame.t, cx=0.3, cy=0.4, size=0.15)


def test_analyze_faces_with_an_injected_fake_detector(monkeypatch):
    frames = [VideoFrame(t=t, rgb=None) for t in (0.0, 0.5, 1.0)]
    monkeypatch.setattr("editor.index.faces.iter_video_frames", lambda *a, **kw: iter(frames))
    fake = FakeDetector()

    result = analyze_faces("fake.mp4", fps=2.0, detector_instance=fake)
    assert fake.seen == 3
    assert result.detector == "fake"
    assert result.sampled_frames == 3
    assert [f.t for f in result.faces] == [0.0, 1.0]
    assert len(result.face_tracks) == 1
    assert result.face_tracks[0].samples == 2


def test_face_samples_prefer_tracks_and_fall_back_for_old_indexes():
    tracks = [
        FaceTrack(
            id=1, s=0, e=2, cx=0.3, cy=0.4, size=0.15, samples=2,
            points=[Face(t=0, cx=0.3, cy=0.4, size=0.15), Face(t=1, cx=0.7, cy=0.4, size=0.15)],
        )
    ]
    old = MediaIndex(
        source_id="v1", duration_s=5, faces=[Face(t=0.5, cx=0.1, cy=0.2, size=0.1)]
    )
    assert [f.cx for f in old.face_samples(0, 2)] == [0.1]
    tracked = old.model_copy(update={"face_tracks": tracks})
    assert [f.cx for f in tracked.face_samples(0, 0.5)] == [0.3]
    assert len(tracked.face_samples(3, 4)) == 2  # previous behaviour used every sample


def test_crop_uses_tracked_points_from_the_index():
    from editor.edl import Source, apply_patch, new_edl
    from editor.tools import ToolContext, run_tool

    edl = new_edl([Source(id="v1", path="a.mp4", duration_s=10, width=1920, height=1080)])
    index = MediaIndex(
        source_id="v1",
        duration_s=10,
        faces=[Face(t=0, cx=0.5, cy=0.5, size=0.2)],
        face_tracks=[
            FaceTrack(
                id=1, s=0, e=10, cx=0.2, cy=0.5, size=0.2, samples=3,
                points=[Face(t=t, cx=0.2, cy=0.5, size=0.2) for t in (0, 1, 2)],
            )
        ],
    )
    patch = run_tool("set_aspect", {"aspect": "9:16"}, ToolContext(edl=edl, indexes={"v1": index}))
    crop = apply_patch(edl, patch).clips[0].crop
    assert crop is not None and crop.x == pytest.approx(0.2 - crop.w / 2)


def test_mediapipe_without_model_needs_a_local_model_file(monkeypatch):
    monkeypatch.setitem(sys.modules, "mediapipe", types.ModuleType("mediapipe"))
    with pytest.raises(RuntimeError, match="local model"):
        build_detector("mediapipe")
    with pytest.raises(RuntimeError, match="upgrade MediaPipe"):
        build_detector("mediapipe", model_path="model.tflite")


def test_mediapipe_tasks_detector_parses_bounding_boxes(monkeypatch, tmp_path):
    model = tmp_path / "face.tflite"
    model.write_bytes(b"fake")
    mp = types.ModuleType("mediapipe")
    mp.Image = lambda **kw: kw
    mp.ImageFormat = types.SimpleNamespace(SRGB="srgb")

    class FakeBox:
        origin_x = 20
        origin_y = 50
        width = 60
        height = 100

    class FakeDetection:
        bounding_box = FakeBox()
        categories: ClassVar = [types.SimpleNamespace(score=0.91)]

    class FakeMpDetector:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def detect(self, image):
            return types.SimpleNamespace(detections=[FakeDetection()])

    vision = types.SimpleNamespace(
        RunningMode=types.SimpleNamespace(IMAGE="image"),
        FaceDetectorOptions=lambda **kw: kw,
        FaceDetector=types.SimpleNamespace(create_from_options=lambda options: FakeMpDetector()),
    )
    mp.tasks = types.SimpleNamespace(
        BaseOptions=lambda **kw: kw, vision=vision
    )
    monkeypatch.setitem(sys.modules, "mediapipe", mp)

    detector = MediaPipeTasksDetector(str(model))
    rgb = types.SimpleNamespace(shape=(200, 200, 3))
    result = list(detector.detect([VideoFrame(t=1.0, rgb=rgb)]))
    assert detector.name == "mediapipe"
    assert len(result) == 1
    assert result[0].cx == pytest.approx(50 / 200)
    assert result[0].cy == pytest.approx(100 / 200)
    assert result[0].size == pytest.approx(0.5)
    assert result[0].score == pytest.approx(0.91)
