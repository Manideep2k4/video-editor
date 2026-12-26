## WHY: Guard the opt-in audio guard and segment merging on fake data
## WHAT: Tests music-overlap protection, empty/old indexes, merging and skip-on-missing
## RAISES: assertion failures identify broken music protection or old-index compatibility
import builtins
import sys
import types

import pytest

from editor.index import AudioClass, MediaIndex, Span, build_index
from editor.index import __main__ as index_main
from editor.index import audio_classes as ac
from editor.index import pipeline
from editor.tools import ToolContext, run_tool


def test_old_index_without_audio_classes_loads():
    idx = MediaIndex.model_validate_json(
        '{"source_id": "v1", "duration_s": 10.0, "silences": [{"s": 2.0, "e": 6.0}]}'
    )
    assert idx.audio_classes == []
    assert idx.model_dump()["audio_classes"] == []


def test_cut_silence_does_nothing_when_audio_classes_empty(edl):
    idx = MediaIndex(source_id="v1", duration_s=10.0, silences=[Span(s=3.0, e=7.5)])
    patch = run_tool("cut_silence", {"min_gap_s": 0.6, "keep_s": 0.15},
                     ToolContext(edl=edl, indexes={"v1": idx}))
    assert [(o.start, o.end) for o in patch.ops] == [(pytest.approx(3.15), pytest.approx(7.35))]


@pytest.mark.parametrize("conf", [0.0, 0.05, 0.99])
def test_cut_silence_keeps_ranges_overlapping_music(edl, conf):
    idx = MediaIndex(
        source_id="v1", duration_s=10.0,
        silences=[Span(s=0.0, e=10.0), Span(s=20.0, e=25.0)],
        audio_classes=[AudioClass(s=3.0, e=7.0, label="music", conf=conf)],
    )
    patch = run_tool("cut_silence", {"min_gap_s": 0.6, "keep_s": 0.15},
                     ToolContext(edl=edl, indexes={"v1": idx}))
    # The first range overlaps music (any conf) so it is skipped entirely,
    # while the unaffected range is still cut.
    assert [(o.start, o.end) for o in patch.ops] == [(pytest.approx(20.15), pytest.approx(24.85))]


def test_merge_segments_joins_overlapping_and_adjacent_same_label():
    segs = [
        {"start": 0.0, "end": 3.0, "label": "music", "conf": 0.8},
        {"start": 1.5, "end": 4.5, "label": "music", "conf": 0.6},
        {"start": 4.5, "end": 6.0, "label": "speech", "conf": 0.9},
        {"start": 6.0, "end": 7.5, "label": "music", "conf": 0.7},
    ]
    assert ac.merge_segments(segs) == [
        {"start": 0.0, "end": 4.5, "label": "music", "conf": pytest.approx(0.7)},
        {"start": 4.5, "end": 6.0, "label": "speech", "conf": 0.9},
        {"start": 6.0, "end": 7.5, "label": "music", "conf": 0.7},
    ]


def test_classify_audio_warns_and_skips_when_head_missing(tmp_path, capsys, monkeypatch):
    # CI installs only `.[dev]`, so stub the optional audio deps to reach the head-file check.
    for name in ("joblib", "numpy", "sklearn", "torch", "transformers"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setattr(ac, "default_head_path", lambda: tmp_path / "missing.joblib")
    assert ac.classify_audio("fake.mp4") == []
    assert "head file missing" in capsys.readouterr().err


def test_classify_audio_warns_and_skips_when_deps_missing(monkeypatch, capsys):
    real_import = builtins.__import__

    def no_joblib(name, *args, **kwargs):
        if name == "joblib":
            raise ImportError("No module named 'joblib'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_joblib)
    assert ac.classify_audio("fake.mp4") == []
    assert "missing dependency" in capsys.readouterr().err


def test_build_index_uses_fake_classifier_segments_and_trims_music(monkeypatch):
    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 10.0)
    monkeypatch.setattr(pipeline, "detect_silences", lambda path, duration: [Span(s=2.0, e=8.0)])
    calls = []

    def fake_classifier(path):
        calls.append(path)
        return [
            {"start": 0.0, "end": 3.0, "label": "speech", "conf": 0.91},
            {"start": 3.0, "end": 6.0, "label": "music", "conf": 0.97},
            {"start": 6.0, "end": 10.0, "label": "noise", "conf": 0.85},
        ]

    idx = build_index("v1", "fake.mp4", audio_classifier=fake_classifier)
    assert calls == ["fake.mp4"]
    assert [(c.s, c.e, c.label, c.conf) for c in idx.audio_classes] == [
        (0.0, 3.0, "speech", 0.91), (3.0, 6.0, "music", 0.97), (6.0, 10.0, "noise", 0.85)
    ]
    assert [(s.s, s.e) for s in idx.silences] == [(2.0, 3.0), (6.0, 8.0)]


def test_cli_audio_classes_flag_wires_classifier(tmp_path, monkeypatch):
    fake = lambda path: [{"start": 0.0, "end": 1.0, "label": "music", "conf": 0.9}]
    monkeypatch.setattr(ac, "classify_audio", lambda path, head_path=None, device="cpu": fake(path))
    seen = {}

    def fake_build(source_id, path, transcriber, *, use_vad=False, audio_classifier=None, **kwargs):
        seen["audio_classifier"] = audio_classifier
        return MediaIndex(source_id=source_id, duration_s=1.0)

    monkeypatch.setattr(index_main, "build_index", fake_build)
    out = tmp_path / "v1.index.json"
    assert index_main.main(["fake.mp4", "--audio-classes", "--device", "cpu", "-o", str(out)]) == 0
    assert seen["audio_classifier"] is not None
    assert seen["audio_classifier"]("fake.mp4") == fake("fake.mp4")
    assert '"audio_classes": []' in out.read_text(encoding="utf-8")