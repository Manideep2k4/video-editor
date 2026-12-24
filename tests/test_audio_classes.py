## WHY: Guard the audio-classifier index field and the music keep rule
## WHAT: Fake classifiers test index building, CLI wiring and cut_silence protection
## RAISES: assertion failures identify broken music protection or old-index compatibility
import sys
import types

import pytest

from editor.edl import DeleteRange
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
    idx2 = MediaIndex(source_id="v1", duration_s=10.0)
    patch = run_tool("cut_silence", {}, ToolContext(edl=None, indexes={"v1": idx2}))
    assert patch.ops == []


def test_cut_silence_never_deletes_music(edl):
    idx = MediaIndex(
        source_id="v1",
        duration_s=10.0,
        silences=[Span(s=0.0, e=10.0)],
        audio_classes=[AudioClass(s=3.0, e=7.0, label="music")],
    )
    patch = run_tool("cut_silence", {"min_gap_s": 0.6, "keep_s": 0.15},
                     ToolContext(edl=edl, indexes={"v1": idx}))
    ranges = [(o.start, o.end) for o in patch.ops if isinstance(o, DeleteRange)]
    assert ranges == [(pytest.approx(0.15), pytest.approx(3.0)),
                      (pytest.approx(7.0), pytest.approx(9.85))]
    assert all(o.end <= 3.0 or o.start >= 7.0 for o in patch.ops)


def test_cut_silence_drops_range_covered_by_music(edl):
    idx = MediaIndex(
        source_id="v1", duration_s=10.0,
        silences=[Span(s=3.0, e=7.0)],
        audio_classes=[AudioClass(s=2.0, e=8.0, label="music")],
    )
    patch = run_tool("cut_silence", {}, ToolContext(edl=edl, indexes={"v1": idx}))
    assert patch.ops == []


def test_build_index_uses_fake_classifier_and_trims_music_from_silences(monkeypatch):
    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 10.0)
    monkeypatch.setattr(pipeline, "detect_silences", lambda path, duration: [Span(s=2.0, e=8.0)])
    calls = []

    def fake_classifier(path):
        calls.append(path)
        return [(0.0, 3.0, "speech"), (3.0, 6.0, "music"), (6.0, 10.0, "noise")]

    idx = build_index("v1", "fake.mp4", audio_classifier=fake_classifier)
    assert calls == ["fake.mp4"]
    assert [(c.s, c.e, c.label) for c in idx.audio_classes] == [
        (0.0, 3.0, "speech"), (3.0, 6.0, "music"), (6.0, 10.0, "noise")
    ]
    assert [(s.s, s.e) for s in idx.silences] == [(2.0, 3.0), (6.0, 8.0)]


def test_cli_audio_classes_flag_wires_classifier(tmp_path, monkeypatch):
    fake = lambda path: [(0.0, 1.0, "music")]
    monkeypatch.setattr(ac, "make_classifier", lambda name, device="cpu": fake)
    seen = {}

    def fake_build(source_id, path, transcriber, *, use_vad=False, audio_classifier=None):
        seen["audio_classifier"] = audio_classifier
        return MediaIndex(source_id=source_id, duration_s=1.0)

    monkeypatch.setattr(index_main, "build_index", fake_build)
    out = tmp_path / "v1.index.json"
    assert index_main.main(["fake.mp4", "--audio-classes", "ast", "--device", "cpu", "-o", str(out)]) == 0
    assert seen["audio_classifier"] is fake
    assert '"audio_classes": []' in out.read_text(encoding="utf-8")


def test_audio_classes_dispatch_uses_research_label_audio(monkeypatch):
    seen = []
    zs = types.ModuleType("zero_shot_audioset")
    zs.DEFAULT_MODEL = "MIT/default"
    zs.SMALL_MODEL = "bookbot/small"
    zs.label_audio = lambda path, model, device="cpu": (seen.append((path, model, device)) or [(0.0, 3.0, "music")])
    head = types.ModuleType("label")
    head.label_audio = lambda path, model, device="cpu": (seen.append((path, model, device)) or [(0.0, 3.0, "speech")])
    monkeypatch.setitem(sys.modules, "zero_shot_audioset", zs)
    monkeypatch.setitem(sys.modules, "label", head)
    assert ac.label_audio("a.mp4", "ast-small", device="cpu") == [(0.0, 3.0, "music")]
    assert seen[-1] == ("a.mp4", "bookbot/small", "cpu")
    assert ac.label_audio("a.mp4", "runs/model.npz", device="cpu") == [(0.0, 3.0, "speech")]
    assert seen[-1] == ("a.mp4", "runs/model.npz", "cpu")
