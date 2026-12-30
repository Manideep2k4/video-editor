## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Word timing cleanup: silence clamping, overlap trimming, build-only use
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import pytest

from editor.index.pipeline import build_index, tidy_word_times
from editor.index.schema import MediaIndex, Span, Word


def test_tidy_word_times_clamps_a_word_at_a_silence_inside_it():
    words = [Word(w="a", s=1.0, e=2.0), Word(w="b", s=3.0, e=3.5)]
    out, clamped, trimmed = tidy_word_times(words, [Span(s=1.5, e=2.5)])
    assert [(w.w, w.s, w.e) for w in out] == [("a", 1.0, 1.5), ("b", 3.0, 3.5)]
    assert (clamped, trimmed) == (1, 0)


def test_tidy_word_times_keeps_a_word_if_under_0_1s_would_remain():
    words = [Word(w="a", s=1.45, e=1.55)]
    out, clamped, trimmed = tidy_word_times(words, [Span(s=1.5, e=2.5)])
    assert [(w.s, w.e) for w in out] == [(1.45, 1.55)]
    assert (clamped, trimmed) == (0, 0)


def test_tidy_word_times_trims_overlaps_and_drops_tiny_words():
    words = [
        Word(w="a", s=1.0, e=1.5),
        Word(w="b", s=1.4, e=1.8),
        Word(w="c", s=1.41, e=1.6),
        Word(w="d", s=2.0, e=2.3),
    ]
    out, clamped, trimmed = tidy_word_times(words, [])
    assert [(w.w, w.s, w.e) for w in out] == [
        ("a", 1.0, 1.4), ("c", 1.41, 1.6), ("d", 2.0, 2.3)
    ]
    assert (clamped, trimmed) == (0, 2)


def test_old_index_json_is_not_rewritten_on_load():
    data = (
        '{"source_id":"v1","duration_s":10.0,"words":['
        '{"w":"a","s":1.0,"e":2.0},{"w":"b","s":1.5,"e":2.5}],'
        '"silences":[{"s":1.6,"e":2.2}]}'
    )
    idx = MediaIndex.model_validate_json(data)
    assert [(w.s, w.e) for w in idx.words] == [(1.0, 2.0), (1.5, 2.5)]


def test_build_index_applies_timing_cleanup(capsys, monkeypatch):
    from editor.index import pipeline

    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 10.0)
    monkeypatch.setattr(pipeline, "detect_silences", lambda *a, **kw: [Span(s=2.0, e=3.0)])

    class FakeTranscriber:
        def transcribe(self, path):
            return [Word(w="a", s=1.0, e=2.5), Word(w="b", s=1.8, e=2.8)]

    idx = build_index("v1", "v.mp4", FakeTranscriber())
    assert [(w.w, w.s, w.e) for w in idx.words] == [
        ("a", 1.0, 1.8), ("b", 1.8, 2.0)
    ]
    assert "clamped 2 at silences, trimmed 1 overlaps" in capsys.readouterr().err


def _fake_probe_runner(ffprobe_payload, ffprobe_rc=0, ffmpeg_stderr="", calls=None):
    import json
    import subprocess

    def run(cmd, **kw):
        if calls is not None:
            calls.append(cmd)
        if str(cmd[0]).startswith("ffprobe"):
            out = ffprobe_payload if isinstance(ffprobe_payload, str) else json.dumps(ffprobe_payload)
            return subprocess.CompletedProcess(cmd, ffprobe_rc, stdout=out, stderr="bad input")
        assert str(cmd[0]).startswith("ffmpeg")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=ffmpeg_stderr)

    return run


def test_probe_duration_prefers_format_duration(monkeypatch):
    from editor.index import pipeline

    calls = []
    payload = {"format": {"duration": "42.5"}, "streams": [{"duration": "99.0"}]}
    monkeypatch.setattr(pipeline.subprocess, "run", _fake_probe_runner(payload, calls=calls))
    assert pipeline.probe_duration("v.mp4") == 42.5
    assert len(calls) == 1  # no ffmpeg decode needed


def test_probe_duration_falls_back_to_longest_stream(monkeypatch):
    from editor.index import pipeline

    calls = []
    payload = {
        "format": {"duration": "N/A"},
        "streams": [{"duration": "3.5"}, {"duration": "12.75"}, {"duration": "N/A"}],
    }
    monkeypatch.setattr(pipeline.subprocess, "run", _fake_probe_runner(payload, calls=calls))
    assert pipeline.probe_duration("v.mp4") == 12.75
    assert len(calls) == 1  # found in streams, no ffmpeg decode needed


def test_probe_duration_falls_back_to_ffmpeg_decode_time(monkeypatch):
    from editor.index import pipeline

    calls = []
    stderr = (
        "frame=  100 fps=25 q=0.0 size=N/A time=00:00:04.00 bitrate=N/A\n"
        "frame= 2500 fps=25 q=0.0 Lsize=N/A time=00:01:23.45 bitrate=N/A speed=25x\n"
    )
    payload = {"format": {}, "streams": [{"duration": "N/A"}]}
    monkeypatch.setattr(
        pipeline.subprocess, "run", _fake_probe_runner(payload, ffprobe_rc=1, ffmpeg_stderr=stderr, calls=calls)
    )
    assert pipeline.probe_duration("v.mp4") == pytest.approx(83.45)
    assert len(calls) == 2  # ffprobe then ffmpeg -f null decode


def test_probe_duration_all_fail_raises_friendly_error_and_cli_one_line(monkeypatch, tmp_path, capsys):
    from editor.cli_errors import FriendlyCliError
    from editor.index import pipeline
    from editor.index.__main__ import main as index_main

    monkeypatch.setattr(
        pipeline.subprocess, "run", _fake_probe_runner("", ffprobe_rc=1, ffmpeg_stderr="moov atom not found")
    )
    with pytest.raises(FriendlyCliError) as ei:
        pipeline.probe_duration("broken.mp4")
    assert "\n" not in str(ei.value)
    assert "cannot read duration" in str(ei.value)

    # End-to-end index CLI with an unreadable file: exit 2, single 'error: ...' line.
    assert index_main([str(tmp_path / "nope.mp4"), "--no-cache", "-o", str(tmp_path / "i.json")]) == 2
    captured = capsys.readouterr()
    lines = [ln for ln in captured.err.splitlines() if ln.strip()]
    assert "Traceback" not in captured.err
    assert len(lines) == 1 and lines[0].startswith("error: ")
    assert "cannot read duration" in lines[0]
