## WHY: Lock down break_test result classification so the report's labels are trustworthy
## WHAT: Pure unit tests for process classification and silent-bad-output checks
## RAISES: assertion failures identify wrong class boundaries
## CHANGE HERE: Add cases when classification rules change
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("break_test", ROOT / "tools" / "break_test.py")
bt = importlib.util.module_from_spec(_spec)
sys.modules["break_test"] = bt
_spec.loader.exec_module(bt)


def test_classify_process_matrix():
    assert bt.classify_process(0, "ok", "") == "OK"
    assert bt.classify_process(0, "Traceback (most recent call last): ...", "") == "TRACEBACK"
    assert bt.classify_process(1, "", "Traceback (most recent call last):\n...") == "TRACEBACK"
    assert bt.classify_process(2, "", "error: input file not found: x.mp4") == "FRIENDLY_ERROR"
    assert bt.classify_process(2, "", "indic ASR error: missing\nhint line 2") == "FRIENDLY_ERROR"
    assert bt.classify_process(1, "", "ffmpeg failed:\na\nb\nc\n...\ng\nh") == "TRACEBACK"
    assert bt.classify_process(None, "", "", timed_out=True) == "HANG"


def test_check_index_output_flags_zero_and_wrong_duration(tmp_path):
    idx = tmp_path / "i.json"
    missing_cls, _ = bt.check_index_output(idx, 10.0)
    assert missing_cls == "SILENT_BAD_OUTPUT"

    idx.write_text(json.dumps({"duration_s": 0.0}))
    assert bt.check_index_output(idx, 10.0)[0] == "SILENT_BAD_OUTPUT"

    idx.write_text(json.dumps({"duration_s": 4.0}))
    assert bt.check_index_output(idx, 10.0)[0] == "SILENT_BAD_OUTPUT"

    idx.write_text(json.dumps({"duration_s": 9.98}))
    bad, detail = bt.check_index_output(idx, 10.0)
    assert bad is None and "9.98" in detail


def test_check_render_output_flags_missing_and_mismatch(tmp_path, monkeypatch):
    out = tmp_path / "out.mp4"
    stdout = "timeline:      10.0s -> 8.0s, 1 clips, 2 captions, aspect 9:16\n"
    assert bt.check_render_output(out, stdout)[0] == "SILENT_BAD_OUTPUT"

    out.write_bytes(b"not-empty")
    monkeypatch.setattr(bt, "media_duration", lambda p: 0.0)
    monkeypatch.setattr(bt, "has_video_stream", lambda p: True)
    assert bt.check_render_output(out, stdout)[0] == "SILENT_BAD_OUTPUT"

    monkeypatch.setattr(bt, "media_duration", lambda p: 3.0)
    assert bt.check_render_output(out, stdout)[0] == "SILENT_BAD_OUTPUT"

    monkeypatch.setattr(bt, "media_duration", lambda p: 8.05)
    monkeypatch.setattr(bt, "has_video_stream", lambda p: False)
    assert bt.check_render_output(out, stdout)[0] == "SILENT_BAD_OUTPUT"

    monkeypatch.setattr(bt, "has_video_stream", lambda p: True)
    bad, detail = bt.check_render_output(out, stdout)
    assert bad is None and "aspect 9:16" in detail


@pytest.mark.parametrize("raw,expected", [("a\nb  c", "a b c"), ("x|y", "x/y")])
def test_one_line_escapes_table_pipes(raw, expected):
    assert bt.one_line(raw) == expected
