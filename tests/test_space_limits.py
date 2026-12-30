## WHY: Pin Space input limits and friendly errors without importing real Gradio/network
## WHAT: Unit tests for space/limits.py and monkeypatched analyse/render flow in space/app.py
## RAISES: assertion failures on contract regressions

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))

import limits


def test_validate_instruction_and_key():
    assert limits.validate_instruction("  cut silences  ") == "cut silences"
    with pytest.raises(ValueError, match="instruction"):
        limits.validate_instruction("   ")
    assert limits.validate_api_key(" gsk_test ") == "gsk_test"
    with pytest.raises(ValueError, match="Groq API key"):
        limits.validate_api_key("")


def test_validate_video_path_rejects_missing_and_bad_ext(tmp_path):
    with pytest.raises(ValueError, match="Upload a video"):
        limits.validate_video_path(None)
    bad = tmp_path / "notes.txt"
    bad.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        limits.validate_video_path(str(bad))


def test_validate_video_path_rejects_large_file(tmp_path, monkeypatch):
    vid = tmp_path / "big.mp4"
    vid.write_bytes(b"x")
    monkeypatch.setattr(os.path, "getsize", lambda p: (limits.MAX_MB + 1) * 1024 * 1024)
    with pytest.raises(ValueError, match="too large"):
        limits.validate_video_path(str(vid))


def test_validate_duration_uses_ffprobe_runner(tmp_path):
    vid = tmp_path / "ok.mp4"
    vid.write_bytes(b"x")

    def ok_runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout='{"format":{"duration":"12.5"}}', stderr="")

    assert limits.validate_duration(str(vid), runner=ok_runner) == 12.5

    def long_runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout='{"format":{"duration":"61.0"}}', stderr="")

    with pytest.raises(ValueError, match="too long"):
        limits.validate_duration(str(vid), runner=long_runner)


def test_validate_duration_rejects_unreadable(tmp_path):
    vid = tmp_path / "ok.mp4"
    vid.write_bytes(b"x")

    def bad_runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="bad")

    with pytest.raises(ValueError, match="Could not read"):
        limits.validate_duration(str(vid), runner=bad_runner)


def test_friendly_error_redacts_key_and_maps_common_cases():
    key = "gsk_secret_123"
    msg = limits.friendly_error(RuntimeError(f"401 Unauthorized key={key}"), api_key=key)
    assert msg == "Invalid Groq API key. Check the key and try again."
    assert key not in msg

    msg429 = limits.friendly_error(RuntimeError("429 rate limit"), api_key=key)
    assert "minute" in msg429.lower()

    msgff = limits.friendly_error(RuntimeError("ffmpeg failed: exit 1"), api_key=key)
    assert "video processing failed" in msgff.lower()
    assert key not in msgff


def _import_space_app(monkeypatch):
    # Minimal gradio stub so app.py can be imported without the real dependency.
    gr = types.ModuleType("gradio")

    class Error(Exception):
        pass

    class _Comp:
        def __init__(self, *a, **k):
            pass

        def click(self, *a, **k):
            return None

    class _Blocks:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def queue(self, **k):
            return self

        def launch(self, **k):
            return None

    gr.Error = Error
    gr.Blocks = _Blocks
    gr.Markdown = _Comp
    gr.Video = _Comp
    gr.Textbox = _Comp
    gr.CheckboxGroup = _Comp
    gr.Dropdown = _Comp
    gr.Button = _Comp
    gr.File = _Comp
    gr.Row = _Blocks
    gr.Column = _Blocks
    gr.State = lambda value=None: value
    gr.update = lambda **k: k
    monkeypatch.setitem(sys.modules, "gradio", gr)
    for name in list(sys.modules):
        if name == "app" or name.startswith("space."):
            sys.modules.pop(name, None)
    import app as space_app  # type: ignore

    return space_app


def test_analyse_and_render_flow_monkeypatched(tmp_path, monkeypatch):
    app = _import_space_app(monkeypatch)
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"fake")

    monkeypatch.setattr(app, "validate_upload", lambda v, i, k: (str(video), i.strip(), k.strip(), 5.0))

    from editor.edl import Patch, SetGrade
    from editor.index import MediaIndex
    from editor.index.schema import Span

    def fake_build_index(source_id, path, transcriber, use_vad=False, jobs=1):
        return MediaIndex(source_id=source_id, duration_s=10.0, silences=[Span(s=1.0, e=2.0)], has_audio=True)

    monkeypatch.setattr(app, "build_index", fake_build_index)
    monkeypatch.setattr(app, "_make_transcriber", lambda langs: object())
    monkeypatch.setattr(app, "_make_planner", lambda key: object())

    class FakeResult:
        planner = "fake"
        clarification = None
        steps: ClassVar = [types.SimpleNamespace(tool="grade", params={"look": "warm"}, status="applied", note="grade: warm", patch=Patch(ops=[SetGrade(look="warm")]))]

    monkeypatch.setattr(app, "run_agent", lambda *a, **k: FakeResult())

    state, steps_update, msg, render_update = app.analyse(str(video), "make it warm", "gsk_test", ["en"], "balanced")
    assert state["items"]
    assert steps_update["visible"] is True
    assert len(steps_update["choices"]) == 1
    assert "Estimated time saved" in msg
    assert render_update["visible"] is True

    def fake_run(cmd, **kw):
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout="320,180\n", stderr="")
        out = Path(cmd[-1])
        out.write_bytes(b"mp4")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    selected_ids = [state["items"][0]["id"]]
    out_video, out_srt, out_plan, new_state = app.render_selected(state, selected_ids, "balanced")
    assert Path(out_video).is_file()
    assert Path(out_srt).is_file()
    plan = json.loads(Path(out_plan).read_text(encoding="utf-8"))
    assert plan["selected_ids"] == selected_ids
    assert "workdir" in new_state
    app._cleanup_state_dir(new_state)
    assert not Path(new_state["workdir"]).exists()
