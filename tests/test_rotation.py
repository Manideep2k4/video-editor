## WHY: Rotated portrait phone footage must use display dimensions, not coded width/height
## WHAT: Unit tests for media_probe + real rotate-90 fixture rendered by the agent CLI
## RAISES: assertion failures identify broken rotation handling
## CHANGE HERE: Rotation sources (side_data/tags), call sites and portrait expectations
import json
import subprocess

import pytest
from conftest import needs_ffmpeg

from editor.agent.__main__ import _dimensions
from editor.agent.__main__ import main as agent_main
from editor.index.__main__ import main as index_main
from editor.index.face_detect.frames import scaled_size
from editor.media_probe import probe_display_size, stream_display_size, stream_rotation
from editor.preview.inspect import probe_media


@pytest.mark.parametrize(
    "stream,expected_wh,expected_rot",
    [
        ({"width": 320, "height": 180}, (320, 180), 0),
        ({"width": 320, "height": 180, "side_data_list": [{"rotation": 90}]}, (180, 320), 90),
        ({"width": 320, "height": 180, "side_data_list": [{"rotation": -90}]}, (180, 320), 270),
        ({"width": 320, "height": 180, "side_data_list": [{"rotation": 270}]}, (180, 320), 270),
        ({"width": 320, "height": 180, "side_data_list": [{"rotation": 180}]}, (320, 180), 180),
        ({"width": 320, "height": 180, "tags": {"rotate": "90"}}, (180, 320), 90),
        (
            {
                "width": 320, "height": 180,
                "side_data_list": [{"rotation": 0}],
                "tags": {"rotate": "90"},
            },
            (320, 180),
            0,
        ),
        ({"width": 320, "height": 180, "tags": {"rotate": "not-a-number"}}, (320, 180), 0),
    ],
)
def test_stream_display_size_handles_rotation_sources(stream, expected_wh, expected_rot):
    assert stream_display_size(stream) == (*expected_wh, expected_rot)
    assert stream_rotation(stream) == expected_rot


def test_probe_display_size_uses_side_data_and_tags(monkeypatch):
    payload = {
        "streams": [
            {
                "width": 1080,
                "height": 1920,
                "tags": {"rotate": "90"},
                "side_data_list": [{"rotation": -90}],
            }
        ]
    }
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr("editor.media_probe.subprocess.run", fake_run)
    dw, dh, rot = probe_display_size("clip.mp4")
    assert (dw, dh) == (1920, 1080)  # -90 side_data wins over legacy rotate=90 tag
    assert rot == 270
    joined = " ".join(seen["cmd"])
    assert "side_data" in joined and "tags" in joined


def test_probe_display_size_failure_returns_nones(monkeypatch):
    monkeypatch.setattr(
        "editor.media_probe.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom"),
    )
    assert probe_display_size("missing.mp4") == (None, None, 0)


def test_probe_media_swaps_dimensions_for_rotation(monkeypatch):
    payload = (
        '{"format":{"duration":"4.0"},"streams":['
        '{"codec_type":"video","width":320,"height":180,"nb_frames":"100",'
        '"side_data_list":[{"rotation":-90}]},'
        '{"codec_type":"audio"}]}'
    )
    monkeypatch.setattr(
        "editor.preview.inspect._run",
        lambda args: subprocess.CompletedProcess(args, 0, stdout=payload, stderr=""),
    )
    info = probe_media("rot.mp4")
    assert (info["width"], info["height"]) == (180, 320)


@pytest.fixture(scope="module")
def rotated_fixture(tmp_path_factory):
    """320x180 coded landscape MP4 with display_rotation 90 (display 180x320 portrait)."""
    d = tmp_path_factory.mktemp("rot90_fixture")
    base = d / "rotate_base.mp4"
    rot = d / "portrait_rotate90.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=6",
            "-f", "lavfi", "-i",
            "sine=frequency=440:duration=6,volume=0:enable='between(t,2,3.5)'",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-t", "6", str(base),
        ],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-display_rotation:v:0", "90",
         "-i", str(base), "-c", "copy", str(rot)],
        check=True, capture_output=True,
    )
    return rot


@needs_ffmpeg
def test_scaled_size_and_cli_dimensions_use_display_orientation(rotated_fixture):
    assert scaled_size(str(rotated_fixture), width=90) == (90, 160)
    assert _dimensions(str(rotated_fixture)) == (180, 320)


@needs_ffmpeg
def test_space_probe_size_is_rotation_aware(rotated_fixture, monkeypatch):
    from test_space_limits import _import_space_app

    app = _import_space_app(monkeypatch)
    assert app._probe_size(str(rotated_fixture)) == (180, 320)


@needs_ffmpeg
def test_rotated_portrait_no_aspect_request_renders_portrait(rotated_fixture, tmp_path, capsys):
    idx = tmp_path / "rot.index.json"
    # No --vad here so this also runs in .[dev]-only environments (no faster-whisper).
    assert index_main([str(rotated_fixture), "--no-cache", "-o", str(idx)]) == 0
    out = tmp_path / "no_aspect_request.mp4"
    rc = agent_main([
        "cut the pauses and add captions",
        "--index", str(idx),
        "--video", str(rotated_fixture),
        "--render", str(out),
        "--quality", "fast",
        "--no-verify-preview",
    ])
    assert rc == 0
    capsys.readouterr()

    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,pix_fmt", "-of", "json", str(out)],
        check=True, capture_output=True, text=True,
    ).stdout)["streams"][0]
    assert (info["width"], info["height"]) == (180, 320), info
    assert info["pix_fmt"] == "yuv420p"

    # EDL aspect itself is portrait too (checked without --render).
    rc = agent_main([
        "cut the pauses and add captions",
        "--index", str(idx),
        "--video", str(rotated_fixture),
        "--no-verify-preview",
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "aspect 9:16" in stdout


@needs_ffmpeg
def test_rotated_portrait_9_16_reel_crop_renders_without_error(rotated_fixture, tmp_path, capsys):
    idx = tmp_path / "rot.index.json"
    assert index_main([str(rotated_fixture), "--no-cache", "-o", str(idx)]) == 0
    out = tmp_path / "reel_9_16.mp4"
    rc = agent_main([
        "make it vertical",
        "--index", str(idx),
        "--video", str(rotated_fixture),
        "--render", str(out),
        "--quality", "fast",
        "--no-verify-preview",
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "aspect 9:16" in stdout

    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,pix_fmt", "-of", "json", str(out)],
        check=True, capture_output=True, text=True,
    ).stdout)["streams"][0]
    assert info["height"] > info["width"], info
    assert info["pix_fmt"] == "yuv420p"
