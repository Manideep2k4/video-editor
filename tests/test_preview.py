## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Proxy settings, signal parsing, findings and a real frozen clip
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import subprocess

from editor.edl import Caption, Source, new_edl
from editor.preview import PreviewResult, inspect_preview, render_preview
from editor.preview.inspect import probe_media, scan_video

from conftest import needs_ffmpeg


def fake_completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def test_probe_media_parses_ffprobe_json(monkeypatch):
    payload = (
        '{"format":{"duration":"4.0"},"streams":['
        '{"codec_type":"video","width":320,"height":180,"nb_frames":"8"},'
        '{"codec_type":"audio"}]}'
    )
    monkeypatch.setattr("editor.preview.inspect._run", lambda args: fake_completed(stdout=payload))
    assert probe_media("x.mp4") == {
        "duration_s": 4.0,
        "width": 320,
        "height": 180,
        "frames": 8,
        "has_audio": True,
    }


def test_scan_video_parses_freeze_black_and_audio_level(monkeypatch):
    stderr = (
        "freeze_start: 0.5\nfreeze_end: 1.2\n"
        "black_start: 2.0 black_end: 2.8\n"
        "mean_volume: -12.3 dB\n"
    )

    def fake_run(args):
        return fake_completed(stderr=stderr if "-vf" in args or "-af" in args else "")

    monkeypatch.setattr("editor.preview.inspect._run", fake_run)
    info = scan_video("x.mp4", has_audio=True)
    assert info["frozen_spans"] == [[0.5, 1.2]]
    assert info["black_spans"] == [[2.0, 2.8]]
    assert info["mean_volume_db"] == -12.3


def test_inspect_preview_reports_all_proxy_findings():
    edl = new_edl([Source(id="v1", path="v.mp4", duration_s=5.0)])
    edl.captions = [Caption(source_id="v1", start=0.0, end=6.0, text="late")]
    preview = PreviewResult(
        path="p.mp4",
        duration_s=4.5,
        width=180,
        height=102,
        has_audio=False,
        frozen_spans=[[1.0, 3.2]],
        black_spans=[[2.0, 2.7]],
    )
    codes = [f["code"] for f in inspect_preview(edl, "p.mp4", preview=preview)]
    assert {
        "render_duration_mismatch",
        "frozen_preview",
        "black_frame",
        "missing_audio",
        "caption_out_of_range",
    } <= set(codes)
    assert all(f["severity"] == "warn" for f in inspect_preview(edl, "p.mp4", preview=preview))


def test_render_preview_uses_low_res_fast_settings(edl, tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(
        "editor.preview.render.subprocess.run",
        lambda cmd, **kw: commands.append(cmd) or fake_completed(),
    )
    monkeypatch.setattr(
        "editor.preview.render.probe_media",
        lambda path, ffprobe: {"duration_s": 20.0, "width": 202, "height": 360,
                               "frames": 40, "has_audio": True},
    )
    monkeypatch.setattr(
        "editor.preview.render.scan_video",
        lambda path, ffmpeg, has_audio=True, duration_s=None: {
            "frozen_spans": [], "black_spans": [],
            "mean_volume_db": -10.0, "scan_error": None,
        },
    )
    result = render_preview(edl, tmp_path / "p.mp4", fps=2, long_edge=360)
    # build_command probes audio (ffprobe) before invoking ffmpeg.
    render_cmd = next(c for c in commands if c and c[0] != "ffprobe")
    graph = render_cmd[render_cmd.index("-filter_complex") + 1]
    assert "scale=360:202" in graph
    assert "fps=2" in graph
    assert render_cmd[render_cmd.index("-preset") + 1] == "ultrafast"
    assert render_cmd[render_cmd.index("-crf") + 1] == "28"
    assert result.frames == 40


def test_many_clips_tolerate_small_duration_mismatch():
    edl = new_edl([Source(id="v1", path="v.mp4", duration_s=1.0)] * 14)
    preview = PreviewResult(
        path="p.mp4", duration_s=13.57, width=180, height=102, has_audio=True
    )
    codes = [
        f["code"]
        for f in inspect_preview(edl, "p.mp4", preview=preview, preview_fps=2)
    ]
    assert "render_duration_mismatch" not in codes


def test_short_preview_freeze_warns_if_final_render_also_freezes():
    edl = new_edl([Source(id="v1", path="v.mp4", duration_s=5.0)])
    preview = PreviewResult(
        path="p.mp4", duration_s=5.0, has_audio=True, frozen_spans=[[1.0, 1.7]]
    )
    plain = [f["code"] for f in inspect_preview(edl, "p.mp4", preview=preview, preview_fps=2)]
    final = [
        f["code"]
        for f in inspect_preview(
            edl, "p.mp4", preview=preview, preview_fps=2, final_frozen_spans=[[1.0, 2.0]]
        )
    ]
    assert "frozen_preview" not in plain
    assert "frozen_preview" in final


@needs_ffmpeg
def test_real_three_second_freeze_still_warns(tmp_path):
    src = tmp_path / "frozen3.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=30:d=3",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src),
        ],
        check=True,
        capture_output=True,
    )
    edl = new_edl([Source(id="v1", path=str(src), duration_s=3.0, has_audio=True)])
    out = tmp_path / "preview3.mp4"
    preview = render_preview(edl, out, fps=2, long_edge=180)
    codes = [f["code"] for f in inspect_preview(edl, out, preview=preview, preview_fps=2)]
    assert "frozen_preview" in codes


@needs_ffmpeg
def test_frozen_clip_produces_a_preview_finding(tmp_path):
    src = tmp_path / "frozen.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=30:d=4",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src),
        ],
        check=True,
        capture_output=True,
    )
    edl = new_edl([Source(id="v1", path=str(src), duration_s=4.0, has_audio=True)])
    out = tmp_path / "preview.mp4"
    preview = render_preview(edl, out, fps=2, long_edge=180)
    codes = [f["code"] for f in inspect_preview(edl, out, preview=preview)]
    assert "frozen_preview" in codes
