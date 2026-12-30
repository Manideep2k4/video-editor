## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: ffmpeg command, SRT mapping and a real short render
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import json
import shutil
import subprocess

import pytest

from editor.edl import Caption, DeleteRange, Patch, Source, apply_patch, new_edl
from editor.render import build_command, program_cues, to_srt
from editor.render.ffmpeg import output_size


def test_command_has_one_segment_per_clip_and_a_concat(edl):
    edl = apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=5, end=8)]))
    cmd = build_command(edl, "out.mp4")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "concat=n=2:v=1:a=1[v][a]" in graph
    assert "trim=start=0.000:end=5.000" in graph
    assert "trim=start=8.000:end=20.000" in graph
    assert cmd[-1] == "out.mp4"


def test_vertical_output_resolution(edl):
    edl.output.aspect = "9:16"
    cmd = build_command(edl, "o.mp4")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "scale=1080:1920" in graph


def test_landscape_output_from_a_portrait_source_does_not_upscale():
    edl = new_edl([Source(id="v1", path="a.mp4", duration_s=10, width=478, height=850)])
    edl.output.aspect = "16:9"  # explicit landscape output request
    assert output_size(edl) == (478, 268)


def test_portrait_source_defaults_to_portrait_aspect():
    edl = new_edl([Source(id="v1", path="a.mp4", duration_s=10, width=180, height=320)])
    assert edl.output.aspect == "9:16"
    w, h = output_size(edl)
    assert h > w


def test_preview_kwargs_lower_resolution_and_encoder_cost(edl):
    edl.output.aspect = "9:16"
    cmd = build_command(
        edl, "o.mp4", fps=2, max_long_edge=360, preset="ultrafast", crf=28
    )
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "scale=202:360" in graph
    assert "fps=2" in graph
    assert cmd[cmd.index("-preset") + 1] == "ultrafast"
    assert cmd[cmd.index("-crf") + 1] == "28"


def test_quality_presets_map_to_encoder_settings(edl, monkeypatch):
    # Avoid ffprobe dependency in unit test; no-audio probe path.
    import editor.render.ffmpeg as ff

    monkeypatch.setattr(ff, "_probe_audio", lambda *a, **k: None)
    fast = build_command(edl, "o.mp4", quality="fast")
    balanced = build_command(edl, "o.mp4", quality="balanced")
    high = build_command(edl, "o.mp4", quality="high")
    assert fast[fast.index("-preset") + 1] == "veryfast"
    assert fast[fast.index("-crf") + 1] == "23"
    assert balanced[balanced.index("-preset") + 1] == "medium"
    assert balanced[balanced.index("-crf") + 1] == "20"
    assert high[high.index("-preset") + 1] == "medium"
    assert high[high.index("-crf") + 1] == "18"


def test_explicit_preset_crf_override_quality(edl, monkeypatch):
    import editor.render.ffmpeg as ff

    monkeypatch.setattr(ff, "_probe_audio", lambda *a, **k: None)
    cmd = build_command(edl, "o.mp4", quality="high", preset="ultrafast", crf=28)
    assert cmd[cmd.index("-preset") + 1] == "ultrafast"
    assert cmd[cmd.index("-crf") + 1] == "28"


def test_audio_keeps_source_format_when_single_source(edl, monkeypatch):
    import editor.render.ffmpeg as ff

    monkeypatch.setattr(ff, "_probe_audio", lambda *a, **k: (22050, 1))
    cmd = build_command(edl, "o.mp4")
    graph = cmd[cmd.index("-filter_complex") + 1]
    # no forced resample to 48k/stereo; keep native format
    assert "aformat=sample_rates=48000:channel_layouts=stereo" not in graph
    assert "anullsrc" not in graph or "r=48000" not in graph
    # aac bitrate capped
    assert cmd[cmd.index("-b:a") + 1] == "128k"


def test_audio_normalises_when_sources_differ(monkeypatch):
    import editor.render.ffmpeg as ff

    edl = new_edl(
        [
            Source(id="a", path="a.mp4", duration_s=5.0, has_audio=True),
            Source(id="b", path="b.mp4", duration_s=5.0, has_audio=True),
        ]
    )
    edl.clips = [
        __import__("editor.edl.schema", fromlist=["Clip"]).Clip(id="c1", source_id="a", start=0.0, end=1.0),
        __import__("editor.edl.schema", fromlist=["Clip"]).Clip(id="c2", source_id="b", start=0.0, end=1.0),
    ]

    def fake_probe(path, ffmpeg):
        return (22050, 1) if path == "a.mp4" else (48000, 2)

    monkeypatch.setattr(ff, "_probe_audio", fake_probe)
    cmd = build_command(edl, "o.mp4")
    graph = cmd[cmd.index("-filter_complex") + 1]
    # Every clip converts to one shared target (the first known source's format)
    # so concat receives matching audio segments.
    target = "aformat=sample_rates=22050:channel_layouts=mono"
    assert graph.count(target) == 2
    assert "sample_rates=48000" not in graph


def test_silent_source_uses_first_known_audio_format(monkeypatch):
    import editor.render.ffmpeg as ff

    edl = new_edl([Source(id="a", path="a.mp4", duration_s=5.0, has_audio=False)])
    monkeypatch.setattr(ff, "_probe_audio", lambda *a, **k: None)
    cmd = build_command(edl, "o.mp4")
    graph = cmd[cmd.index("-filter_complex") + 1]
    # default fallback when no audio probed
    assert "anullsrc=r=48000:cl=stereo" in graph
    assert cmd[cmd.index("-b:a") + 1] == "128k"


def test_srt_times_follow_the_cuts(edl):
    edl.captions = [Caption(source_id="v1", start=9.0, end=10.0, text="after the cut")]
    edl = apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=5, end=8)]))
    # 5s kept before the cut, so source 9.0 lands at 5 + (9 - 8) = 6.0
    assert program_cues(edl) == [(pytest.approx(6.0), pytest.approx(7.0), "after the cut")]
    assert "00:00:06,000 --> 00:00:07,000" in to_srt(edl)


def test_caption_spanning_a_cut_is_not_repeated(edl):
    edl.captions = [Caption(source_id="v1", start=4.0, end=9.0, text="across")]
    edl = apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=5, end=8)]))
    cues = program_cues(edl)
    assert len(cues) == 1
    assert cues[0] == (pytest.approx(4.0), pytest.approx(5.0), "across")


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed"
)
def test_real_render_has_the_expected_duration(tmp_path):
    src = tmp_path / "in.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src),
        ],
        check=True,
        capture_output=True,
    )
    edl = new_edl([Source(id="v1", path=str(src), duration_s=6.0)])
    edl = apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=2, end=3)]))
    out = tmp_path / "out.mp4"
    subprocess.run(build_command(edl, str(out)), check=True, capture_output=True)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(out)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert float(json.loads(probe)["format"]["duration"]) == pytest.approx(5.0, abs=0.25)


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed"
)
def test_ten_bit_source_renders_to_yuv420p(tmp_path):
    src = tmp_path / "ten_bit.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=15:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-pix_fmt", "yuv420p10le", "-profile:v", "high10",
            "-c:a", "aac", "-t", "2", str(src),
        ],
        check=True,
        capture_output=True,
    )
    src_pix = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=pix_fmt", "-of", "json", str(src)],
        check=True, capture_output=True, text=True,
    ).stdout)["streams"][0]["pix_fmt"]
    assert src_pix == "yuv420p10le"

    edl = new_edl([
        Source(id="v1", path=str(src), duration_s=2.0, width=160, height=90, has_audio=True)
    ])
    out = tmp_path / "out_8bit.mp4"
    cmd = build_command(edl, str(out), quality="fast")
    assert cmd[cmd.index("-crf") + 2 : cmd.index("-crf") + 4] == ["-pix_fmt", "yuv420p"]
    subprocess.run(cmd, check=True, capture_output=True)

    pix = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=pix_fmt", "-of", "json", str(out)],
        check=True, capture_output=True, text=True,
    ).stdout)["streams"][0]["pix_fmt"]
    assert pix == "yuv420p"


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed"
)
def test_mixed_16k_mono_and_48k_stereo_sources_render(tmp_path):
    src_a = tmp_path / "a_16k_mono.mp4"
    src_b = tmp_path / "b_48k_stereo.mp4"
    for out, rate, ch, freq in ((src_a, 16000, 1, 440), (src_b, 48000, 2, 880)):
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=15:duration=2",
                "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=2",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-ar", str(rate), "-ac", str(ch), "-c:a", "aac", "-t", "2", str(out),
            ],
            check=True,
            capture_output=True,
        )

    edl = new_edl([
        Source(id="a", path=str(src_a), duration_s=2.0, width=160, height=90, has_audio=True),
        Source(id="b", path=str(src_b), duration_s=2.0, width=160, height=90, has_audio=True),
    ])
    out = tmp_path / "mixed_out.mp4"
    subprocess.run(build_command(edl, str(out), quality="fast"), check=True, capture_output=True)

    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels", "-of", "json", str(out)],
        check=True, capture_output=True, text=True,
    ).stdout)["streams"][0]
    assert int(probe["sample_rate"]) == 16000
    assert int(probe["channels"]) == 1
