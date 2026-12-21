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
    assert output_size(edl) == (478, 268)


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
