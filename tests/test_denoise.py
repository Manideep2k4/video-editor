## WHY: Lock down render-time denoise EDL ops, filter labels and real ffmpeg rendering
## WHAT: Offline tests for Output.denoise, SetDenoise, denoise tool, planner rules and ffmpeg graph
## RAISES: assertion failures identify a broken denoise or label-threading rule
## CHANGE HERE: Add cases next to the matching denoise behaviour
import json
import shutil
import subprocess

import pytest
from pydantic import ValidationError

from editor.agent.planner import RuleBasedPlanner
from editor.edl import (
    Edl,
    Patch,
    SetDenoise,
    SetGrade,
    SetOutput,
    apply_patch,
)
from editor.render import to_srt
from editor.render.ffmpeg import DENOISE_FILTERS, build_command
from editor.tools import ToolContext, ToolError, run_tool


def _map_targets(cmd):
    return [cmd[i + 1] for i, a in enumerate(cmd) if a == "-map"]


@pytest.mark.parametrize("level", ["off", "light", "medium", "strong"])
def test_output_denoise_and_patch_op(level, edl):
    assert edl.output.denoise == "off"
    patched = apply_patch(edl, Patch(ops=[SetDenoise(level=level)]))
    assert patched.output.denoise == level
    again = apply_patch(patched, Patch(ops=[SetDenoise(level="off")]))
    assert again.output.denoise == "off"


def test_old_edl_json_without_denoise_loads_and_invalid_level_rejected():
    edl = Edl.model_validate({
        "version": 3,
        "sources": [{"id": "v1", "path": "a.mp4", "duration_s": 5.0}],
        "clips": [{"id": "c1", "source_id": "v1", "start": 0.0, "end": 5.0}],
        "output": {"aspect": "9:16", "grade": "warm"},
    })
    assert edl.output.denoise == "off" and edl.output.grade == "warm"
    with pytest.raises(ValidationError):
        Edl.model_validate({**edl.model_dump(), "output": {"denoise": "loud"}})
    with pytest.raises(ValidationError):
        SetDenoise(level="extreme")


def test_denoise_preserves_grade_and_aspect_and_vice_versa(edl):
    p = Patch(ops=[SetGrade(look="cool"), SetOutput(aspect="9:16"), SetDenoise(level="light")])
    out = apply_patch(edl, p)
    assert (out.output.grade, out.output.aspect, out.output.denoise) == ("cool", "9:16", "light")
    out2 = apply_patch(out, Patch(ops=[SetGrade(look="warm"), SetOutput(aspect="1:1")]))
    assert (out2.output.grade, out2.output.aspect, out2.output.denoise) == ("warm", "1:1", "light")


def test_denoise_tool_registers_and_validates(edl):
    ctx = ToolContext(edl=edl, indexes={})
    assert run_tool("denoise", {"level": "strong"}, ctx).ops == [SetDenoise(level="strong")]
    assert run_tool("denoise", {}, ctx).ops == [SetDenoise(level="medium")]
    with pytest.raises(ToolError):
        run_tool("denoise", {"level": "extreme"}, ctx)


@pytest.mark.parametrize("intent", ["denoise", "remove noise", "clean audio", "reduce background noise"])
def test_planner_denoise_keywords_default_medium(intent, edl):
    calls = [c for c in RuleBasedPlanner().plan(intent, edl, {}).calls if c.name == "denoise"]
    assert len(calls) == 1 and calls[0].params == {"level": "medium"}


@pytest.mark.parametrize(
    "intent",
    ["strong denoise", "denoise strong", "heavy denoise", "remove noise strongly", "heavy noise reduction"],
)
def test_planner_denoise_strong_keywords(intent, edl):
    calls = [c for c in RuleBasedPlanner().plan(intent, edl, {}).calls if c.name == "denoise"]
    assert len(calls) == 1 and calls[0].params == {"level": "strong"}


def test_planner_strong_highlight_does_not_trigger_denoise(edl):
    plan = RuleBasedPlanner().plan("strong highlight please", edl, {})
    assert [c for c in plan.calls if c.name == "denoise"] == []


def test_graph_denoise_off_keeps_direct_a_label(edl):
    cmd = build_command(edl, "out.mp4")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "afftdn" not in graph
    assert _map_targets(cmd) == ["[v]", "[a]"]


@pytest.mark.parametrize("level", ["light", "medium", "strong"])
def test_graph_denoise_chain_and_exact_filters(level, edl):
    patched = apply_patch(edl, Patch(ops=[SetDenoise(level=level)]))
    cmd = build_command(patched, "out.mp4")
    graph = cmd[cmd.index("-filter_complex") + 1]
    chain = DENOISE_FILTERS[level]
    assert f"[a]{chain}[aden]" in graph
    assert _map_targets(cmd) == ["[v]", "[aden]"]
    # each intermediate label is produced once and consumed once
    assert graph.count("[a]") == 2  # concat output + denoise input
    assert graph.count("[aden]") == 1
    assert cmd[cmd.index("-c:a") + 1] == "aac"
    assert "-ar" not in cmd  # native sample rate is never overridden


def test_graph_denoise_with_grade_and_burned_captions_labels(edl, tmp_path):
    patched = apply_patch(
        edl,
        Patch(ops=[SetDenoise(level="medium"), SetGrade(look="warm"), SetOutput(aspect="9:16")]),
    )
    cmd = build_command(patched, str(tmp_path / "out.mp4"), srt_path=str(tmp_path / "c.srt"))
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert f"[a]{DENOISE_FILTERS['medium']}[aden]" in graph
    assert "[vgraded]subtitles=" in graph and any(
        seg.endswith("[vout]") for seg in graph.split(";")
    )
    assert _map_targets(cmd) == ["[vout]", "[aden]"]
    assert "-ar" not in cmd


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed"
)
def test_real_render_denoise_grade_captions_and_9_16_crop(tmp_path):
    src = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=20:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=22050:duration=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src),
        ],
        check=True,
        capture_output=True,
    )
    from editor.edl import Source, new_edl
    from editor.index import MediaIndex
    from editor.index.schema import Word

    edl = new_edl([Source(id="v1", path=str(src), duration_s=3.0, width=640, height=360)])
    idx = MediaIndex(
        source_id="v1",
        duration_s=3.0,
        words=[Word(w="hello", s=0.2, e=0.8), Word(w="world", s=0.9, e=1.5)],
    )
    ctx = ToolContext(edl=edl, indexes={"v1": idx})
    for name, params in (
        ("set_aspect", {"aspect": "9:16", "follow_face": True}),
        ("grade", {"look": "cinematic"}),
        ("denoise", {"level": "medium"}),
        ("add_captions", {}),
    ):
        patch = run_tool(name, params, ctx)
        edl = apply_patch(edl, patch)
        ctx = ToolContext(edl=edl, indexes={"v1": idx})

    assert edl.output.aspect == "9:16" and edl.clips[0].crop is not None
    assert edl.output.grade == "cinematic" and edl.output.denoise == "medium"

    srt = tmp_path / "captions.srt"
    srt.write_text(to_srt(edl), encoding="utf-8")
    out = tmp_path / "out.mp4"
    cmd = build_command(edl, str(out), srt_path=str(srt), preset="ultrafast", crf=28)
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-800:]
    assert out.is_file() and out.stat().st_size > 0

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,sample_rate",
            "-of", "json", str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    info = json.loads(probe.stdout)
    vs = next(s for s in info["streams"] if s["codec_type"] == "video")
    aus = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert vs["height"] > vs["width"]
    assert aus["codec_name"] == "aac" and int(aus["sample_rate"]) == 22050
    assert float(info["format"]["duration"]) == pytest.approx(3.0, abs=0.3)
