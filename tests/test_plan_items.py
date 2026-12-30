## WHY: Verify pure plan-item labels, time savings and selective replay with dependency skips
## WHAT: Tests plan_items and apply_selected on a fixture EDL and step objects
## RAISES: assertion failures identify broken plan item accounting or replay
import pytest

from editor.agent.loop import Step
from editor.agent.plan_items import apply_selected, plan_items
from editor.edl import (
    AddCaptions,
    Caption,
    Crop,
    DeleteRange,
    Patch,
    SetClipCrops,
    SetGrade,
    SetOutput,
)
from editor.index import MediaIndex
from editor.index.schema import Span


def _steps(edl):
    return [
        Step(tool="cut_silence", params={"min_gap_s": 0.6}, status="applied", note="cut 1 silent gaps",
             patch=Patch(ops=[DeleteRange(source_id="v1", start=3.0, end=7.5)])),
        Step(tool="add_captions", params={}, status="applied", note="added 1 captions",
             patch=Patch(ops=[AddCaptions(captions=[Caption(source_id="v1", start=1.0, end=2.0, text="hi")])])),
        Step(tool="set_aspect", params={"aspect": "9:16"}, status="applied", note="output set to 9:16",
             patch=Patch(ops=[SetOutput(aspect="9:16")])),
        Step(tool="grade", params={"look": "cinematic"}, status="applied", note="grade: cinematic",
             patch=Patch(ops=[SetGrade(look="cinematic")])),
        Step(tool="remove_fillers", params={}, status="applied", note="removed 1 filler words",
             patch=Patch(ops=[DeleteRange(source_id="v1", start=10.0, end=10.3)])),
    ]


def test_plan_items_labels_and_seconds_saved(edl):
    items = plan_items(edl, _steps(edl))
    assert [i.id for i in items] == [f"step-{n}" for n in range(1, 6)]
    assert [i.label for i in items] == [
        "cut 1 pauses", "captions", "9:16 crop", "grade: cinematic", "remove 1 fillers",
    ]
    assert [i.tool for i in items] == [
        "cut_silence", "add_captions", "set_aspect", "grade", "remove_fillers",
    ]
    assert items[0].seconds_saved == pytest.approx(4.5)
    assert [i.seconds_saved for i in items[1:4]] == [0.0, 0.0, 0.0]
    assert items[4].seconds_saved == pytest.approx(0.3)
    assert sum(i.seconds_saved for i in items) == pytest.approx(edl.duration_s - 15.2)


def test_apply_selected_subset(edl):
    items = plan_items(edl, _steps(edl))
    result = apply_selected(edl, items, {"step-1", "step-2", "step-4"})
    assert result.skipped == []
    assert result.duration_s == pytest.approx(15.5)
    assert len(result.captions) == 1
    assert (result.output.aspect, result.output.grade) == ("16:9", "cinematic")


def test_apply_selected_recomputes_crops_when_cut_unticked():
    from editor.edl import Source, new_edl

    base = new_edl([Source(id="v1", path="a.mp4", duration_s=20.0, width=1920, height=1080)])
    # Stored patch has crops for the cut 2-clip timeline, so replaying it verbatim
    # on the uncut 1-clip timeline would fail SetClipCrops crop_count.
    split = Step(tool="cut_silence", params={}, status="applied",
                 patch=Patch(ops=[DeleteRange(source_id="v1", start=5.0, end=10.0)]))
    crop_two = Step(
        tool="set_aspect", params={"aspect": "9:16"}, status="applied",
        patch=Patch(ops=[
            SetOutput(aspect="9:16"),
            SetClipCrops(crops=[Crop(x=0.18, y=0.0, w=0.316, h=1.0)] * 2),
        ]),
    )
    items = plan_items(base, [split, crop_two])
    assert [i.seconds_saved for i in items] == [5.0, 0.0]

    # Unticking the cut still applies the aspect AND matching per-clip crops.
    only_aspect = apply_selected(base, items, {"step-2"})
    assert only_aspect.skipped == []
    assert only_aspect.duration_s == pytest.approx(base.duration_s)
    assert only_aspect.output.aspect == "9:16"
    assert len(only_aspect.clips) == 1
    assert all(c.crop is not None for c in only_aspect.clips)

    # Selecting both cuts and crops the resulting clips (keep_s default 0.15s padding).
    both = apply_selected(
        base, items, {"step-1", "step-2"},
        {"v1": MediaIndex(source_id="v1", duration_s=20.0, silences=[Span(s=5.0, e=10.0)])},
    )
    assert both.skipped == []
    assert both.duration_s == pytest.approx(15.3)
    assert both.output.aspect == "9:16"
    assert len(both.clips) > 1
    assert all(c.crop is not None for c in both.clips)


def test_apply_selected_records_failed_rerun_with_reason(edl):
    bad = Step(tool="set_aspect", params={"aspect": "4:3"}, status="applied",
               patch=Patch(ops=[SetOutput(aspect="16:9")]))
    items = plan_items(edl, [bad])
    result = apply_selected(edl, items, {items[0].id})
    assert [i.id for i in result.skipped] == [items[0].id]
    assert [i.id for i in result.rejected] == [items[0].id]
    assert result.rejected[0].error  # reason recorded, not silently dropped
    assert result.output.aspect == edl.output.aspect


def test_run_agent_over_removal_skip_replays_aspect_on_rebuilt_timeline():
    from editor.agent.loop import run_agent
    from editor.agent.planner import Plan, ToolCall
    from editor.edl import Source, new_edl
    from editor.index import MediaIndex
    from editor.index.schema import Span, Word

    class _Scripted:
        def plan(self, intent, edl, indexes):
            return Plan(
                calls=[
                    ToolCall(name="cut_silence", params={}),
                    ToolCall(name="set_aspect", params={"aspect": "9:16"}),
                ],
                source="scripted",
            )

    base = new_edl([Source(id="v1", path="a.mp4", duration_s=20.0, width=1920, height=1080)])
    idx = MediaIndex(
        source_id="v1", duration_s=20.0,
        words=[Word(w="hello", s=0.2, e=0.5)],
        silences=[Span(s=1.0, e=16.0)],
    )
    res = run_agent("tidy it up", base, {"v1": idx}, _Scripted(), max_repairs=0)
    assert res.steps[0].status == "skipped"  # over-removal guard skipped cut_silence
    assert res.steps[1].status == "applied"
    assert res.steps[1].error == ""
    assert res.edl.duration_s == pytest.approx(20.0)  # cut skipped
    assert res.edl.output.aspect == "9:16"  # aspect re-applied, not silently dropped
    assert all(c.crop is not None for c in res.edl.clips)  # crops recomputed for 1 clip
