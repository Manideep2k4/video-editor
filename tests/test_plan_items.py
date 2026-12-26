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


def test_apply_selected_skips_dependent_item(edl):
    split = Step(tool="cut_silence", params={}, status="applied",
                 patch=Patch(ops=[DeleteRange(source_id="v1", start=5.0, end=10.0)]))
    crop_two = Step(tool="set_aspect", params={"aspect": "9:16"}, status="applied",
                    patch=Patch(ops=[SetClipCrops(crops=[Crop(x=0.1, y=0.0, w=0.4, h=1.0)] * 2)]))
    items = plan_items(edl, [split, crop_two])
    assert [i.seconds_saved for i in items] == [5.0, 0.0]
    # Selecting only the crop step: its 2 crops no longer match the single uncut clip.
    result = apply_selected(edl, items, {"step-2"})
    assert result.duration_s == pytest.approx(edl.duration_s)
    assert [i.id for i in result.skipped] == ["step-2"]
    # Selecting both succeeds.
    both = apply_selected(edl, items, {"step-1", "step-2"})
    assert both.skipped == []
    assert len(both.clips) == 2
