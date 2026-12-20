## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Patch application, boundaries, immutability and caption checks
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import pytest
from pydantic import ValidationError

from editor.edl import (
    AddCaptions,
    Caption,
    DeleteRange,
    Patch,
    PatchError,
    SetOutput,
    apply_patch,
)


def test_delete_range_splits_a_clip(edl):
    new = apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=5, end=8)]))
    assert [(c.start, c.end) for c in new.clips] == [(0.0, 5.0), (8.0, 20.0)]
    assert [c.id for c in new.clips] == ["c1", "c2"]
    assert new.version == 2
    assert new.duration_s == pytest.approx(17.0)


def test_delete_range_at_the_edges(edl):
    new = apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=0.5, end=3)]))
    assert [(c.start, c.end) for c in new.clips] == [(0.0, 0.5), (3.0, 20.0)]
    new = apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=19, end=20)]))
    assert [(c.start, c.end) for c in new.clips] == [(0.0, 19.0)]


def test_several_ops_apply_in_order(edl):
    patch = Patch(
        ops=[
            DeleteRange(source_id="v1", start=2, end=4),
            DeleteRange(source_id="v1", start=10, end=12),
        ]
    )
    new = apply_patch(edl, patch)
    assert [(c.start, c.end) for c in new.clips] == [(0, 2), (4, 10), (12, 20)]


def test_original_is_never_mutated(edl):
    apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=5, end=8)]))
    assert len(edl.clips) == 1
    assert edl.version == 1


def test_empty_patch_changes_nothing(edl):
    new = apply_patch(edl, Patch())
    assert new.version == edl.version
    assert new.clips == edl.clips


def test_deleting_the_whole_source_leaves_an_empty_timeline(edl):
    with pytest.raises(PatchError) as exc:
        apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=0, end=20)]))
    assert {i.code for i in exc.value.issues} == {"empty_timeline"}


def test_bad_range_is_rejected_at_construction():
    with pytest.raises(ValidationError):
        DeleteRange(source_id="v1", start=5, end=5)


def test_captions_and_output_ops(edl):
    caption = Caption(source_id="v1", start=1, end=2, text="hello")
    new = apply_patch(
        edl, Patch(ops=[AddCaptions(captions=[caption]), SetOutput(aspect="9:16")])
    )
    assert new.captions == [caption]
    assert new.output.aspect == "9:16"

    replaced = apply_patch(
        new,
        Patch(
            ops=[
                AddCaptions(
                    captions=[Caption(source_id="v1", start=3, end=4, text="new")],
                    replace=True,
                )
            ]
        ),
    )
    assert [c.text for c in replaced.captions] == ["new"]


def test_caption_outside_source_is_rejected(edl):
    with pytest.raises(PatchError):
        apply_patch(
            edl,
            Patch(
                ops=[
                    AddCaptions(
                        captions=[Caption(source_id="v1", start=19, end=40, text="x")]
                    )
                ]
            ),
        )
