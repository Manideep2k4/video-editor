## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Face-aware crop, median fallback and output sizing
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import pytest

from editor.edl import (
    Crop,
    Patch,
    PatchError,
    SetClipCrops,
    Source,
    apply_patch,
    new_edl,
)
from editor.index import Face, MediaIndex
from editor.render.ffmpeg import _caption_style, output_size
from editor.tools import ToolContext, run_tool


def _edl(w=1920, h=1080):
    return new_edl([Source(id="v1", path="a.mp4", duration_s=10, width=w, height=h)])


def _ctx(edl, faces):
    return ToolContext(edl=edl, indexes={"v1": MediaIndex(source_id="v1", duration_s=10, faces=faces)})


def test_vertical_crop_follows_an_off_centre_face():
    edl = _edl()
    faces = [Face(t=t, cx=0.2, cy=0.4, size=0.2) for t in range(10)]
    patch = run_tool("set_aspect", {"aspect": "9:16"}, _ctx(edl, faces))
    out = apply_patch(edl, patch)
    crop = out.clips[0].crop
    assert crop.w == pytest.approx((9 / 16) / (16 / 9)) and crop.h == 1.0
    assert crop.x == pytest.approx(0.2 - crop.w / 2)  # window centred on the face at 20%
    assert crop.x + crop.w <= 1.0 and out.output.aspect == "9:16"


def test_crop_uses_the_median_so_one_wrong_detection_does_not_move_it():
    edl = _edl()
    faces = [Face(t=t, cx=0.5, cy=0.4, size=0.2) for t in range(9)] + [Face(t=9, cx=0.95, cy=0.4, size=0.2)]
    crop = apply_patch(edl, run_tool("set_aspect", {"aspect": "9:16"}, _ctx(edl, faces))).clips[0].crop
    assert crop.x == pytest.approx(0.5 - crop.w / 2)


def test_without_faces_or_when_disabled_the_crop_stays_centered():
    edl = _edl()
    no_faces = apply_patch(edl, run_tool("set_aspect", {"aspect": "9:16"}, _ctx(edl, [])))
    assert no_faces.clips[0].crop.x == pytest.approx(0.5 - no_faces.clips[0].crop.w / 2)
    off = run_tool("set_aspect", {"aspect": "9:16", "follow_face": False}, _ctx(edl, [Face(t=0, cx=0.1, cy=0.5, size=0.2)]))
    assert apply_patch(edl, off).clips[0].crop is None


def test_source_already_the_right_shape_is_not_cropped():
    edl = _edl(478, 850)
    out = apply_patch(edl, run_tool("set_aspect", {"aspect": "9:16"}, _ctx(edl, [])))
    assert out.clips[0].crop is None
    assert output_size(out) == (478, 850)


def test_output_size_follows_the_crop_not_the_full_frame():
    edl = _edl()
    out = apply_patch(edl, run_tool("set_aspect", {"aspect": "9:16"}, _ctx(edl, [])))
    assert output_size(out) == (608, 1080)


def test_crop_outside_the_frame_is_rejected():
    edl = _edl()
    with pytest.raises(PatchError, match="crop_out_of_bounds"):
        apply_patch(edl, Patch(ops=[SetClipCrops(crops=[Crop(x=0.8, y=0, w=0.5, h=1)])]))
    with pytest.raises(PatchError, match="crop_count"):
        apply_patch(edl, Patch(ops=[SetClipCrops(crops=[None, None])]))


def test_caption_style_is_in_virtual_screen_units():
    style = _caption_style("Nirmala UI")
    assert style.startswith("FontName=Nirmala UI") and "FontSize=14" in style