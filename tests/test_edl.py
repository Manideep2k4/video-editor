## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: New EDL and validator rules
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
from editor.edl import Clip, Source, new_edl, validate_edl


def test_new_edl_plays_each_source_in_full(source):
    edl = new_edl([source])
    assert [c.id for c in edl.clips] == ["c1"]
    assert edl.clips[0].start == 0.0
    assert edl.clips[0].end == source.duration_s
    assert edl.duration_s == source.duration_s
    assert validate_edl(edl) == []


def test_validator_flags_out_of_range(edl):
    edl.clips[0] = Clip(id="c1", source_id="v1", start=0, end=25)
    codes = {i.code for i in validate_edl(edl)}
    assert "out_of_range" in codes


def test_validator_flags_unknown_source(edl):
    edl.clips.append(Clip(id="c2", source_id="nope", start=0, end=1))
    assert "unknown_source" in {i.code for i in validate_edl(edl)}


def test_validator_flags_duplicate_ids_and_empty_timeline(edl):
    edl.clips.append(Clip(id="c1", source_id="v1", start=0, end=1))
    assert "duplicate_clip" in {i.code for i in validate_edl(edl)}
    edl.clips = []
    assert "empty_timeline" in {i.code for i in validate_edl(edl)}


def test_validator_flags_bad_speed(edl):
    edl.clips[0] = Clip(id="c1", source_id="v1", start=0, end=5, speed=4.0)
    assert "bad_speed" in {i.code for i in validate_edl(edl)}


def test_validator_flags_duplicate_sources():
    edl = new_edl([Source(id="a", path="x", duration_s=5), Source(id="a", path="y", duration_s=5)])
    assert "duplicate_source" in {i.code for i in validate_edl(edl)}
