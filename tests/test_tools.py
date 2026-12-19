import pytest

from editor.edl import AddCaptions, DeleteRange, SetOutput
from editor.tools import ToolContext, ToolError, run_tool, tool_schemas


def ctx(edl, index):
    return ToolContext(edl=edl, indexes={index.source_id: index})


def test_cut_silence_keeps_padding_and_skips_short_gaps(edl, index):
    patch = run_tool("cut_silence", {"min_gap_s": 0.6, "keep_s": 0.15}, ctx(edl, index))
    # 3.0-7.5 is long enough; 10.0-10.3 is not
    assert len(patch.ops) == 1
    op = patch.ops[0]
    assert isinstance(op, DeleteRange)
    assert (op.start, op.end) == (pytest.approx(3.15), pytest.approx(7.35))


def test_cut_silence_with_nothing_to_cut_returns_no_ops(edl, index):
    patch = run_tool("cut_silence", {"min_gap_s": 30}, ctx(edl, index))
    assert patch.ops == []


def test_remove_fillers(edl, index):
    patch = run_tool("remove_fillers", {}, ctx(edl, index))
    assert [(o.start, o.end) for o in patch.ops] == [(1.3, 1.5)]


def test_add_captions_groups_by_gap_and_word_count(edl, index):
    patch = run_tool("add_captions", {"max_words": 4, "max_gap_s": 0.8}, ctx(edl, index))
    op = patch.ops[0]
    assert isinstance(op, AddCaptions)
    assert [c.text for c in op.captions] == ["So um today we", "build", "this works"]
    # "build" is split off by max_words, "this works" by the 5 second pause


def test_set_aspect(edl, index):
    patch = run_tool("set_aspect", {"aspect": "9:16"}, ctx(edl, index))
    assert isinstance(patch.ops[0], SetOutput)


def test_bad_params_and_unknown_tool(edl, index):
    with pytest.raises(ToolError):
        run_tool("set_aspect", {"aspect": "4:3"}, ctx(edl, index))
    with pytest.raises(ToolError):
        run_tool("make_it_pop", {}, ctx(edl, index))


def test_tool_schemas_are_ready_for_function_calling():
    names = {s["name"] for s in tool_schemas()}
    assert {"cut_silence", "remove_fillers", "add_captions", "set_aspect"} <= names
    assert all("input_schema" in s for s in tool_schemas())
