## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: One example per built-in tool plus tool schemas
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import itertools

import pytest

from editor.edl import (
    AddCaptions,
    DeleteRange,
    Patch,
    SetOutput,
    apply_patch,
    validate_edl,
)
from editor.index import MediaIndex
from editor.index.schema import Segment, Word
from editor.render import program_cues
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


def test_cut_silence_shrinks_a_range_that_overlaps_a_word(edl, index):
    index.words.append(Word(w="overlap", s=7.0, e=7.6))
    patch = run_tool("cut_silence", {"min_gap_s": 0.6, "keep_s": 0.15}, ctx(edl, index))
    assert [(o.start, o.end) for o in patch.ops] == [(pytest.approx(3.15), pytest.approx(7.0))]


def test_cut_silence_drops_a_range_swallowed_by_a_word(edl, index):
    index.words = [Word(w="wide", s=2.0, e=7.4)]
    patch = run_tool("cut_silence", {"min_gap_s": 0.6, "keep_s": 0.15}, ctx(edl, index))
    assert patch.ops == []


def test_cut_silence_without_a_transcript_keeps_the_original_range(edl, index):
    index.words = []
    patch = run_tool("cut_silence", {"min_gap_s": 0.6, "keep_s": 0.15}, ctx(edl, index))
    assert [(o.start, o.end) for o in patch.ops] == [(pytest.approx(3.15), pytest.approx(7.35))]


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


def _captions(edl, words, params=None):
    idx = MediaIndex(source_id="v1", duration_s=20.0, words=words)
    patch = run_tool("add_captions", params or {}, ToolContext(edl=edl, indexes={"v1": idx}))
    return patch.ops[0].captions


def test_add_captions_merges_a_tiny_caption_into_the_previous_one(edl):
    caps = _captions(edl, [
        Word(w="మొదటి", s=1.0, e=1.4, lang="te"),
        Word(w="పదం", s=1.5, e=1.9, lang="te"),
        Word(w="ను", s=2.3, e=2.55, lang="te"),
    ], {"max_gap_s": 0.3})
    assert [(c.text, c.start, c.end) for c in caps] == [
        ("మొదటి పదం ను", pytest.approx(1.0), pytest.approx(2.55))
    ]


def test_add_captions_does_not_merge_different_languages(edl):
    caps = _captions(edl, [
        Word(w="नमस्ते", s=1.0, e=1.6, lang="hi"),
        Word(w="hi", s=1.8, e=2.0, lang="en"),
    ])
    assert [c.text for c in caps] == ["नमस्ते", "hi"]
    assert caps[1].end == pytest.approx(2.4)
    assert caps[0].end <= caps[1].start


def test_add_captions_short_captions_never_overlap(edl):
    caps = _captions(edl, [
        Word(w="ఒక", s=1.0, e=1.3, lang="te"),
        Word(w="రెండు", s=1.7, e=1.9, lang="hi"),
        Word(w="మూడు", s=2.6, e=2.9, lang="en"),
        Word(w="నాలుగు", s=4.0, e=4.2, lang="te"),
    ], {"max_gap_s": 0.3})
    assert caps[0].end == pytest.approx(1.7)
    assert caps[1].end == pytest.approx(2.3)
    assert caps[2].end == pytest.approx(3.3)
    assert all(a.end <= b.start for a, b in itertools.pairwise(caps))


def test_add_captions_merged_and_extended_captions_respect_max_rules(edl):
    words = [Word(w="a", s=1.0, e=1.3, lang="te")] + [
        Word(w=c, s=1.4 + i * 0.3, e=1.65 + i * 0.3, lang="te")
        for i, c in enumerate("bcd")
    ] + [Word(w="e", s=2.7, e=2.9, lang="te")]
    caps = _captions(edl, words, {"max_words": 4})
    assert [c.text for c in caps] == ["a b c d", "e"]
    assert caps[1].end == pytest.approx(3.3)
    assert all(c.end - c.start <= 4.0 for c in caps)
    assert caps[0].end <= caps[1].start

    caps = _captions(edl, [
        Word(w="ఒక", s=1.0, e=1.4, lang="te"),
        Word(w="రెండు", s=1.5, e=1.9, lang="te"),
        Word(w="మూడు", s=2.3, e=2.55, lang="te"),
    ], {"max_gap_s": 0.3, "max_on_screen_s": 1.2})
    assert [c.text for c in caps] == ["ఒక రెండు", "మూడు"]
    assert all(c.end - c.start <= 1.2 for c in caps)
    assert caps[0].end <= caps[1].start


def test_add_captions_splits_at_language_changes(edl):
    idx = MediaIndex(
        source_id="v1",
        duration_s=20.0,
        words=[
            Word(w="नमस्ते", s=1.0, e=1.3, lang="hi"),
            Word(w="दोस्त", s=1.4, e=1.7, lang="hi"),
            Word(w="hello", s=1.8, e=2.1, lang="en"),
            Word(w="friend", s=2.2, e=2.5, lang="en"),
            Word(w="నమస్కారం", s=2.6, e=2.9, lang="te"),
        ],
    )
    patch = run_tool("add_captions", {}, ToolContext(edl=edl, indexes={"v1": idx}))
    captions = patch.ops[0].captions
    assert [c.text for c in captions] == ["नमस्ते दोस्त", "hello friend", "నమస్కారం"]
    langs = [
        {w.lang for w in idx.words if c.start <= w.s < c.end}
        for c in captions
    ]
    assert langs == [{"hi"}, {"en"}, {"te"}]


def test_add_captions_without_lang_matches_old_behaviour(edl, index):
    assert all(w.lang is None for w in index.words)
    patch = run_tool("add_captions", {}, ctx(edl, index))
    assert [(c.start, c.end, c.text) for c in patch.ops[0].captions] == [
        (1.0, 2.7, "So um today we build"),
        (8.0, 8.8, "this works"),
    ]


def test_add_captions_splits_a_caption_at_a_clip_boundary(edl):
    idx = MediaIndex(
        source_id="v1",
        duration_s=20.0,
        words=[Word(w="before", s=1.0, e=1.6), Word(w="after", s=2.05, e=2.5)],
    )
    cut = apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=1.5, end=2.0)]))
    patch = run_tool("add_captions", {}, ToolContext(edl=cut, indexes={"v1": idx}))
    captions = patch.ops[0].captions
    assert [c.text for c in captions] == ["before", "after"]
    # "before" stays inside clip 0; the short "after" is held 0.4 s longer
    assert [c.end for c in captions] == [pytest.approx(1.5), pytest.approx(2.9)]


def test_add_captions_does_not_repeat_text_across_a_cut(edl):
    idx = MediaIndex(
        source_id="v1",
        duration_s=20.0,
        words=[Word(w="before", s=1.0, e=1.6), Word(w="after", s=2.05, e=2.5)],
    )
    cut = apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=1.5, end=2.0)]))
    patch = run_tool("add_captions", {}, ToolContext(edl=cut, indexes={"v1": idx}))
    texts = [text for _, _, text in program_cues(apply_patch(cut, patch))]
    assert texts == ["before", "after"]


def test_add_captions_clamps_a_late_asr_word_to_the_source_duration(edl, index):
    # The last Groq word can end a few ms after ffprobe's duration; the whole
    # caption patch used to be rejected as out_of_range in that case.
    index.words = [Word(w="late", s=19.95, e=20.05)]
    patch = run_tool("add_captions", {}, ctx(edl, index))
    caption = patch.ops[0].captions[0]
    assert caption.end == pytest.approx(20.0)
    assert validate_edl(apply_patch(edl, patch)) == []


def test_add_captions_skips_words_that_start_after_the_source(edl, index):
    index.words = [Word(w="gone", s=20.1, e=20.4), Word(w="kept", s=8.0, e=8.5)]
    patch = run_tool("add_captions", {}, ctx(edl, index))
    assert [c.text for c in patch.ops[0].captions] == ["kept"]


def test_set_aspect(edl, index):
    patch = run_tool("set_aspect", {"aspect": "9:16"}, ctx(edl, index))
    assert isinstance(patch.ops[0], SetOutput)


def test_suggest_reel_uses_closest_window_when_exact_length_is_missing(edl, index):
    index.highlights = [
        Segment(s=0.0, e=10.0, text="a strong opening", score=9.0),
        Segment(s=10.0, e=20.0, text="a weaker ending", score=1.0),
    ]
    patch = run_tool("suggest_reel", {"min_s": 15, "max_s": 15}, ctx(edl, index))
    assert [(o.start, o.end) for o in patch.ops] == [(10.0, 20.0)]
    assert "closest available to 15s" in patch.note


def test_bad_params_and_unknown_tool(edl, index):
    with pytest.raises(ToolError):
        run_tool("set_aspect", {"aspect": "4:3"}, ctx(edl, index))
    with pytest.raises(ToolError):
        run_tool("make_it_pop", {}, ctx(edl, index))


def test_tool_schemas_are_ready_for_function_calling():
    names = {s["name"] for s in tool_schemas()}
    assert {"cut_silence", "remove_fillers", "add_captions", "set_aspect"} <= names
    assert all("input_schema" in s for s in tool_schemas())
