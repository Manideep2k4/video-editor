## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Caption length, transcript gap and Whisper loop cleanup
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
from editor.index import MediaIndex, Word
from editor.index.pipeline import transcript_gap
from editor.index.schema import Span
from editor.tools import ToolContext, run_tool
from editor.edl import Source, new_edl


def test_captions_never_outstay_max_on_screen():
    idx = MediaIndex(source_id="v1", duration_s=60, words=[Word(w="hi", s=5.0, e=55.0)])
    edl = new_edl([Source(id="v1", path="a.mp4", duration_s=60)])
    patch = run_tool("add_captions", {}, ToolContext(edl=edl, indexes={"v1": idx}))
    assert patch.ops[0].captions[0].end == 9.0


def test_transcript_gap_flags_sound_after_the_last_word():
    idx = MediaIndex(source_id="v1", duration_s=60, words=[Word(w="a", s=1, e=2)],
                     silences=[Span(s=30, e=40)])
    last, sound = transcript_gap(idx)
    assert last == 2 and round(sound) == 48
    idx.silences = [Span(s=3, e=59)]
    assert transcript_gap(idx) is None


def test_clean_words_removes_whisper_loops_but_keeps_normal_speech():
    from editor.index.pipeline import clean_words

    def ws(*tokens):
        return [Word(w=t, s=i, e=i + 0.5) for i, t in enumerate(tokens)]

    assert [w.w for w in clean_words(ws("a", "a", "a", "a", "a", "a", "b"))] == ["a", "a", "a", "b"]
    out = [w.w for w in clean_words(ws("go", "ఆ", "ఆ", "ఆ", "ఆ", "ఆ", "ఆ", "now"))]
    assert out == ["go", "ఆ", "ఆ", "ఆ", "now"]
    loop = [w.w for w in clean_words(ws("x", "move", "back", "move", "back", "move", "back", "move", "back", "end"))]
    assert loop == ["x", "move", "back", "move", "back", "end"]
    assert [w.w for w in clean_words(ws("hello", "no", "no", "thanks"))] == ["hello", "no", "no", "thanks"]
    assert [w.w for w in clean_words(ws("ok", "x" * 40, "fine"))] == ["ok", "fine"]
