## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Silence parsing and filler detection
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import pytest

from editor.index import detect_fillers, parse_silencedetect
from editor.index.schema import Word

SAMPLE = """
[silencedetect @ 0x1] silence_start: 1.5
[silencedetect @ 0x1] silence_end: 3.25 | silence_duration: 1.75
[silencedetect @ 0x1] silence_start: 8.0
[silencedetect @ 0x1] silence_end: 9.5 | silence_duration: 1.5
[silencedetect @ 0x1] silence_start: 18.0
"""


def test_parse_silencedetect_including_trailing_silence():
    spans = parse_silencedetect(SAMPLE, duration_s=20.0)
    assert [(s.s, s.e) for s in spans] == [(1.5, 3.25), (8.0, 9.5), (18.0, 20.0)]


def test_parse_silencedetect_clamps_negative_start():
    spans = parse_silencedetect(
        "silence_start: -0.002\nsilence_end: 1.0 | silence_duration: 1.0", 5.0
    )
    assert spans[0].s == 0.0


def test_detect_fillers_ignores_punctuation_and_case():
    words = [Word(w="Um,", s=0, e=0.2), Word(w="hello", s=0.3, e=0.6), Word(w="UH", s=0.7, e=0.9)]
    assert [(f.type, f.s) for f in detect_fillers(words)] == [("um", 0), ("uh", 0.7)]


@pytest.mark.parametrize(
    "argv,expected",
    [
        (["v.mp4", "--asr", "--engine", "groq", "--languages", "te,hi,en"], 10.0),
        (["v.mp4", "--asr", "--engine", "groq", "--languages", "hi"], 25.0),
        (["v.mp4", "--asr", "--engine", "groq"], 25.0),
        (["v.mp4", "--asr", "--engine", "groq", "--languages", "te,hi", "--chunk-s", "0"], None),
    ],
)
def test_groq_default_chunk_length(monkeypatch, tmp_path, argv, expected):
    import editor.index.__main__ as cli
    from editor.index import MediaIndex

    seen = {}

    def fake_transcriber(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr("editor.llm.dotenv.load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "GroqTranscriber", fake_transcriber)
    monkeypatch.setattr(
        cli, "build_index",
        lambda *a, **kw: MediaIndex(source_id="main", duration_s=10.0),
    )
    assert cli.main(argv + ["-o", str(tmp_path / "out.json")]) == 0
    assert seen["chunk_s"] == expected
