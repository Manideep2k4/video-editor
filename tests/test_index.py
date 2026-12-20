## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Silence parsing and filler detection
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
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
