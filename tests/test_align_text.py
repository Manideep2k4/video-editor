## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Supplied-transcript parsing, NFC alignment, interpolation and CLI flag
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
from types import SimpleNamespace

import pytest

from editor.index.align_text import align_transcript, normalise_token, parse_transcript
from editor.index.schema import Word


def _w(text, s, e):
    return Word(w=text, s=s, e=e)


def test_identical_text_uses_asr_timings():
    asr = [_w("one", 0.0, 0.2), _w("two", 0.2, 0.4), _w("three", 0.4, 0.7)]
    out, matched = align_transcript(asr, ["one", "two", "three"])
    assert matched == 3
    assert [(w.w, w.s, w.e) for w in out] == [
        ("one", 0.0, 0.2),
        ("two", 0.2, 0.4),
        ("three", 0.4, 0.7),
    ]


def test_one_substituted_word_is_kept_and_timed_between_neighbours():
    asr = [_w("one", 0.0, 0.2), _w("bad", 0.2, 0.4), _w("three", 0.4, 0.7)]
    out, matched = align_transcript(asr, ["one", "good", "three"])
    assert matched == 2
    assert [w.w for w in out] == ["one", "good", "three"]
    assert out[0].e <= out[1].s <= out[1].e <= out[2].s


def test_missing_word_drops_extra_asr_word():
    asr = [_w("one", 0.0, 0.2), _w("gone", 0.2, 0.4), _w("three", 0.4, 0.7)]
    out, matched = align_transcript(asr, ["one", "three"])
    assert matched == 2
    assert [w.w for w in out] == ["one", "three"]
    assert out[1].s == 0.4


def test_inserted_word_is_interpolated():
    asr = [_w("one", 0.0, 0.2), _w("three", 0.4, 0.7)]
    out, matched = align_transcript(asr, ["one", "new", "three"])
    assert matched == 2
    assert [w.w for w in out] == ["one", "new", "three"]
    assert 0.2 <= out[1].s < out[1].e <= 0.4


def test_telugu_and_devanagari_punctuation_variants_match():
    assert normalise_token("నమస్కారం,") == normalise_token("నమస్కారం")
    assert normalise_token("नमस्ते!") == normalise_token("नमस्ते")
    asr = [_w("నమస్కారం", 0.0, 0.3), _w("नमस्ते", 0.3, 0.6)]
    out, matched = align_transcript(asr, ["నమస్కారం,", "नमस्ते!"])
    assert matched == 2
    assert [w.w for w in out] == ["నమస్కారం,", "नमस्ते!"]


def test_srt_parsing_skips_indexes_and_timestamps():
    srt = (
        "1\n00:00:00,000 --> 00:00:01,000\nనమస్కారం <i>friend</i>\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nनमस्ते\n"
    )
    assert parse_transcript(srt, is_srt=True) == ["నమస్కారం", "friend", "नमस्ते"]


def test_empty_transcript_raises():
    with pytest.raises(ValueError):
        parse_transcript("")
    with pytest.raises(ValueError):
        parse_transcript("1\n00:00 --> 00:01\n", is_srt=True)
    with pytest.raises(ValueError):
        align_transcript([_w("a", 0.0, 0.2)], [])


def _cli(monkeypatch, words):
    import editor.index.__main__ as cli
    import editor.index.pipeline as pipeline

    fake = SimpleNamespace(
        words=words, silences=[], model_dump_json=lambda **_: "{}"
    )
    monkeypatch.setattr(cli, "build_index", lambda *a, **k: fake)
    monkeypatch.setattr(pipeline, "transcript_gap", lambda _: None)
    return cli, fake


def test_cli_flag_applies_transcript_and_reports_match(tmp_path, capsys, monkeypatch):
    cli, fake = _cli(monkeypatch, [_w("one", 0.0, 0.2), _w("two", 0.2, 0.4)])
    script = tmp_path / "words.txt"
    script.write_text("one two", encoding="utf-8")
    out = tmp_path / "index.json"
    assert cli.main(["v.mp4", "--transcript", str(script), "-o", str(out)]) == 0
    assert "transcript: 2/2 words matched ASR (100%)" in capsys.readouterr().err
    assert [w.w for w in fake.words] == ["one", "two"]

    capsys.readouterr()
    assert cli.main(["v.mp4", "-o", str(out)]) == 0
    assert "transcript:" not in capsys.readouterr().err


def test_cli_warns_when_match_is_low(tmp_path, capsys, monkeypatch):
    cli, _ = _cli(monkeypatch, [_w("one", 0.0, 0.2), _w("two", 0.2, 0.4)])
    script = tmp_path / "words.srt"
    script.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nx\n\n2\n00:00:01,000 --> 00:00:02,000\ny\n",
        encoding="utf-8",
    )
    assert cli.main(["v.mp4", "--transcript", str(script), "-o", str(tmp_path / "i.json")]) == 0
    assert "WARNING: transcript may not match the audio" in capsys.readouterr().err
