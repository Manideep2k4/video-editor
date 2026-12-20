## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Local transcriber, index build and index CLI
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import json
from types import SimpleNamespace as NS

import pytest

from editor.index import FasterWhisperTranscriber, MediaIndex, build_index
from editor.index.asr import VERBATIM_PROMPT
from editor.index.__main__ import main

from conftest import needs_ffmpeg


class FakeModel:
    """Stands in for faster_whisper.WhisperModel; records how it was called."""

    def __init__(self):
        self.kwargs = None

    def transcribe(self, path, **kwargs):
        self.kwargs = kwargs
        segments = [
            NS(
                words=[
                    NS(word=" So", start=0.5, end=0.8),
                    NS(word=" um", start=0.9, end=1.1),
                    NS(word="  ", start=1.1, end=1.2),  # blank, dropped
                    NS(word=" today", start=1.3, end=1.3),  # zero length, clamped
                ]
            ),
            NS(words=None),
        ]
        return iter(segments), NS(language="en")


def test_transcriber_converts_and_cleans_words():
    model = FakeModel()
    words = FasterWhisperTranscriber(model=model).transcribe("x.mp4")
    assert [(w.w, w.s) for w in words] == [("So", 0.5), ("um", 0.9), ("today", 1.3)]
    assert words[2].e > words[2].s


def test_transcriber_requests_word_timestamps_vad_and_filler_prompt():
    model = FakeModel()
    FasterWhisperTranscriber(model=model, language="en").transcribe("x.mp4")
    assert model.kwargs["word_timestamps"] is True
    assert model.kwargs["vad_filter"] is True
    assert model.kwargs["language"] == "en"
    assert model.kwargs["initial_prompt"] == VERBATIM_PROMPT

    model = FakeModel()
    FasterWhisperTranscriber(model=model, keep_fillers=False).transcribe("x.mp4")
    assert model.kwargs["initial_prompt"] is None


@needs_ffmpeg
def test_build_index_end_to_end_with_a_fake_transcriber(gapped_video):
    idx = build_index("v1", gapped_video, FasterWhisperTranscriber(model=FakeModel()))
    assert idx.duration_s == pytest.approx(6.0, abs=0.2)
    assert [f.type for f in idx.fillers] == ["um"]
    assert len(idx.silences) == 1
    assert idx.silences[0].s == pytest.approx(2.0, abs=0.15)
    assert idx.silences[0].e == pytest.approx(4.0, abs=0.15)


@needs_ffmpeg
def test_cli_prints_an_index_that_the_api_accepts(gapped_video, capsys):
    assert main([gapped_video, "--source-id", "clip"]) == 0
    index = MediaIndex(**json.loads(capsys.readouterr().out))
    assert index.source_id == "clip"
    assert index.words == []
    assert len(index.silences) == 1


@needs_ffmpeg
def test_cli_writes_a_file(gapped_video, tmp_path):
    out = tmp_path / "idx.json"
    main([gapped_video, "-o", str(out)])
    assert MediaIndex(**json.loads(out.read_text())).silences
