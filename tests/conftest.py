import pytest

from editor.edl import Source, new_edl
from editor.index import MediaIndex
from editor.index.schema import Filler, Span, Word


@pytest.fixture
def source():
    return Source(id="v1", path="/tmp/v1.mp4", duration_s=20.0)


@pytest.fixture
def edl(source):
    return new_edl([source])


@pytest.fixture
def index():
    words = [
        Word(w="So", s=1.0, e=1.2),
        Word(w="um", s=1.3, e=1.5),
        Word(w="today", s=1.6, e=2.0),
        Word(w="we", s=2.1, e=2.2),
        Word(w="build", s=2.3, e=2.7),
        Word(w="this", s=8.0, e=8.3),
        Word(w="works", s=8.4, e=8.8),
    ]
    return MediaIndex(
        source_id="v1",
        duration_s=20.0,
        words=words,
        silences=[Span(s=3.0, e=7.5), Span(s=10.0, e=10.3)],
        fillers=[Filler(s=1.3, e=1.5, type="um")],
    )
