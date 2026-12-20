## WHY: Share stable EDL/index fixtures across the suite
## WHAT: Builds small sample models and blocks real .env reads in tests
## RAISES: fixture setup errors if sample data becomes invalid
## CHANGE HERE: Shared fixtures only; keep them tiny
import os

os.environ["EDITOR_SKIP_DOTENV"] = "1"  # tests must not read a developer's real .env
import shutil
import subprocess

import pytest

from editor.edl import Source, new_edl
from editor.index import MediaIndex
from editor.index.schema import Filler, Span, Word


needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed"
)


@pytest.fixture
def gapped_video(tmp_path):
    """6 s test video whose audio is a tone, silent from 2 s to 4 s."""
    path = tmp_path / "gapped.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=6,volume=0:enable='between(t,2,4)'",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
        capture_output=True,
    )
    return str(path)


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
