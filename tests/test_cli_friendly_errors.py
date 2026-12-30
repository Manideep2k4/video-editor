## WHY: Missing/unreadable input and missing ffmpeg/ffprobe must exit 2 with one line, not tracebacks
## WHAT: Unit and CLI tests for editor.index / editor.agent friendly input/tool errors
## RAISES: assertion failures identify broken error contracts
## CHANGE HERE: Friendly-error cases; keep unrelated exceptions asserting raw raise
import json
import subprocess
from pathlib import Path

import pytest
from conftest import needs_ffmpeg

from editor.agent.__main__ import main as agent_main
from editor.cli_errors import one_line
from editor.index import pipeline
from editor.index.__main__ import main as index_main
from editor.index.schema import Word


def _err_lines(err: str) -> list[str]:
    return [ln for ln in err.splitlines() if ln.strip()]


def _assert_one_line_exit2(capsys) -> str:
    out, err = capsys.readouterr()
    assert "Traceback" not in err and "Traceback" not in out
    lines = _err_lines(err)
    assert lines and lines[-1].startswith("error: ")
    assert len(lines) == 1, f"expected single-line stderr, got: {lines}"
    return lines[0]


def _write_index(path: Path, duration: float = 10.0) -> Path:
    from editor.index import MediaIndex

    idx = MediaIndex(
        source_id="v1",
        duration_s=duration,
        words=[Word(w="hello", s=0.5, e=0.9)],
        silences=[],
    )
    path.write_text(idx.model_dump_json(), encoding="utf-8")
    return path


@needs_ffmpeg
@pytest.mark.parametrize("kind", ["missing", "zero_byte", "directory"])
def test_index_unreadable_input_is_one_line_exit_2(tmp_path, capsys, kind):
    target = tmp_path / "missing clip.mp4"
    if kind == "zero_byte":
        target.write_bytes(b"")
    elif kind == "directory":
        target = tmp_path

    rc = index_main([str(target), "--vad", "--no-cache"])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert "cannot read" in line


def test_index_missing_transcript_is_one_line_exit_2(tmp_path, capsys):
    missing_txt = tmp_path / "no transcript.txt"
    rc = index_main(["dummy.mp4", "--transcript", str(missing_txt)])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert "not found" in line or "cannot read" in line


def test_index_missing_ffprobe_is_friendly_exit_2(monkeypatch, tmp_path, capsys):
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    rc = index_main([str(tmp_path / "clip.mp4"), "--no-cache"])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert "PATH" in line and ("ffprobe" in line or "ffmpeg" in line)


@needs_ffmpeg
def test_index_missing_ffmpeg_binary_is_friendly_exit_2(gapped_video, monkeypatch, capsys):
    # VAD imports faster_whisper before invoking ffmpeg to decode audio.
    pytest.importorskip("faster_whisper")
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        first = str(cmd[0]) if isinstance(cmd, (list, tuple)) and cmd else str(cmd)
        if Path(first).stem.lower() == "ffmpeg":
            raise FileNotFoundError(2, "No such file or directory", first)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc = index_main([gapped_video, "--vad", "--no-cache"])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert line.startswith("error: ffmpeg") and "PATH" in line


def test_index_permission_error_is_friendly_exit_2(monkeypatch, tmp_path, capsys):
    def denied(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(pipeline, "probe_duration", denied)
    rc = index_main([str(tmp_path / "locked.mp4"), "--no-cache"])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert line.startswith("error: cannot read") and "Permission denied" in line


def test_agent_missing_index_is_one_line_exit_2(tmp_path, capsys):
    rc = agent_main(["cut the pauses", "--index", str(tmp_path / "nope.json")])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert "not found" in line


def test_agent_malformed_index_json_is_one_line_exit_2(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    rc = agent_main(["cut the pauses", "--index", str(bad)])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert "cannot parse index file" in line


def test_agent_unreadable_index_is_one_line_exit_2(tmp_path, monkeypatch, capsys):
    idx = _write_index(tmp_path / "idx.json")
    real_read = Path.read_text

    def fake_read(self, *args, **kwargs):
        if self == idx:
            raise PermissionError(13, "Permission denied", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read)
    rc = agent_main(["cut the pauses", "--index", str(idx)])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert "cannot read" in line


def test_agent_missing_video_is_one_line_exit_2_not_misleading_audio_only(tmp_path, capsys):
    idx = _write_index(tmp_path / "idx.json")
    missing_video = tmp_path / "gone.mp4"
    rc = agent_main([
        "make it vertical",
        "--index", str(idx),
        "--video", str(missing_video),
        "--render", str(tmp_path / "out.mp4"),
    ])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert "not found" in line and "audio only" not in line


def test_streams_probe_uses_json_not_ffmpeg8_csv(monkeypatch, tmp_path):
    import editor.agent.__main__ as agent_mod

    video = tmp_path / "clip.mp4"
    video.touch()
    formats = []

    def fake_run(cmd, *args, **kwargs):
        fmt = cmd[cmd.index("-of") + 1]
        formats.append(fmt)
        if fmt == "csv":
            # FFmpeg 8.x compact/csv writer appends item_sep to non-final rows
            # ("video,\naudio\n"), which whitespace-splitting misreads as "video,".
            stdout = "video,\naudio\n"
        elif fmt == "json":
            stdout = json.dumps({"streams": [{"codec_type": "video"}, {"codec_type": "audio"}]})
        else:
            raise AssertionError(f"unexpected ffprobe format {fmt!r}")
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert agent_mod._streams(str(video)) == (True, True)
    assert formats == ["json"]


def test_agent_unprobeable_video_is_one_line_exit_2_not_audio_only(tmp_path, monkeypatch, capsys):
    idx = _write_index(tmp_path / "idx.json")
    video = tmp_path / "corrupt.mp4"
    video.touch()

    def fake_run(cmd, *args, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr="moov atom not found\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc = agent_main([
        "cut the pauses",
        "--index", str(idx),
        "--video", str(video),
        "--render", str(tmp_path / "out.mp4"),
    ])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert "cannot read" in line and "moov atom not found" in line
    assert "audio only" not in line


def test_agent_missing_ffprobe_is_one_line_exit_2(tmp_path, monkeypatch, capsys):
    video = tmp_path / "clip.mp4"
    video.touch()
    monkeypatch.setattr(
        "editor.cli_errors.shutil.which",
        lambda name: None if name == "ffprobe" else f"/usr/bin/{name}",
    )
    rc = agent_main(["make it vertical", "--video", str(video)])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert "ffprobe" in line and "PATH" in line


def test_agent_missing_ffmpeg_on_render_is_one_line_exit_2(tmp_path, monkeypatch, capsys):
    video = tmp_path / "clip.mp4"
    video.touch()
    monkeypatch.setattr(
        "editor.cli_errors.shutil.which",
        lambda name: None if name == "ffmpeg" else f"/usr/bin/{name}",
    )
    rc = agent_main([
        "make it cinematic",
        "--video", str(video),
        "--render", str(tmp_path / "out.mp4"),
    ])
    assert rc == 2
    line = _assert_one_line_exit2(capsys)
    assert "ffmpeg" in line and "PATH" in line


def test_unrelated_bugs_still_raise(monkeypatch, tmp_path):
    import editor.agent.__main__ as agent_mod
    import editor.index.__main__ as index_mod

    def boom(*args, **kwargs):
        raise KeyError("unexpected internal bug")

    monkeypatch.setattr(index_mod, "build_index", boom)
    with pytest.raises(KeyError):
        index_main(["whatever.mp4", "--no-cache"])

    monkeypatch.setattr(agent_mod, "run_agent", boom)
    with pytest.raises(KeyError):
        agent_main(["cut the pauses"])


def test_ffmpeg_decode_bytes_repr_is_cleaned():
    from editor.cli_errors import friendly_error_message

    msg = friendly_error_message(
        RuntimeError(
            "ffmpeg could not decode audio: b'[out#0/f32le @ 0x1] foo\\n"
            "Error opening output files: Invalid argument\\n'"
        ),
        input_path="video_only.mp4",
    )
    assert msg is not None and "b'" not in msg and "\n" not in msg
    assert msg.endswith("Error opening output files: Invalid argument")


def test_one_line_helper_collapses_newlines():
    assert one_line("  first\n\tsecond   third\n") == "first second third"
    assert len(one_line("x" * 500, limit=50)) == 50
