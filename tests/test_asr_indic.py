## WHY: Lock down the IndicConformer subprocess transcriber without model, GPU or network
## WHAT: Tests span merge/split, approximate word timing, worker errors and CLI cache params
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching IndicTranscriber behaviour
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from editor.index import cache as cache_mod
from editor.index import vad
from editor.index.asr_indic import IndicTranscriber
from editor.index.schema import Span

FAKE_WORKER = r'''
import argparse
import json
import sys
import wave
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--lang", required=True)
ap.add_argument("--decoder", default="ctc")
ap.add_argument("--manifest", required=True)
args = ap.parse_args()

s = args.manifest.strip()
wavs = json.loads(s if s.startswith("[") else Path(args.manifest).read_text(encoding="utf-8"))
durs = []
for w in wavs:
    with wave.open(w, "rb") as wf:
        durs.append(wf.getnframes() / float(wf.getframerate()))

here = Path(__file__).resolve().parent
cfg_file = here / "canned.json"
cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}

with (here / "calls.jsonl").open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({
        "lang": args.lang,
        "decoder": args.decoder,
        "wavs": wavs,
        "durations": durs,
    }, ensure_ascii=False) + "\n")

if cfg.get("fail"):
    sys.stderr.write("simulated worker boom\n")
    sys.exit(3)

if cfg.get("garbage_stdout"):
    sys.stdout.write("this is not json\n")
    sys.exit(0)

texts = cfg.get("texts", {})
default_text = cfg.get("default_text", "word")
results = [{"wav": w, "text": texts.get(str(i), default_text)} for i, w in enumerate(wavs)]
if cfg.get("reverse_results"):
    results = list(reversed(results))
print(json.dumps({"results": results, "device": "cpu", "elapsed_s": 0.001}, ensure_ascii=False))
'''


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    script = tmp_path / "fake_indic_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    cmd = [sys.executable, str(script)]

    def set_cfg(**kw):
        (tmp_path / "canned.json").write_text(json.dumps(kw, ensure_ascii=False), encoding="utf-8")

    def mock_audio(duration_s: float, spans: list[tuple[float, float]]):
        np = pytest.importorskip("numpy")

        audio = np.zeros(round(duration_s * vad.SAMPLE_RATE), dtype=np.float32)
        monkeypatch.setattr(vad, "_decode_audio", lambda path, ffmpeg="ffmpeg": audio)
        monkeypatch.setattr(
            vad, "detect_speech_spans",
            lambda path, **kw: [Span(s=s, e=e) for s, e in spans],
        )

    def calls() -> list[dict]:
        p = tmp_path / "calls.jsonl"
        if not p.is_file():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]

    return SimpleNamespace(cmd=cmd, set_cfg=set_cfg, mock_audio=mock_audio, calls=calls, tmp=tmp_path)


def test_words_monotonic_inside_span_lang_set_and_temp_cleaned(fake_env):
    fake_env.mock_audio(20.0, [(2.0, 8.0)])
    fake_env.set_cfg(default_text="చిన్న పుస్తకం ఉంది", reverse_results=True)
    t = IndicTranscriber("te", decoder="ctc", worker_cmd=fake_env.cmd)

    words = t.transcribe("input.mp4")
    assert [w.w for w in words] == ["చిన్న", "పుస్తకం", "ఉంది"]
    assert all(w.lang == "te" for w in words)
    assert words[0].s == pytest.approx(2.0)
    assert words[-1].e == pytest.approx(8.0)
    for i, w in enumerate(words):
        assert 2.0 - 1e-9 <= w.s < w.e <= 8.0 + 1e-9
        assert w.e - w.s >= 0.02 - 1e-9
        if i:
            assert words[i - 1].e <= w.s

    # Worker was called once with --lang te --decoder ctc and the manifest of temp wavs.
    calls = fake_env.calls()
    assert len(calls) == 1
    assert calls[0]["lang"] == "te" and calls[0]["decoder"] == "ctc"
    assert len(calls[0]["wavs"]) == 1
    # Temp wavs and their temp directory are deleted afterwards.
    assert not Path(calls[0]["wavs"][0]).exists()
    assert not Path(calls[0]["wavs"][0]).parent.exists()


def test_timing_proportional_to_normalised_token_length_with_floor(fake_env):
    fake_env.mock_audio(10.0, [(0.0, 6.0)])
    fake_env.set_cfg(default_text="a bbbb ccc")
    words = IndicTranscriber("hi", decoder="rnnt", worker_cmd=fake_env.cmd).transcribe("v.mp4")
    assert [w.lang for w in words] == ["hi", "hi", "hi"]
    durs = [w.e - w.s for w in words]
    # Lengths are 1, 4, 3 -> middle word longest, last next, first shortest; all >= 0.02 s.
    assert durs[0] < durs[2] < durs[1]
    assert all(d >= 0.02 for d in durs)
    assert fake_env.calls()[0]["durations"] == pytest.approx([6.0], abs=1e-3)


def test_min_word_floor_respected_for_short_piece(fake_env):
    fake_env.mock_audio(10.0, [(1.0, 1.5)])  # 0.5 s piece, 5 words -> 0.1 s each >= 0.02 s floor
    fake_env.set_cfg(default_text="one two three four five")
    words = IndicTranscriber("te", worker_cmd=fake_env.cmd).transcribe("v.mp4")
    assert len(words) == 5
    for w in words:
        assert w.e - w.s >= 0.02 - 1e-9
        assert 1.0 - 1e-9 <= w.s < w.e <= 1.5 + 1e-9


def test_long_spans_split_into_equal_pieces_at_most_20s(fake_env):
    # 45 s continuous span -> 3 equal 15 s pieces (all <= 20 s, none merged across >20 s).
    fake_env.mock_audio(60.0, [(0.0, 45.0)])
    fake_env.set_cfg(default_text="hello world")
    words = IndicTranscriber("te", worker_cmd=fake_env.cmd).transcribe("v.mp4")
    calls = fake_env.calls()
    assert len(calls) == 1  # one worker call for all pieces
    assert len(calls[0]["durations"]) == 3
    assert all(d <= 20.0 + 1e-6 for d in calls[0]["durations"])
    assert all(abs(d - 15.0) < 1e-3 for d in calls[0]["durations"])
    assert words[0].s == pytest.approx(0.0)
    assert words[-1].e == pytest.approx(45.0)
    # Monotonic across piece boundaries too.
    for a, b in itertools.pairwise(words):
        assert a.e <= b.s


def test_merge_rule_gap_threshold_and_20s_cap(fake_env):
    # Gap 0.2 s (< 0.3) merges (0,2)+(2.2,5) -> (0,5); gap 0.31 s stays separate.
    fake_env.mock_audio(40.0, [(0.0, 2.0), (2.2, 5.0), (5.31, 8.0)])
    fake_env.set_cfg(default_text="hello world")
    IndicTranscriber("te", worker_cmd=fake_env.cmd).transcribe("v.mp4")
    durs = fake_env.calls()[0]["durations"]
    assert len(durs) == 2
    assert durs[0] == pytest.approx(5.0, abs=1e-3)
    assert durs[1] == pytest.approx(2.69, abs=1e-3)

    # Two close spans whose merged length would exceed 20 s are NOT merged.
    (fake_env.tmp / "calls.jsonl").unlink()
    fake_env.mock_audio(40.0, [(0.0, 12.0), (12.1, 25.0)])
    IndicTranscriber("te", worker_cmd=fake_env.cmd).transcribe("v.mp4")
    durs = fake_env.calls()[0]["durations"]
    assert len(durs) == 2
    assert durs[0] == pytest.approx(12.0, abs=1e-3)
    assert durs[1] == pytest.approx(12.9, abs=1e-3)


def test_empty_transcriptions_skipped_and_no_speech_returns_empty(fake_env):
    fake_env.mock_audio(10.0, [(0.0, 2.0), (3.0, 5.0)])
    fake_env.set_cfg(texts={"0": "", "1": "బాగుంది"})
    words = IndicTranscriber("te", worker_cmd=fake_env.cmd).transcribe("v.mp4")
    assert [w.w for w in words] == ["బాగుంది"]
    assert words[0].lang == "te"
    assert words[0].s >= 3.0 - 1e-9 and words[-1].e <= 5.0 + 1e-9

    fake_env.mock_audio(10.0, [])
    assert IndicTranscriber("te", worker_cmd=fake_env.cmd).transcribe("v.mp4") == []


def test_unsupported_language_and_decoder_raise():
    for bad in ("en", "ta", "kn", "fr", "", None):
        with pytest.raises(ValueError, match="not benchmarked"):
            IndicTranscriber(bad, worker_cmd=["unused"])
    with pytest.raises(ValueError):
        IndicTranscriber("te", decoder="beam", worker_cmd=["unused"])
    # Both supported languages construct cleanly via worker_cmd hook.
    assert IndicTranscriber("hi", decoder="rnnt", worker_cmd=["unused"]).language == "hi"


def test_missing_python_gives_clear_venv_indic_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no ./.venv-indic here
    monkeypatch.delenv("EDITOR_INDIC_PYTHON", raising=False)

    with pytest.raises(RuntimeError) as exc_info:
        IndicTranscriber("te")
    msg = str(exc_info.value)
    assert ".venv-indic" in msg and "python -m venv .venv-indic" in msg

    with pytest.raises(RuntimeError, match="venv-indic"):
        IndicTranscriber("te", python=str(tmp_path / "does-not-exist" / "python.exe"))

    monkeypatch.setenv("EDITOR_INDIC_PYTHON", str(tmp_path / "missing-python"))
    with pytest.raises(RuntimeError, match="venv-indic"):
        IndicTranscriber("te")

    # worker_cmd test hook replaces the subprocess command, so no venv python is needed.
    assert IndicTranscriber("te", worker_cmd=["fake"]).worker_cmd == ["fake"]


def test_python_defaults_env_then_dot_venv_indic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    venv_py = tmp_path / ".venv-indic" / "Scripts" / "python.exe"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_bytes(b"")
    monkeypatch.delenv("EDITOR_INDIC_PYTHON", raising=False)
    assert Path(IndicTranscriber("te").python) == venv_py.resolve()

    monkeypatch.setenv("EDITOR_INDIC_PYTHON", sys.executable)
    assert Path(IndicTranscriber("hi").python) == Path(sys.executable)


def test_worker_failure_and_bad_json_raise_runtimeerror_and_clean_temp(fake_env):
    fake_env.mock_audio(10.0, [(0.0, 4.0)])
    fake_env.set_cfg(fail=True)
    with pytest.raises(RuntimeError, match="simulated worker boom"):
        IndicTranscriber("te", worker_cmd=fake_env.cmd).transcribe("v.mp4")
    recorded = fake_env.calls()[0]["wavs"]
    assert not Path(recorded[0]).exists()
    assert not Path(recorded[0]).parent.exists()

    fake_env.set_cfg(garbage_stdout=True)
    with pytest.raises(RuntimeError, match="JSON"):
        IndicTranscriber("te", worker_cmd=fake_env.cmd).transcribe("v.mp4")


def test_cli_indic_language_validation_and_distinct_cache_params(monkeypatch, tmp_path):
    import editor.index.__main__ as cli
    from editor.index import pipeline

    seen_params: list[dict] = []
    built: list[object] = []

    class FakeIndic:
        def __init__(self, language, decoder="ctc", python=None):
            built.append((language, decoder, python))

        def transcribe(self, path):
            return []

    monkeypatch.setattr(cli, "IndicTranscriber", FakeIndic)
    monkeypatch.setattr(cli, "GroqTranscriber", lambda **kw: object())
    monkeypatch.setattr(cli, "FasterWhisperTranscriber", lambda *a, **kw: object())

    def fake_build(*args, **kwargs):
        seen_params.append(kwargs["cache_params"])
        return SimpleNamespace(words=[], silences=[], model_dump_json=lambda **_: "{}")

    monkeypatch.setattr(cli, "build_index", fake_build)
    monkeypatch.setattr(pipeline, "transcript_gap", lambda _: None)

    # --engine indic without a valid te/hi --language fails clearly without building anything.
    for bad_extra in ([], ["--language", "en"], ["--language", "ta"]):
        rc = cli.main(["v.mp4", "--asr", "--engine", "indic", *bad_extra, "-o", str(tmp_path / "x.json")])
        assert rc != 0
    assert built == []
    assert seen_params == []

    # Valid indic runs record engine/decoder/language in asr_params and honour --indic-python.
    assert cli.main([
        "v.mp4", "--asr", "--engine", "indic", "--language", "te", "--decoder", "rnnt",
        "--indic-python", sys.executable, "-o", str(tmp_path / "indic.json"),
    ]) == 0
    assert built == [("te", "rnnt", sys.executable)]

    assert cli.main([
        "v.mp4", "--asr", "--engine", "groq", "--language", "te", "-o", str(tmp_path / "groq.json"),
    ]) == 0
    assert cli.main([
        "v.mp4", "--asr", "--language", "te", "-o", str(tmp_path / "local.json"),
    ]) == 0

    keys = [
        cache_mod.make_key(media_hash="same-media", stage="asr", params=p["asr"])
        for p in seen_params
    ]
    assert len(set(keys)) == len(keys) == 3
    indic_asr = seen_params[0]["asr"]
    assert indic_asr["engine"] == "indic"
    assert indic_asr["decoder"] == "rnnt"
    assert indic_asr["language"] == "te"


def test_manifest_written_to_file_for_2000_pieces_keeps_argv_short(monkeypatch):
    import subprocess

    import numpy as np

    import editor.index.asr_indic as mod
    from editor.index.indic_worker import _read_manifest

    # 2000 long piece paths would produce ~160 KB of inline JSON (way over the
    # Windows 32K command-line limit); via a manifest file argv stays tiny.
    windows = [(i * 0.01, i * 0.01 + 0.009) for i in range(2000)]
    monkeypatch.setattr(mod.vad, "_decode_audio", lambda path: np.zeros(20 * 16000, dtype=np.float32))
    monkeypatch.setattr(mod.vad, "detect_speech_spans", lambda path: [Span(s=0.0, e=20.0)])
    monkeypatch.setattr(mod, "_plan_pieces", lambda spans, audio_s: windows)
    monkeypatch.setattr(mod, "_write_piece_wav", lambda p, samples, sr: Path(p).write_bytes(b"RIFF"))

    seen = {}

    def fake_run(cmd, **kw):
        m_arg = cmd[cmd.index("--manifest") + 1]
        assert not m_arg.strip().startswith("[")  # file path, not inline JSON
        m_path = Path(m_arg)
        assert m_path.is_file() and m_path.name == "manifest.json"
        wavs = json.loads(m_path.read_text(encoding="utf-8"))
        # Real worker manifest reader must accept the same file path.
        assert _read_manifest(m_arg) == wavs
        seen.update(
            wav_count=len(wavs),
            unique=len(set(wavs)),
            manifest_chars=len(m_path.read_text(encoding="utf-8")),
            argv_chars=sum(len(str(a)) for a in cmd),
            argv_count=len(cmd),
        )
        return subprocess.CompletedProcess(cmd, 0, stdout='{"results": []}', stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    t = IndicTranscriber("te", decoder="ctc", worker_cmd=["fake-worker"])
    assert t.transcribe("input.mp4") == []
    assert seen["wav_count"] == seen["unique"] == 2000
    assert seen["manifest_chars"] > 50_000  # proves inline JSON would exceed argv limits
    assert seen["argv_count"] < 20
    assert seen["argv_chars"] < 2000
