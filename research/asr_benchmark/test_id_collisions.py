"""Tests for FLEURS (lang, id) collision handling in run_groq.py and score.py.

Runs offline in the main venv: uses tmp_path only, never calls Groq, never reads .env.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_groq
import score


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_run_groq_resume_keys_include_lang_and_refs_dedupe_by_wav(tmp_path: Path) -> None:
    refs = [
        {"id": "1978", "lang": "te", "config": "te_in", "wav": "te_in/1978.wav", "raw_transcription": "ఒకటి", "transcription": "ఒకటి"},
        {"id": "1978", "lang": "hi", "config": "hi_in", "wav": "hi_in/1978.wav", "raw_transcription": "एक", "transcription": "एक"},
        # Duplicate wav row in references.jsonl (same wav, updated text -> last wins).
        {"id": "1978", "lang": "hi", "config": "hi_in", "wav": "hi_in/1978.wav", "raw_transcription": "एक", "transcription": "एक"},
    ]
    deduped = run_groq.dedupe_refs_by_wav(refs)
    assert len(deduped) == 2  # two distinct wavs kept despite shared numeric id
    assert {r["lang"] for r in deduped} == {"te", "hi"}

    # Only the Telugu clip is cached (what legacy bare-id resume produced).
    out = tmp_path / "runs.jsonl"
    _write_jsonl(out, [
        {"id": "1978", "lang": "te", "model": "whisper-large-v3", "condition": "forced", "text": "ఒకటి"},
    ])
    with out.open("a", encoding="utf-8") as f:
        f.write('{"id": "999", "lang": "hi", "mod')  # torn trailing line ignored

    done = run_groq.load_done_keys(out)
    assert done == {("te", "1978", "whisper-large-v3", "forced")}
    # Legacy row migrates cleanly: Telugu cell is skipped, Hindi cell is NOT shadowed.
    te_cell = run_groq.cell_key("te", "1978", "whisper-large-v3", "forced")
    hi_cell = run_groq.cell_key("hi", "1978", "whisper-large-v3", "forced")
    assert te_cell in done
    assert hi_cell not in done
    assert te_cell != hi_cell
    # int vs str ids and (lang, id, model, condition) field order are stable.
    assert run_groq.cell_key("hi", 1978, "m", "auto") == ("hi", "1978", "m", "auto")


def test_score_py_shared_numeric_id_across_te_and_hi(tmp_path: Path) -> None:
    # Same numeric FLEURS id 1978 exists in both te_in and hi_in with different audio.
    # Order matters: hi rows come after te rows, which previously overwrote refs["1978"].
    refs = [
        {
            "id": "1978", "lang": "te", "config": "te_in", "wav": "te_in/1978.wav",
            "raw_transcription": "చిన్న పుస్తకం.", "transcription": "చిన్న పుస్తకం",
        },
        {
            "id": "1978", "lang": "hi", "config": "hi_in", "wav": "hi_in/1978.wav",
            "raw_transcription": "छोटी किताब।", "transcription": "छोटी किताब",
        },
        # Duplicate wav row for hi (identical content).
        {
            "id": "1978", "lang": "hi", "config": "hi_in", "wav": "hi_in/1978.wav",
            "raw_transcription": "छोटी किताब।", "transcription": "छोटी किताब",
        },
        {
            "id": "200", "lang": "te", "config": "te_in", "wav": "te_in/200.wav",
            "raw_transcription": "నీలం రంగు", "transcription": "నీలం రంగు",
        },
    ]
    _write_jsonl(tmp_path / "references.jsonl", refs)

    runs = []
    # Perfect transcripts for both te/1978 and hi/1978 across all three conditions:
    # each must score 0 WER against its own language's reference (n=1 per language,
    # never merged into one clip or scored against the other language's reference).
    for lang, text in (("te", "చిన్న పుస్తకం"), ("hi", "छोटी किताब")):
        for cond in ("auto", "allowlist", "forced"):
            runs.append({
                "id": "1978", "lang": lang, "model": "whisper-large-v3",
                "condition": cond, "text": text,
                "detected_language": lang, "used_language": lang,
            })
    # Second te clip (all 3 conditions) to verify n counts distinct (lang, id) clips.
    for cond in ("auto", "allowlist", "forced"):
        runs.append({
            "id": "200", "lang": "te", "model": "whisper-large-v3",
            "condition": cond, "text": "నీలం రంగు",
            "detected_language": "te", "used_language": "te",
        })
    _write_jsonl(tmp_path / "runs.jsonl", runs)

    out = tmp_path / "out"
    for ref_mode in ("raw", "normalised"):
        rc = score.main(["--data", str(tmp_path), "--out", str(out), "--reference", ref_mode])
        assert rc == 0
        summary = json.loads((out / "results.json").read_text(encoding="utf-8"))

        te_cell = summary["cells"]["whisper-large-v3|forced|te"]
        hi_cell = summary["cells"]["whisper-large-v3|forced|hi"]
        assert te_cell == {"n": 2, "wer": 0.0, "cer": 0.0}
        assert hi_cell == {"n": 1, "wer": 0.0, "cer": 0.0}

        # Paired table (complete clips across auto/allowlist/forced): te has 2, hi has 1.
        complete = summary["complete_clips"]
        assert complete.get("te") == 2
        assert complete.get("hi") == 1
        paired = {(r["lang"], r["condition"]): r for r in summary["paired"]}
        assert paired[("te", "forced")]["n"] == 2 and paired[("te", "forced")]["wer"] == 0.0
        assert paired[("hi", "forced")]["n"] == 1 and paired[("hi", "forced")]["wer"] == 0.0


def test_score_py_wrong_language_hypothesis_is_penalised(tmp_path: Path) -> None:
    # Cross-check that 0 WER above comes from matching the right reference, not from
    # empty comparisons: feeding Telugu text to the Hindi (lang, id) yields high WER.
    refs = [
        {"id": "55", "lang": "te", "config": "te_in", "wav": "te_in/55.wav", "raw_transcription": "అద్దం", "transcription": "అద్దం"},
        {"id": "55", "lang": "hi", "config": "hi_in", "wav": "hi_in/55.wav", "raw_transcription": "पेड़", "transcription": "पेड़"},
    ]
    _write_jsonl(tmp_path / "references.jsonl", refs)
    _write_jsonl(tmp_path / "runs.jsonl", [
        {"id": "55", "lang": "te", "model": "whisper-large-v3", "condition": "forced", "text": "అద్దం"},
        {"id": "55", "lang": "hi", "model": "whisper-large-v3", "condition": "forced", "text": "అద్దం"},
    ])
    out = tmp_path / "out"
    assert score.main(["--data", str(tmp_path), "--out", str(out), "--reference", "raw"]) == 0
    summary = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert summary["cells"]["whisper-large-v3|forced|te"]["wer"] == 0.0
    assert summary["cells"]["whisper-large-v3|forced|hi"]["wer"] > 50.0
    # Only 1 row per language even though numeric id is shared (never merged).
    assert summary["cells"]["whisper-large-v3|forced|hi"]["n"] == 1


def test_importing_run_groq_does_not_open_env_or_load_asr_client(tmp_path: Path) -> None:
    # Isolated interpreter (-I ignores PYTHONPATH): guard builtins.open to prove
    # importing run_groq never opens any .env* file or imports editor's ASR client.
    code = (
        "import builtins, os, sys\n"
        "opened = []\n"
        "_real_open = builtins.open\n"
        "def _guard(file, *a, **k):\n"
        "    if os.path.basename(str(file)).startswith('.env'):\n"
        "        opened.append(str(file))\n"
        "    return _real_open(file, *a, **k)\n"
        "builtins.open = _guard\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import run_groq\n"
        "assert not opened, f'.env opened on import: {opened}'\n"
        "assert 'editor.index.asr_groq' not in sys.modules\n"
        "assert run_groq.cell_key('te', 1, 'm', 'c') != run_groq.cell_key('hi', 1, 'm', 'c')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code, str(ROOT)],
        cwd=str(tmp_path),
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
