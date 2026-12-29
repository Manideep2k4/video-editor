"""Unit tests for score_indic.py pairing and metric math (no model downloads)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import score_indic


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_paired_scoring_uses_exact_whisper_forced_ids(tmp_path: Path) -> None:
    refs = [
        {"id": "t1", "lang": "te", "config": "te_in", "wav": "te_in/t1.wav", "raw_transcription": "నేను వెళ్తున్నాను.", "transcription": "నేను వెళ్తున్నాను"},
        {"id": "t2", "lang": "te", "config": "te_in", "wav": "te_in/t2.wav", "raw_transcription": "ఇది రెండో వాక్యం", "transcription": "ఇది రెండో వాక్యం"},
        {"id": "t3", "lang": "te", "config": "te_in", "wav": "te_in/t3.wav", "raw_transcription": "మూడో వాక్యం", "transcription": "మూడో వాక్యం"},
        {"id": "h1", "lang": "hi", "config": "hi_in", "wav": "hi_in/h1.wav", "raw_transcription": "मैं घर जा रहा हूँ।", "transcription": "मैं घर जा रहा हूँ"},
        {"id": "e1", "lang": "en", "config": "en_us", "wav": "en_us/e1.wav", "raw_transcription": "hello", "transcription": "hello"},
    ]
    _write_jsonl(tmp_path / "references.jsonl", refs)

    runs = [
        # t1 has forced; t2 only auto -> t2 must NOT appear in paired rows.
        {"id": "t1", "lang": "te", "model": "whisper-large-v3", "condition": "forced", "text": "నేను వెళ్తున్నాను."},
        {"id": "t2", "lang": "te", "model": "whisper-large-v3", "condition": "auto", "text": "ఇది రెండో వాక్యం"},
        {"id": "t3", "lang": "te", "model": "whisper-large-v3", "condition": "forced", "text": "మూడో వాక్యం"},
        # h1 has turbo forced only (wrong model) and large-v3 auto -> not a large-v3 forced pair.
        {"id": "h1", "lang": "hi", "model": "whisper-large-v3-turbo", "condition": "forced", "text": "मैं घर जा रहा हूँ"},
        {"id": "h1", "lang": "hi", "model": "whisper-large-v3", "condition": "auto", "text": "मैं घर जा रहा हूँ"},
        {"id": "e1", "lang": "en", "model": "whisper-large-v3", "condition": "forced", "text": "hello"},
    ]
    _write_jsonl(tmp_path / "runs.jsonl", runs)

    indic = []
    for cid, lang in (("t1", "te"), ("t2", "te"), ("t3", "te"), ("h1", "hi")):
        for dec in ("ctc", "rnnt"):
            indic.append({
                "id": cid, "lang": lang, "model": "indic-conformer-600m", "decoder": dec,
                "text": refs[[r["id"] for r in refs].index(cid)]["transcription"],
                "elapsed_s": 3.0, "audio_s": 6.0,
            })
    _write_jsonl(tmp_path / "indic_runs.jsonl", indic)

    res = score_indic.compute_results(tmp_path, reference="raw", examples=3)
    assert res["paired_ids_by_lang"]["te"] == ["t1", "t3"]
    assert res["paired_ids_by_lang"]["hi"] == []

    te_rows = [r for r in res["paired_rows"] if r["language"] == "te"]
    assert all(r["n"] == 2 for r in te_rows)
    w_row = next(r for r in te_rows if r["decoder"] == "-")
    assert w_row["wer"] == 0.0 and w_row["cer"] == 0.0
    assert w_row["sec_per_audio_min"] is None

    ctc_row = next(r for r in te_rows if r["decoder"] == "ctc")
    assert ctc_row["wer"] == 0.0
    assert ctc_row["sec_per_audio_min"] == 30.0  # (3 + 3) / (6 + 6) * 60

    # Unpaired table still covers all 3 transcribed te clips.
    all_te_ctc = next(r for r in res["all_indic_rows"] if r["language"] == "te" and r["decoder"] == "ctc")
    assert all_te_ctc["n"] == 3

    te_examples = next(b for b in res["examples"] if b["language"] == "te")["examples"]
    assert len(te_examples) == 2
    assert te_examples[0]["id"] == "t1"


def test_normalised_reference_field_is_used(tmp_path: Path) -> None:
    refs = [{
        "id": "t1", "lang": "te", "config": "te_in", "wav": "te_in/t1.wav",
        "raw_transcription": "నేను, వెళ్తున్నాను!", "transcription": "నేను వెళ్తున్నాను",
    }]
    _write_jsonl(tmp_path / "references.jsonl", refs)
    _write_jsonl(tmp_path / "runs.jsonl", [{
        "id": "t1", "lang": "te", "model": "whisper-large-v3", "condition": "forced", "text": "నేను వెళ్తున్నాను",
    }])
    _write_jsonl(tmp_path / "indic_runs.jsonl", [])
    res = score_indic.compute_results(tmp_path, reference="normalised")
    assert res["reference_field"] == "transcription"
    w_row = next(r for r in res["paired_rows"] if r["language"] == "te" and r["decoder"] == "-")
    assert w_row["wer"] == 0.0 and w_row["cer"] == 0.0

def test_shared_numeric_id_across_languages_never_mixes(tmp_path: Path) -> None:
    # FLEURS reuses numeric ids across configs (te_in/1978.wav vs hi_in/1978.wav).
    refs = [
        {"id": "1978", "lang": "te", "config": "te_in", "wav": "te_in/1978.wav",
         "raw_transcription": "తెలుగు వాక్యం ఒకటి", "transcription": "తెలుగు వాక్యం ఒకటి"},
        {"id": "1978", "lang": "hi", "config": "hi_in", "wav": "hi_in/1978.wav",
         "raw_transcription": "हिंदी वाक्य एक", "transcription": "हिंदी वाक्य एक"},
        # Exact duplicate row for the same wav (present in real references.jsonl).
        {"id": "1978", "lang": "hi", "config": "hi_in", "wav": "hi_in/1978.wav",
         "raw_transcription": "हिंदी वाक्य एक", "transcription": "हिंदी वाक्य एक"},
    ]
    _write_jsonl(tmp_path / "references.jsonl", refs)
    _write_jsonl(tmp_path / "runs.jsonl", [
        {"id": "1978", "lang": "hi", "model": "whisper-large-v3", "condition": "forced", "text": "हिंदी वाक्य एक"},
        {"id": "1978", "lang": "te", "model": "whisper-large-v3", "condition": "forced", "text": "వేరు వాక్యం"},
    ])
    _write_jsonl(tmp_path / "indic_runs.jsonl", [
        {"id": "1978", "lang": "te", "model": "indic-conformer-600m", "decoder": "ctc", "text": "తెలుగు వాక్యం ఒకటి", "elapsed_s": 2.0, "audio_s": 5.0},
        {"id": "1978", "lang": "te", "model": "indic-conformer-600m", "decoder": "rnnt", "text": "తెలుగు వాక్యం ఒకటి", "elapsed_s": 2.0, "audio_s": 5.0},
        {"id": "1978", "lang": "hi", "model": "indic-conformer-600m", "decoder": "ctc", "text": "हिंदी वाक्य एक", "elapsed_s": 2.0, "audio_s": 5.0},
        {"id": "1978", "lang": "hi", "model": "indic-conformer-600m", "decoder": "rnnt", "text": "हिंदी वाक्य एक", "elapsed_s": 2.0, "audio_s": 5.0},
    ])
    res = score_indic.compute_results(tmp_path, reference="raw")
    assert res["paired_ids_by_lang"]["te"] == ["1978"]
    assert res["paired_ids_by_lang"]["hi"] == ["1978"]
    te_ctc = next(r for r in res["paired_rows"] if r["language"] == "te" and r["decoder"] == "ctc")
    hi_ctc = next(r for r in res["paired_rows"] if r["language"] == "hi" and r["decoder"] == "ctc")
    assert te_ctc["wer"] == 0.0 and te_ctc["n"] == 1
    assert hi_ctc["wer"] == 0.0 and hi_ctc["n"] == 1  # not penalised by te transcript
