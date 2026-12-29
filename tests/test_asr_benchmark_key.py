import os

from research.asr_benchmark import run_groq


def test_benchmark_picks_up_key_via_editor_loader(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("EDITOR_LLM_API_KEY", raising=False)
    monkeypatch.setattr(run_groq, "load_dotenv", lambda: os.environ.setdefault("GROQ_API_KEY", "gsk_test"))
    assert run_groq._api_key() == "gsk_test"


def test_run_groq_comma_filters_and_default_all(tmp_path, monkeypatch):
    import json

    refs = [
        {"id": "1", "lang": "te", "wav": "te.wav", "transcription": "అ"},
        {"id": "1", "lang": "hi", "wav": "hi.wav", "transcription": "अ"},
        {"id": "2", "lang": "en", "wav": "en.wav", "transcription": "a"},
    ]
    monkeypatch.setattr(run_groq, "_api_key", lambda: "fake-offline-key")
    monkeypatch.setattr(run_groq, "_flac_bytes", lambda wav: b"fake-flac")

    def run_case(subdir: str, extra: list[str]) -> list[tuple]:
        data = tmp_path / subdir
        data.mkdir()
        (data / "references.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in refs), encoding="utf-8"
        )
        seen: list[tuple] = []

        def fake_transcribe(transport, data_bytes, model, condition, lang):
            seen.append((model, condition, lang))
            return "x", lang, lang

        monkeypatch.setattr(run_groq, "_transcribe", fake_transcribe)
        rc = run_groq.main(["--data", str(data), "--pause", "0", *extra])
        assert rc == 0
        rows = [json.loads(l) for l in (data / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == len(seen)
        assert {(r["model"], r["condition"], r["lang"]) for r in rows} == set(seen)
        return seen

    # Default = all models, all conditions, all languages (unchanged behaviour).
    default_seen = run_case("default", [])
    assert len(default_seen) == 3 * len(run_groq.MODELS) * len(run_groq.CONDITIONS)
    assert {x[2] for x in default_seen} == {"te", "hi", "en"}

    # Comma-list filters select only requested models, conditions and languages.
    filtered = run_case("filtered", [
        "--models", "whisper-large-v3",
        "--conditions", "auto,forced",
        "--langs", "te,hi",
    ])
    assert set(filtered) == {
        ("whisper-large-v3", c, lang)
        for c in ("auto", "forced")
        for lang in ("te", "hi")
    }
