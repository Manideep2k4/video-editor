import os

from research.asr_benchmark import run_groq


def test_benchmark_picks_up_key_via_editor_loader(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("EDITOR_LLM_API_KEY", raising=False)
    monkeypatch.setattr(run_groq, "load_dotenv", lambda: os.environ.setdefault("GROQ_API_KEY", "gsk_test"))
    assert run_groq._api_key() == "gsk_test"
