## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Agent CLI output and .env parsing
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
from editor.agent.__main__ import main


def test_cli_with_the_keyword_planner(capsys, monkeypatch):
    monkeypatch.delenv("EDITOR_LLM_PROVIDER", raising=False)
    assert main(["cut the dead air and make it a reel"]) == 0
    out = capsys.readouterr().out
    assert "planner:       rules" in out
    assert "cut_silence" in out and "applied" in out
    assert "aspect 9:16" in out


def test_cli_reports_bad_config_as_one_line(capsys, monkeypatch):
    monkeypatch.setenv("EDITOR_LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("EDITOR_LLM_API_KEY", raising=False)
    assert main(["cut the silences"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("config error:") and "GROQ_API_KEY" in err


def test_cli_reports_a_clarification(capsys, monkeypatch):
    monkeypatch.delenv("EDITOR_LLM_PROVIDER", raising=False)
    main(["make it pop"])
    assert "clarification:" in capsys.readouterr().out


def test_dotenv_is_parsed_and_loaded(tmp_path, monkeypatch):
    from editor.llm.dotenv import load_dotenv, parse_dotenv

    assert parse_dotenv('A=1\n# c\nB="two"\nexport C=3 # note\nD=\n') == {
        "A": "1", "B": "two", "C": "3", "D": ""}
    f = tmp_path / ".env"
    f.write_text("\ufeffEDITOR_TEST_X=hello\nEDITOR_TEST_Y=\n", encoding="utf-8")
    monkeypatch.setenv("EDITOR_TEST_Y", "keep")
    assert load_dotenv(f) == f
    import os
    assert os.environ["EDITOR_TEST_X"] == "hello"
    assert os.environ["EDITOR_TEST_Y"] == "keep"
    monkeypatch.delenv("EDITOR_TEST_X")
