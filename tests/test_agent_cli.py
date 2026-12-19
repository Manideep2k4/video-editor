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
