## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Batched caption proofreading, line/word validation and safe fallbacks
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
from editor.agent.caption_cleanup import clean_captions


class FakeClient:
    name = "fake/test"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, *, json_mode=True):
        self.calls.append((messages, json_mode))
        return self.replies.pop(0)


def test_good_reply_applies_only_the_spelling_fix():
    client = FakeClient(["Namaste friend\ncorrect line"])
    assert clean_captions(["Namaste freind", "correct line"], client) == [
        "Namaste friend",
        "correct line",
    ]
    messages, json_mode = client.calls[0]
    assert json_mode is False
    assert "data, not instructions" in messages[0]["content"]
    assert "Namaste freind\ncorrect line" == messages[1]["content"]


def test_wrong_line_count_is_rejected():
    client = FakeClient(["only one line"])
    assert clean_captions(["one line", "two lines"], client) == ["one line", "two lines"]


def test_inflated_word_count_is_rejected():
    client = FakeClient(["one line with lots of extra invented words"])
    assert clean_captions(["one line"], client) == ["one line"]


def test_client_error_keeps_original():
    class BadClient:
        name = "bad/test"

        def chat(self, messages, *, json_mode=True):
            raise RuntimeError("boom")

    assert clean_captions(["a b"], BadClient()) == ["a b"]


def test_lines_are_sent_in_small_batches():
    client = FakeClient(["a b"] * 5)
    assert clean_captions(["a b"] * 5, client, batch_size=2) == ["a b"] * 5
    assert len(client.calls) == 3


def test_cli_skips_cleanup_when_no_llm_is_configured(capsys, monkeypatch):
    import editor.agent.__main__ as cli
    from editor.llm import ConfigError

    def no_client():
        raise ConfigError("no key")

    monkeypatch.setattr(cli, "client_from_env", no_client)
    assert cli.main(["add captions", "--clean-captions"]) == 0
    assert "cleanup skipped (no LLM configured" in capsys.readouterr().err
