## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Request shape, retries, redaction, errors and provider config
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import json

import pytest

from editor.llm import ConfigError, LLMError, OpenAICompatClient, client_from_env


def ok(content):
    return 200, {}, json.dumps({"choices": [{"message": {"content": content}}]})


class FakeTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, json.loads(body)))
        return self.responses.pop(0)


def client(transport, **kw):
    sleeps = []
    c = OpenAICompatClient(
        "https://example.test/v1/",
        "secret-key",
        "m1",
        transport=transport,
        sleep=sleeps.append,
        **kw,
    )
    c.sleeps = sleeps
    return c


def test_request_shape_and_reply():
    t = FakeTransport(ok("hello"))
    c = client(t)
    assert c.chat([{"role": "user", "content": "hi"}]) == "hello"
    url, headers, body = t.calls[0]
    assert url == "https://example.test/v1/chat/completions"
    assert headers["Authorization"] == "Bearer secret-key"
    assert body["model"] == "m1" and body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}


def test_no_auth_header_without_a_key():
    t = FakeTransport(ok("x"))
    OpenAICompatClient("http://localhost:11434/v1", None, "m", transport=t).chat([])
    assert "Authorization" not in t.calls[0][1]


def test_rate_limit_is_retried_using_retry_after():
    t = FakeTransport((429, {"Retry-After": "3"}, "slow down"), ok("fine"))
    c = client(t)
    assert c.chat([]) == "fine"
    assert c.sleeps == [3.0]


def test_wait_is_capped():
    t = FakeTransport((429, {"retry-after": "9999"}, ""), ok("fine"))
    c = client(t)
    c.chat([])
    assert c.sleeps == [30.0]


def test_rate_limit_every_time_raises_without_leaking_the_key():
    t = FakeTransport(*[(429, {}, "no")] * 3)
    c = client(t)
    with pytest.raises(LLMError) as exc:
        c.chat([])
    assert "rate limited" in str(exc.value)
    assert "secret-key" not in str(exc.value)
    assert len(t.calls) == 3


def test_server_errors_are_retried():
    t = FakeTransport((503, {}, ""), ok("back"))
    assert client(t).chat([]) == "back"


def test_json_mode_rejected_falls_back_to_plain_text():
    t = FakeTransport((400, {}, "response_format is not supported"), ok("{}"))
    c = client(t)
    assert c.chat([]) == "{}"
    assert "response_format" in t.calls[0][2]
    assert "response_format" not in t.calls[1][2]
    # and it remembers, so later calls skip JSON mode up front
    t.responses.append(ok("{}"))
    c.chat([])
    assert "response_format" not in t.calls[2][2]


@pytest.mark.parametrize(
    "status,needle", [(401, "authentication"), (403, "authentication"), (404, "EDITOR_LLM_MODEL")]
)
def test_client_errors_have_helpful_messages(status, needle):
    with pytest.raises(LLMError, match=needle) as exc:
        client(FakeTransport((status, {}, "x"))).chat([])
    assert "secret-key" not in str(exc.value)
    assert "characters starting" not in str(exc.value)


@pytest.mark.parametrize(
    "body",
    ["not json", json.dumps({"choices": []}), json.dumps({"choices": [{"message": {"content": ""}}]})],
)
def test_unusable_responses_raise(body):
    with pytest.raises(LLMError):
        client(FakeTransport((200, {}, body))).chat([])


# ---- configuration -------------------------------------------------------


def test_no_provider_means_no_client():
    assert client_from_env({}) is None


def test_unknown_provider_and_missing_key():
    with pytest.raises(ConfigError, match="unknown"):
        client_from_env({"EDITOR_LLM_PROVIDER": "nope"})
    with pytest.raises(ConfigError, match="API key"):
        client_from_env({"EDITOR_LLM_PROVIDER": "groq"})


def test_provider_key_and_defaults():
    c = client_from_env({"EDITOR_LLM_PROVIDER": "Groq", "GROQ_API_KEY": "k"})
    assert c.base_url == "https://api.groq.com/openai/v1"
    assert c.name.startswith("groq/")


def test_generic_key_wins_and_overrides_apply():
    c = client_from_env(
        {
            "EDITOR_LLM_PROVIDER": "gemini",
            "GEMINI_API_KEY": "old",
            "EDITOR_LLM_API_KEY": "new",
            "EDITOR_LLM_MODEL": "my-model",
            "EDITOR_LLM_BASE_URL": "http://localhost:1234/v1",
        }
    )
    assert c._api_key == "new"
    assert c.model == "my-model"
    assert c.base_url == "http://localhost:1234/v1"


def test_ollama_needs_no_key():
    assert client_from_env({"EDITOR_LLM_PROVIDER": "ollama"}).base_url.startswith("http://localhost")


def test_openrouter_only_allows_free_models():
    env = {"EDITOR_LLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "k"}
    assert client_from_env(env).model.endswith(":free")
    with pytest.raises(ConfigError, match="not a free model"):
        client_from_env({**env, "EDITOR_LLM_MODEL": "openai/gpt-4o"})
