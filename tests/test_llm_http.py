## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: The real HTTP round trip against a throwaway local provider
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
"""The real network path, against a throwaway local server that mimics a provider."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from editor.agent import FallbackPlanner, LLMPlanner, RuleBasedPlanner, run_agent
from editor.llm import LLMError, OpenAICompatClient


@pytest.fixture
def server():
    state = {"requests": [], "script": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(
                {"path": self.path, "auth": self.headers.get("Authorization"), "body": body}
            )
            status, headers, payload = state["script"].pop(0)
            data = json.dumps(payload).encode()
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_port}/v1"
    yield state
    httpd.shutdown()


def reply(content):
    return 200, {}, {"choices": [{"message": {"content": content}}]}


def real_client(server, **kw):
    return OpenAICompatClient(server["url"], "k123", "test-model", sleep=lambda s: None, **kw)


def test_real_http_round_trip(server):
    server["script"] = [reply("hello")]
    assert real_client(server).chat([{"role": "user", "content": "hi"}]) == "hello"
    sent = server["requests"][0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["auth"] == "Bearer k123"
    assert sent["body"]["model"] == "test-model"


def test_real_http_429_then_success(server):
    server["script"] = [(429, {"Retry-After": "0"}, {"error": "slow"}), reply("ok")]
    assert real_client(server).chat([]) == "ok"
    assert len(server["requests"]) == 2


def test_real_http_error_without_a_server():
    c = OpenAICompatClient("http://127.0.0.1:9/v1", None, "m", sleep=lambda s: None)
    with pytest.raises(LLMError, match="network error"):
        c.chat([])


def test_full_stack_over_http_llm_plan_to_edited_timeline(server, edl, index):
    plan_json = {
        "calls": [
            {"name": "cut_silence", "params": {}},
            {"name": "set_aspect", "params": {"aspect": "9:16"}},
        ],
        "clarification": None,
    }
    server["script"] = [reply(json.dumps(plan_json))]
    planner = FallbackPlanner(LLMPlanner(real_client(server)), RuleBasedPlanner())
    result = run_agent("tighten this and make it vertical", edl, {"v1": index}, planner)
    assert [s.status for s in result.steps] == ["applied", "applied"]
    assert result.edl.output.aspect == "9:16"
    assert result.planner == "llm:custom/test-model"


def test_full_stack_falls_back_when_the_provider_keeps_failing(server, edl, index):
    server["script"] = [(429, {"Retry-After": "0"}, {})] * 3
    planner = FallbackPlanner(LLMPlanner(real_client(server)), RuleBasedPlanner())
    result = run_agent("cut the silences", edl, {"v1": index}, planner)
    assert [s.tool for s in result.steps] == ["cut_silence"]
    assert result.planner.startswith("rules (fallback:")
