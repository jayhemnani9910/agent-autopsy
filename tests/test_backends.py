import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent_autopsy import backends
from agent_autopsy.backends import AnthropicBackend, GeminiBackend, OllamaBackend, post_json
from agent_autopsy.config import ModelConfig
from agent_autopsy.llm import ContextTooLong, QuotaExhausted


class Server:
    """Local HTTP server that answers each POST with the next scripted (status, body)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.bodies = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers["content-length"])
                outer.bodies.append(json.loads(self.rfile.read(n)))
                status, body, *headers = outer.replies.pop(0)
                self.send_response(status)
                for k, v in (headers[0] if headers else {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def server():
    made = []

    def make(replies):
        s = Server(replies)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


def test_retries_429_and_5xx_with_backoff(server):
    s = server([(429, {}), (503, {}), (200, {"ok": 1})])
    slept = []
    assert post_json(s.url, {"a": 1}, {}, max_retries=3, sleep=slept.append) == {"ok": 1}
    assert slept == [2, 4]
    assert s.bodies == [{"a": 1}] * 3


def test_retry_after_in_seconds_or_as_an_http_date(server):
    from email.utils import formatdate

    s = server(
        [
            (429, {}, {"Retry-After": "7"}),
            (503, {}, {"Retry-After": formatdate(time.time() + 30, usegmt=True)}),
            (503, {}, {"Retry-After": "soon"}),
            (200, {"ok": 1}),
        ]
    )
    slept = []
    assert post_json(s.url, {}, {}, max_retries=3, sleep=slept.append) == {"ok": 1}
    assert slept[0] == 7 and 25 < slept[1] <= 30 and slept[2] == 8  # 8: the backoff


def test_gives_up_after_max_retries(server):
    s = server([(500, {})] * 3)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        post_json(s.url, {}, {}, max_retries=2, sleep=lambda _: None)


def test_client_error_is_not_retried(server):
    s = server([(400, {"error": "bad"})])
    with pytest.raises(RuntimeError, match="HTTP 400"):
        post_json(s.url, {}, {}, sleep=lambda _: None)


def test_daily_quota_429_is_not_retried(server):
    s = server([(429, {"error": {"details": "GenerateRequestsPerDayPerProjectPerModel"}})])
    with pytest.raises(QuotaExhausted):
        post_json(s.url, {}, {}, sleep=lambda _: None)


MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]


def test_gemini_request_and_usage(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    seen = {}

    def fake_post(url, body, headers, *a, **kw):
        seen.update(url=url, body=body, headers=headers)
        return {
            "candidates": [
                {"content": {"parts": [{"text": "think", "thought": True}, {"text": "answer"}]}}
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 3,
                "thoughtsTokenCount": 7,
            },
        }

    monkeypatch.setattr(backends, "post_json", fake_post)
    c = GeminiBackend("gemini-x", ModelConfig(free=True, thinking_budget=100)).complete(MSGS, 50)
    assert (c.text, c.input_tokens, c.output_tokens) == ("answer", 10, 10)
    assert seen["url"].endswith("/models/gemini-x:generateContent")
    assert seen["headers"] == {"x-goog-api-key": "k"}
    assert seen["body"]["systemInstruction"] == {"parts": [{"text": "sys"}]}
    assert seen["body"]["contents"] == [{"role": "user", "parts": [{"text": "hello"}]}]
    assert seen["body"]["generationConfig"] == {
        "maxOutputTokens": 150,
        "thinkingConfig": {"thinkingBudget": 100},
    }


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiBackend("g", ModelConfig(free=True))


def test_anthropic_request_and_usage(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    seen = {}

    def fake_post(url, body, headers, *a, **kw):
        seen.update(body=body, headers=headers)
        return {
            "content": [{"type": "text", "text": "hi"}],
            "usage": {"input_tokens": 4, "output_tokens": 1},
        }

    monkeypatch.setattr(backends, "post_json", fake_post)
    c = AnthropicBackend("claude-x", ModelConfig(price_in=1, price_out=1)).complete(MSGS, 64)
    assert (c.text, c.input_tokens, c.output_tokens) == ("hi", 4, 1)
    assert seen["body"] == {
        "model": "claude-x",
        "max_tokens": 64,
        "system": "sys",
        "messages": [{"role": "user", "content": "hello"}],
    }
    assert seen["headers"]["x-api-key"] == "k"


def test_ollama_against_local_server(server, monkeypatch):
    s = server([(200, {"message": {"content": "ok"}, "prompt_eval_count": 9, "eval_count": 2})])
    monkeypatch.setenv("OLLAMA_HOST", s.url)
    c = OllamaBackend("m:1b", ModelConfig(free=True, num_ctx=4096, think=False)).complete(MSGS, 8)
    assert (c.text, c.input_tokens, c.output_tokens) == ("ok", 9, 2)
    assert s.bodies[0]["options"] == {"num_ctx": 4096, "num_predict": 8}
    assert s.bodies[0]["think"] is False and s.bodies[0]["stream"] is False


def test_ollama_refuses_prompt_longer_than_context(monkeypatch):
    b = OllamaBackend("m", ModelConfig(free=True, num_ctx=100))
    with pytest.raises(ContextTooLong):
        b.complete([{"role": "user", "content": "x" * 300}], max_tokens=10)


def test_gemini_thinking_level(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    seen = {}

    def fake_post(url, body, headers, *a, **kw):
        seen.update(body=body)
        return {"candidates": [{"content": {"parts": [{"text": "x"}]}}], "usageMetadata": {}}

    monkeypatch.setattr(backends, "post_json", fake_post)
    GeminiBackend(
        "g", ModelConfig(free=True, thinking_level="minimal", thinking_headroom=90)
    ).complete(MSGS, 10)
    assert seen["body"]["generationConfig"] == {
        "maxOutputTokens": 100,
        "thinkingConfig": {"thinkingLevel": "minimal"},
    }


def test_anthropic_think_false_disables_thinking(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    seen = {}

    def fake_post(url, body, headers, *a, **kw):
        seen.update(body=body)
        return {"content": [{"type": "text", "text": "x"}], "usage": {}}

    monkeypatch.setattr(backends, "post_json", fake_post)
    cfg = ModelConfig(price_in=1, price_out=1, think=False)
    AnthropicBackend("claude-x", cfg).complete(MSGS, 8)
    assert seen["body"]["thinking"] == {"type": "disabled"}


def test_anthropic_uses_ant_cli_token_when_no_key(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    ant = tmp_path / "ant"
    ant.touch()
    monkeypatch.setattr(backends.shutil, "which", lambda _: str(ant))
    calls, seen = [], []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=f"tok{len(calls)}\n", stderr="")

    def fake_post(url, body, headers, *a, **kw):
        seen.append(headers)
        return {"content": [{"type": "text", "text": "x"}], "usage": {}}

    monkeypatch.setattr(backends.subprocess, "run", fake_run)
    monkeypatch.setattr(backends, "post_json", fake_post)
    b = AnthropicBackend("claude-x", ModelConfig(price_in=1, price_out=1))
    b.complete(MSGS, 8)
    b.complete(MSGS, 8)
    assert calls == [[str(ant), "auth", "print-credentials", "--access-token"]] * 2
    assert [h["authorization"] for h in seen] == ["Bearer tok1", "Bearer tok2"]  # fresh per call
    assert all("x-api-key" not in h for h in seen)


def test_anthropic_ant_failure_does_not_leak_output(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    ant = tmp_path / "ant"
    ant.touch()
    monkeypatch.setattr(backends.shutil, "which", lambda _: str(ant))
    monkeypatch.setattr(
        backends.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="secret", stderr="secret"),
    )
    b = AnthropicBackend("claude-x", ModelConfig(price_in=1, price_out=1))
    with pytest.raises(RuntimeError, match="ant auth login") as e:
        b.complete(MSGS, 8)
    assert "secret" not in str(e.value)


def test_anthropic_without_key_or_ant_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(backends.shutil, "which", lambda _: None)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        AnthropicBackend("claude-x", ModelConfig(price_in=1, price_out=1))
