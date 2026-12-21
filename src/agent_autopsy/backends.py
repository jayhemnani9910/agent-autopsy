"""HTTP backends for Gemini, Anthropic and Ollama, stdlib only."""

from __future__ import annotations

import email.utils
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from agent_autopsy.config import ModelConfig
from agent_autopsy.llm import Backend, Completion, ContextTooLong, FakeLLM, QuotaExhausted

Sleep = Callable[[float], None]


def post_json(
    url: str,
    body: dict,
    headers: dict[str, str],
    max_retries: int = 5,
    timeout: float = 600,
    sleep: Sleep = time.sleep,
) -> dict:
    """POST and return the JSON reply. Retries 429, 5xx and connection errors with backoff.

    A 429 that names a daily quota is not retried: it raises QuotaExhausted.
    """
    data = json.dumps(body).encode()
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url, data=data, headers={"content-type": "application/json", **headers}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if e.code == 429 and "PerDay" in detail:
                raise QuotaExhausted(f"daily quota hit: {detail[:300]}") from e
            if (e.code != 429 and e.code < 500) or attempt == max_retries:
                raise RuntimeError(f"HTTP {e.code} from {url}: {detail[:500]}") from e
            retry_after = e.headers.get("retry-after") if e.headers else None
            delay = _retry_delay(retry_after, min(2**attempt * 2, 120))
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == max_retries:
                raise RuntimeError(f"cannot reach {url}: {e}") from e
            delay = min(2**attempt * 2, 120)
        sleep(delay)
    raise AssertionError("unreachable")


def _retry_delay(retry_after: str | None, backoff: float) -> float:
    """Seconds to wait: Retry-After as seconds or as an HTTP date, else the backoff."""
    if not retry_after:
        return backoff
    try:
        return float(retry_after)
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(retry_after)
    except (TypeError, ValueError):
        return backoff
    return max(0.0, when.timestamp() - time.time())


def _split_system(messages: list[dict]) -> tuple[str, list[dict]]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    return system, [m for m in messages if m["role"] != "system"]


def _key(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set (environment or .env)")
    return value


class GeminiBackend:
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str, cfg: ModelConfig, sleep: Sleep = time.sleep):
        self.model = f"gemini:{model}"
        self._name, self._cfg, self._sleep = model, cfg, sleep
        self._api_key = _key("GEMINI_API_KEY")

    def complete(self, messages: list[dict], max_tokens: int) -> Completion:
        system, rest = _split_system(messages)
        extra = (self._cfg.thinking_budget or 0) + (self._cfg.thinking_headroom or 0)
        gen: dict = {"maxOutputTokens": max_tokens + extra}
        if self._cfg.thinking_budget is not None:
            gen["thinkingConfig"] = {"thinkingBudget": self._cfg.thinking_budget}
        if self._cfg.thinking_level is not None:
            gen["thinkingConfig"] = {"thinkingLevel": self._cfg.thinking_level}
        body: dict = {
            "contents": [
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "parts": [{"text": m["content"]}],
                }
                for m in rest
            ],
            "generationConfig": gen,
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        r = post_json(
            self.URL.format(model=self._name),
            body,
            {"x-goog-api-key": self._api_key},
            self._cfg.max_retries,
            sleep=self._sleep,
        )
        parts = (r.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = r.get("usageMetadata", {})
        return Completion(
            text,
            input_tokens=usage.get("promptTokenCount", 0),
            output_tokens=usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
        )


class AnthropicBackend:
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str, cfg: ModelConfig, sleep: Sleep = time.sleep):
        self.model = f"anthropic:{model}"
        self._name, self._cfg, self._sleep = model, cfg, sleep
        self._api_key = os.environ.get("ANTHROPIC_API_KEY")
        self._ant = None
        if not self._api_key:
            self._ant = shutil.which("ant") or str(Path.home() / ".local" / "bin" / "ant")
            if not Path(self._ant).exists():
                raise RuntimeError(
                    "set ANTHROPIC_API_KEY, or install the ant CLI and run `ant auth login`"
                )

    def _auth(self) -> dict[str, str]:
        """An API key if set, else a fresh short-lived token from the ant CLI sign-in. The token
        is used for this one call only: never stored, logged or put in an error message."""
        if self._api_key:
            return {"x-api-key": self._api_key}
        r = subprocess.run(
            [self._ant, "auth", "print-credentials", "--access-token"],
            capture_output=True,
            text=True,
        )
        token = r.stdout.strip()
        if r.returncode != 0 or not token:
            raise RuntimeError(
                f"ant auth print-credentials failed (exit {r.returncode}); run `ant auth login`"
            )
        return {"authorization": f"Bearer {token}"}

    def complete(self, messages: list[dict], max_tokens: int) -> Completion:
        system, rest = _split_system(messages)
        body: dict = {"model": self._name, "max_tokens": max_tokens, "messages": rest}
        if system:
            body["system"] = system
        if self._cfg.think is False:
            body["thinking"] = {"type": "disabled"}
        headers = {**self._auth(), "anthropic-version": "2023-06-01"}
        r = post_json(self.URL, body, headers, self._cfg.max_retries, sleep=self._sleep)
        text = "".join(b.get("text", "") for b in r.get("content", []) if b["type"] == "text")
        usage = r.get("usage", {})
        return Completion(text, usage.get("input_tokens", 0), usage.get("output_tokens", 0))


class OllamaBackend:
    def __init__(self, model: str, cfg: ModelConfig, sleep: Sleep = time.sleep):
        self.model = f"ollama:{model}"
        self._name, self._cfg, self._sleep = model, cfg, sleep
        self._url = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        if not self._url.startswith("http"):
            self._url = "http://" + self._url

    def complete(self, messages: list[dict], max_tokens: int) -> Completion:
        num_ctx = self._cfg.num_ctx or 16384
        # Ollama silently drops the start of a prompt that does not fit, so refuse early.
        # ~3 chars per token is a conservative estimate for English and code.
        est = sum(len(m["content"]) for m in messages) // 3
        if est + max_tokens > num_ctx:
            raise ContextTooLong(f"~{est} prompt tokens + {max_tokens} > num_ctx {num_ctx}")
        body: dict = {
            "model": self._name,
            "messages": messages,
            "stream": False,
            "options": {"num_ctx": num_ctx, "num_predict": max_tokens},
        }
        if self._cfg.think is not None:
            body["think"] = self._cfg.think
        r = post_json(f"{self._url}/api/chat", body, {}, self._cfg.max_retries, sleep=self._sleep)
        return Completion(
            r.get("message", {}).get("content", ""),
            input_tokens=r.get("prompt_eval_count", 0),
            output_tokens=r.get("eval_count", 0),
        )


def get_backend(spec: str, cfg: ModelConfig) -> Backend:
    """`spec` is "provider:model", e.g. "gemini:gemini-2.5-flash" or "ollama:qwen3:8b"."""
    provider, _, model = spec.partition(":")
    if provider == "fake":
        return FakeLLM(["fake reply"])
    backends = {"gemini": GeminiBackend, "anthropic": AnthropicBackend, "ollama": OllamaBackend}
    if provider not in backends or not model:
        raise ValueError(f"bad model spec {spec!r}; use one of {sorted(backends)}:<model>")
    return backends[provider](model, cfg)
