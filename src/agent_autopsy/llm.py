"""LLM access behind one small protocol, with a disk cache and a JSONL cost ledger."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


class Backend(Protocol):
    model: str

    def complete(self, messages: list[dict], max_tokens: int) -> Completion: ...


class FakeLLM:
    """Deterministic backend for tests: replies from a list in order, or from a function."""

    model = "fake"

    def __init__(self, replies: Sequence[str] | Callable[[list[dict]], str] = ("",)):
        self._replies = replies
        self._i = 0
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict], max_tokens: int) -> Completion:
        self.calls.append(messages)
        if callable(self._replies):
            text = self._replies(messages)
        else:
            text = self._replies[min(self._i, len(self._replies) - 1)]
            self._i += 1
        words = sum(len(m["content"].split()) for m in messages)
        return Completion(text, input_tokens=words, output_tokens=len(text.split()))


def get_backend(spec: str) -> Backend:
    """`spec` is "provider:model". Only "fake" is wired up so far."""
    provider = spec.split(":", 1)[0]
    if provider == "fake":
        return FakeLLM()
    raise NotImplementedError(f"LLM provider {provider!r} is not wired up yet")


class LLM:
    """What methods call. Adds caching, token and cost logging on top of a backend.

    `price` is (USD per 1M input tokens, USD per 1M output tokens); cost is None without it.
    A cache hit costs nothing and is logged with cached=true.
    """

    def __init__(
        self,
        backend: Backend,
        ledger: Path | None = None,
        cache_dir: Path | None = None,
        price: tuple[float, float] | None = None,
    ):
        self.backend = backend
        self.ledger = Path(ledger) if ledger else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.price = price
        self.tag = ""  # set by the caller, e.g. the trace id, and copied into the ledger

    def __call__(self, messages: list[dict], max_tokens: int = 1024) -> str:
        key = hashlib.sha256(
            json.dumps([self.backend.model, messages, max_tokens], sort_keys=True).encode()
        ).hexdigest()
        cached = self._cache_get(key)
        start = time.perf_counter()
        if cached is not None:
            result = cached
        else:
            result = self.backend.complete(messages, max_tokens)
            self._cache_put(key, result)
        self._log(result, time.perf_counter() - start, cached is not None)
        return result.text

    def _cache_get(self, key: str) -> Completion | None:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.json"
        return Completion(**json.loads(path.read_text())) if path.exists() else None

    def _cache_put(self, key: str, c: Completion) -> None:
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(json.dumps(c.__dict__))

    def _log(self, c: Completion, latency: float, cached: bool) -> None:
        if not self.ledger:
            return
        cost = None
        if self.price:
            cost = (
                0.0
                if cached
                else (c.input_tokens * self.price[0] + c.output_tokens * self.price[1]) / 1e6
            )
        row = {
            "ts": time.time(),
            "model": self.backend.model,
            "tag": self.tag,
            "input_tokens": c.input_tokens,
            "output_tokens": c.output_tokens,
            "latency_s": round(latency, 4),
            "cost_usd": cost,
            "cached": cached,
        }
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a") as f:
            f.write(json.dumps(row) + "\n")


def summarize_ledger(path: Path) -> dict:
    """Totals over a ledger file: calls, cache hits, tokens and cost."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    return {
        "calls": len(rows),
        "cached": sum(r["cached"] for r in rows),
        "input_tokens": sum(r["input_tokens"] for r in rows if not r["cached"]),
        "output_tokens": sum(r["output_tokens"] for r in rows if not r["cached"]),
        "cost_usd": sum(costs) if costs else None,
    }
