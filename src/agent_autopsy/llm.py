"""LLM access behind one small protocol, with a disk cache, rate limits, a spend cap and a
JSONL ledger of every call."""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from agent_autopsy.config import ModelConfig


class QuotaExhausted(RuntimeError):
    """The model's daily request quota is used up. Re-run later; the cache keeps finished work."""


class BudgetExceeded(RuntimeError):
    """The call could push cumulative paid spend past the cap."""


class ContextTooLong(RuntimeError):
    """The prompt does not fit the model's context window."""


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


def read_ledger(path: Path | None) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


class LLM:
    """What methods call. Adds caching, rate limiting, a spend cap and logging to a backend.

    The ledger is shared by all runs, so the cap covers every paid call ever logged in it.
    Free-tier calls are logged at $0 with their tokens. Cache hits are logged at $0 too and
    skip the backend, its rate limits and the cap.
    """

    def __init__(
        self,
        backend: Backend,
        ledger: Path | None = None,
        cache_dir: Path | None = None,
        cfg: ModelConfig | None = None,
        budget_cap_usd: float | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.backend = backend
        self.ledger = Path(ledger) if ledger else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cfg = cfg or ModelConfig(free=True)
        self.cap = budget_cap_usd
        self.tag = ""  # set by the caller, e.g. the trace id, and copied into the ledger
        self._clock, self._sleep = clock, sleep
        paid = self.cfg.price_in is not None and self.cfg.price_out is not None
        if not self.cfg.free and not paid:
            raise ValueError(f"{backend.model}: paid model without price_in/price_out")
        rows = read_ledger(self.ledger)
        self.spent = sum(r["cost_usd"] or 0.0 for r in rows if not r.get("free"))
        now = clock()
        self._recent = deque(
            r["ts"]
            for r in rows
            if r["model"] == backend.model and not r["cached"] and now - r["ts"] < 86400
        )

    def __call__(self, messages: list[dict], max_tokens: int = 1024) -> str:
        key = hashlib.sha256(
            json.dumps([self.backend.model, messages, max_tokens], sort_keys=True).encode()
        ).hexdigest()
        cached = self._cache_get(key)
        if cached is not None:
            self._log(cached, 0.0, cached=True)
            return cached.text
        self._check_budget(messages, max_tokens)
        self._wait_for_rate_limit()
        start = self._clock()
        result = self.backend.complete(messages, max_tokens)
        self._recent.append(start)
        self._cache_put(key, result)
        self._log(result, self._clock() - start, cached=False)
        return result.text

    def _cost(self, input_tokens: float, output_tokens: float) -> float:
        if self.cfg.free:
            return 0.0
        assert self.cfg.price_in is not None and self.cfg.price_out is not None
        return (input_tokens * self.cfg.price_in + output_tokens * self.cfg.price_out) / 1e6

    def _check_budget(self, messages: list[dict], max_tokens: int) -> None:
        if self.cfg.free or self.cap is None:
            return
        # Worst case: ~3 chars per input token and the full output allowance.
        est = self._cost(sum(len(m["content"]) for m in messages) / 3, max_tokens)
        if self.spent + est > self.cap:
            raise BudgetExceeded(
                f"spent ${self.spent:.4f} + est ${est:.4f} would pass the ${self.cap:.2f} cap"
            )

    def _wait_for_rate_limit(self) -> None:
        now = self._clock()
        while self._recent and now - self._recent[0] >= 86400:
            self._recent.popleft()
        if self.cfg.rpd is not None and len(self._recent) >= self.cfg.rpd:
            raise QuotaExhausted(f"{self.backend.model}: {self.cfg.rpd} requests in 24h")
        if self.cfg.rpm is not None:
            last_minute = [t for t in self._recent if now - t < 60]
            if len(last_minute) >= self.cfg.rpm:
                self._sleep(60 - (now - last_minute[-self.cfg.rpm]) + 0.5)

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
        cost = 0.0 if cached else self._cost(c.input_tokens, c.output_tokens)
        if not self.cfg.free:
            self.spent += cost
        if not self.ledger:
            return
        row = {
            "ts": self._clock(),
            "model": self.backend.model,
            "tag": self.tag,
            "input_tokens": c.input_tokens,
            "output_tokens": c.output_tokens,
            "latency_s": round(latency, 4),
            "cost_usd": cost,
            "free": self.cfg.free,
            "cached": cached,
        }
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a") as f:
            f.write(json.dumps(row) + "\n")


def summarize_ledger(path: Path, tag_prefix: str = "", since: float = 0.0) -> dict:
    """Totals over ledger rows matching a tag prefix and time: calls, tokens and cost."""
    rows = [r for r in read_ledger(path) if r["tag"].startswith(tag_prefix) and r["ts"] >= since]
    return {
        "calls": len(rows),
        "cached": sum(r["cached"] for r in rows),
        "input_tokens": sum(r["input_tokens"] for r in rows if not r["cached"]),
        "output_tokens": sum(r["output_tokens"] for r in rows if not r["cached"]),
        "cost_usd": sum(r["cost_usd"] or 0.0 for r in rows),
    }
