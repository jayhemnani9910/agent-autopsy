"""LLM access behind one small protocol, with a disk cache, rate limits, a spend cap and a
JSONL ledger of every call."""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

from agent_autopsy.config import ModelConfig

# Settings that change what a model returns for the same prompt, so part of the cache key.
GEN_FIELDS = ("num_ctx", "think", "thinking_budget", "thinking_level", "thinking_headroom")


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
        spend_ledger: Path | None = None,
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
        if (
            not self.cfg.free
            and self.ledger
            and not self.ledger.exists()
            and self.cache_dir
            and any(self.cache_dir.glob("*.json"))
        ):
            raise BudgetExceeded(
                f"{self.ledger} is missing but {self.cache_dir} has results, so past spend is "
                f"unknown; restore the ledger, or create it empty to reset spend to $0"
            )
        self._gen = {
            f: getattr(self.cfg, f) for f in GEN_FIELDS if getattr(self.cfg, f) is not None
        }
        self._legacy_ok = self._check_legacy_settings()
        rows = read_ledger(self.ledger)
        self.spend_ledger = Path(spend_ledger) if spend_ledger else None
        paid = read_ledger(self.spend_ledger) if self.spend_ledger else rows
        self.spent = sum(r["cost_usd"] or 0.0 for r in paid if not r.get("free"))
        now = clock()
        # (timestamp, input tokens) of real calls to this model in the last day
        self._recent = deque(
            (r["ts"], r["input_tokens"])
            for r in rows
            if r["model"] == backend.model and not r["cached"] and now - r["ts"] < 86400
        )

    def _check_legacy_settings(self) -> bool:
        """Entries written before generation settings were part of the key have the old key.
        They are trusted only under the settings this model had the first time this cache was
        opened with the new key (recorded in legacy_settings.json), so changing a setting
        later never reuses them."""
        if not self.cache_dir:
            return False
        path = self.cache_dir / "legacy_settings.json"
        seen = json.loads(path.read_text()) if path.exists() else {}
        if self.backend.model not in seen:
            seen[self.backend.model] = self._gen
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(seen, indent=1, sort_keys=True) + "\n")
        return seen[self.backend.model] == self._gen

    def _key(self, *parts) -> str:
        return hashlib.sha256(json.dumps(list(parts), sort_keys=True).encode()).hexdigest()

    def __call__(self, messages: list[dict], max_tokens: int = 1024) -> str:
        key = self._key(self.backend.model, messages, max_tokens, self._gen)
        cached = self._cache_get(key)
        if cached is None and self._legacy_ok:
            cached = self._cache_get(self._key(self.backend.model, messages, max_tokens))
        if cached is not None:
            self._log(cached, 0.0, cached=True)
            return cached.text
        self._check_budget(messages, max_tokens)
        self._wait_for_rate_limit(sum(len(m["content"]) for m in messages) // 4)
        start = self._clock()
        result = self.backend.complete(messages, max_tokens)
        self._recent.append((start, result.input_tokens))
        if result.text.strip():  # an empty reply is retried next time, not kept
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
        # Worst case: ~3 chars per input token and the full output allowance, which on Gemini
        # includes the thinking tokens the backend adds on top of max_tokens.
        out = max_tokens + (self.cfg.thinking_budget or 0) + (self.cfg.thinking_headroom or 0)
        est = self._cost(sum(len(m["content"]) for m in messages) / 3, out)
        if self.spent + est > self.cap:
            raise BudgetExceeded(
                f"spent ${self.spent:.4f} + est ${est:.4f} would pass the ${self.cap:.2f} cap"
            )

    def _day_start(self, now: float) -> float:
        """Start of the current quota day: midnight in `rpd_reset_tz`, else 24h ago."""
        if not self.cfg.rpd_reset_tz:
            return now - 86400
        local = datetime.fromtimestamp(now, ZoneInfo(self.cfg.rpd_reset_tz))
        return local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()

    def _wait_for_rate_limit(self, est_tokens: int) -> None:
        """Raise when today's requests are used up; sleep while RPM or TPM would be passed."""
        cfg = self.cfg
        if cfg.tpm is not None and est_tokens > cfg.tpm:
            raise ContextTooLong(f"~{est_tokens} prompt tokens > {cfg.tpm} tokens/minute")
        now = self._clock()
        while self._recent and now - self._recent[0][0] >= 86400:
            self._recent.popleft()
        if cfg.rpd is not None:
            today = sum(1 for t, _ in self._recent if t >= self._day_start(now))
            if today >= cfg.rpd:
                raise QuotaExhausted(f"{self.backend.model}: {cfg.rpd} requests used today")
        while True:
            now = self._clock()
            minute = [(t, n) for t, n in self._recent if now - t < 60]
            wait = 0.0
            if cfg.rpm is not None and len(minute) >= cfg.rpm:
                wait = 60 - (now - minute[-cfg.rpm][0])
            if cfg.tpm is not None:
                excess = sum(n for _, n in minute) + est_tokens - cfg.tpm
                freed = 0
                for t, n in minute:  # oldest first: wait until enough tokens age out
                    if excess <= 0:
                        break
                    freed += n
                    if freed >= excess:
                        wait = max(wait, 60 - (now - t))
                        break
            if wait <= 0:
                return
            self._sleep(wait + 0.5)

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
        paid = not self.cfg.free and not cached
        for path in (self.ledger, self.spend_ledger if paid else None):
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a") as f:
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
