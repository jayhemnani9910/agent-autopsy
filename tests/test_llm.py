import json

import pytest

from agent_autopsy.backends import get_backend
from agent_autopsy.config import ModelConfig
from agent_autopsy.llm import (
    LLM,
    BudgetExceeded,
    ContextTooLong,
    FakeLLM,
    QuotaExhausted,
    read_ledger,
    summarize_ledger,
)

MSG = [{"role": "user", "content": "one two three"}]
PAID = ModelConfig(price_in=1.0, price_out=2.0)


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_fake_replies_in_order_then_repeats_last():
    fake = FakeLLM(["a", "b"])
    llm = LLM(fake)
    assert [llm(MSG), llm(MSG), llm(MSG)] == ["a", "b", "b"]
    assert len(fake.calls) == 3


def test_ledger_logs_tokens_and_cost(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    llm = LLM(FakeLLM(["four five"]), ledger=ledger, cfg=PAID)
    llm.tag = "trace-1"
    llm(MSG)
    (row,) = rows(ledger)
    assert row["tag"] == "trace-1" and row["model"] == "fake" and row["free"] is False
    assert (row["input_tokens"], row["output_tokens"]) == (3, 2)
    assert row["cost_usd"] == pytest.approx((3 * 1.0 + 2 * 2.0) / 1e6)
    assert row["cached"] is False


def test_free_tier_is_zero_cost_but_counts_tokens(tmp_path):
    ledger = tmp_path / "l.jsonl"
    LLM(FakeLLM(["x y"]), ledger=ledger, cfg=ModelConfig(free=True))(MSG)
    (row,) = rows(ledger)
    assert row["cost_usd"] == 0.0 and row["free"] is True
    assert (row["input_tokens"], row["output_tokens"]) == (3, 2)


def test_cache_hit_skips_backend_and_costs_nothing(tmp_path):
    fake = FakeLLM(["first", "second"])
    llm = LLM(fake, ledger=tmp_path / "l.jsonl", cache_dir=tmp_path / "c", cfg=PAID)
    assert llm(MSG) == "first"
    assert llm(MSG) == "first"
    assert len(fake.calls) == 1
    s = summarize_ledger(tmp_path / "l.jsonl")
    assert s["calls"] == 2 and s["cached"] == 1
    assert s["input_tokens"] == 3
    assert s["cost_usd"] == pytest.approx((3 * 1.0 + 1 * 2.0) / 1e6)


def test_paid_model_without_price_is_refused():
    with pytest.raises(ValueError):
        LLM(FakeLLM(), cfg=ModelConfig(free=False))


def test_budget_cap_counts_spend_already_in_ledger(tmp_path):
    ledger = tmp_path / "l.jsonl"
    # $1 per 1M tokens in and out; earlier paid calls already spent $0.99999 of a $1 cap
    old = {
        "ts": 0,
        "model": "other",
        "tag": "",
        "input_tokens": 0,
        "output_tokens": 0,
        "latency_s": 0,
        "cost_usd": 0.99999,
        "free": False,
        "cached": False,
    }
    free_row = {**old, "cost_usd": 5.0, "free": True}  # free rows never count
    ledger.write_text(json.dumps(old) + "\n" + json.dumps(free_row) + "\n")
    cfg = ModelConfig(price_in=1.0, price_out=1.0)
    llm = LLM(FakeLLM(["ok"]), ledger=ledger, cfg=cfg, budget_cap_usd=1.0)
    assert llm.spent == pytest.approx(0.99999)
    llm([{"role": "user", "content": "hi"}], max_tokens=5)  # est ~$0.000006 fits
    with pytest.raises(BudgetExceeded):
        llm([{"role": "user", "content": "hi"}], max_tokens=20)  # est $0.00002 does not
    assert len(rows(ledger)) == 3


def test_rpd_raises_quota_exhausted(tmp_path):
    clock = Clock()
    llm = LLM(
        FakeLLM(["a"]),
        ledger=tmp_path / "l.jsonl",
        cfg=ModelConfig(free=True, rpd=2),
        clock=clock,
        sleep=clock.sleep,
    )
    llm(MSG)
    llm([{"role": "user", "content": "other"}])
    with pytest.raises(QuotaExhausted):
        llm([{"role": "user", "content": "third"}])
    # the window is read back from the ledger, so a new process is limited too
    again = LLM(
        FakeLLM(["a"]),
        ledger=tmp_path / "l.jsonl",
        cfg=ModelConfig(free=True, rpd=2),
        clock=clock,
        sleep=clock.sleep,
    )
    with pytest.raises(QuotaExhausted):
        again([{"role": "user", "content": "fourth"}])
    clock.t += 86400
    assert again([{"role": "user", "content": "fourth"}]) == "a"


def test_rpm_sleeps_until_window_frees(tmp_path):
    clock = Clock()
    llm = LLM(FakeLLM(["a"]), cfg=ModelConfig(free=True, rpm=2), clock=clock, sleep=clock.sleep)
    for i in range(3):
        llm([{"role": "user", "content": str(i)}])
        clock.t += 1
    assert clock.slept == [pytest.approx(58.5)]


def test_get_backend():
    assert get_backend("fake", ModelConfig(free=True)).model == "fake"
    with pytest.raises(ValueError):
        get_backend("openai:gpt-4o", ModelConfig())


def test_tpm_waits_for_tokens_to_age_out():
    clock = Clock()
    fake = FakeLLM(["a"])  # FakeLLM counts words as input tokens
    llm = LLM(fake, cfg=ModelConfig(free=True, tpm=100), clock=clock, sleep=clock.sleep)
    big = [{"role": "user", "content": " ".join(["w"] * 60)}]  # 60 tokens, ~30 by estimate
    llm(big)
    clock.t += 10
    llm([{"role": "user", "content": " ".join(["x"] * 60)}])  # 60 + 30 est <= 100: no wait
    assert clock.slept == []
    clock.t += 10
    llm([{"role": "user", "content": " ".join(["y"] * 60)}])  # 120 + 30 > 100: wait
    assert clock.slept == [pytest.approx(40.5)]  # until the first call is 60s old


def test_prompt_larger_than_tpm_is_refused():
    llm = LLM(FakeLLM(["a"]), cfg=ModelConfig(free=True, tpm=10))
    with pytest.raises(ContextTooLong):
        llm([{"role": "user", "content": "x" * 400}])


def test_rpd_resets_at_midnight_in_given_timezone(tmp_path):
    # 2026-12-19 07:59:00 UTC = 23:59 Pacific (PST, UTC-8)
    clock = Clock(1797667140.0)
    cfg = ModelConfig(free=True, rpd=1, rpd_reset_tz="America/Los_Angeles")
    llm = LLM(FakeLLM(["a"]), cfg=cfg, clock=clock, sleep=clock.sleep)
    llm(MSG)
    with pytest.raises(QuotaExhausted):
        llm([{"role": "user", "content": "again"}])
    clock.t += 120  # 00:01 Pacific: a new quota day, though only 2 minutes passed
    assert llm([{"role": "user", "content": "again"}]) == "a"


def test_paid_calls_refused_when_ledger_lost_but_cache_remains(tmp_path):
    ledger, cache = tmp_path / "l.jsonl", tmp_path / "c"
    LLM(FakeLLM(["a"]), ledger=ledger, cache_dir=cache, cfg=PAID)(MSG)
    ledger.unlink()
    with pytest.raises(BudgetExceeded, match="missing"):
        LLM(FakeLLM(["a"]), ledger=ledger, cache_dir=cache, cfg=PAID)
    # free models are not affected
    LLM(FakeLLM(["a"]), ledger=ledger, cache_dir=cache, cfg=ModelConfig(free=True))
    # an explicit reset: create the ledger empty
    ledger.touch()
    assert LLM(FakeLLM(["a"]), ledger=ledger, cache_dir=cache, cfg=PAID).spent == 0.0


def test_cache_key_includes_generation_settings(tmp_path):
    cache = tmp_path / "c"
    fake = FakeLLM(["a", "b", "c"])
    assert LLM(fake, cache_dir=cache, cfg=ModelConfig(free=True, think=False))(MSG) == "a"
    assert LLM(fake, cache_dir=cache, cfg=ModelConfig(free=True, think=False))(MSG) == "a"
    assert LLM(fake, cache_dir=cache, cfg=ModelConfig(free=True, think=True))(MSG) == "b"
    assert LLM(fake, cache_dir=cache, cfg=ModelConfig(free=True, num_ctx=8))(MSG) == "c"
    assert len(fake.calls) == 3


def test_old_cache_entries_hit_only_under_the_settings_first_seen(tmp_path):
    import hashlib

    cache = tmp_path / "c"
    cache.mkdir()
    old_key = hashlib.sha256(json.dumps(["fake", MSG, 1024], sort_keys=True).encode()).hexdigest()
    (cache / f"{old_key}.json").write_text(
        json.dumps({"text": "old", "input_tokens": 1, "output_tokens": 1})
    )
    same = ModelConfig(free=True, think=False)
    assert LLM(FakeLLM(["new"]), cache_dir=cache, cfg=same)(MSG) == "old"
    assert LLM(FakeLLM(["new"]), cache_dir=cache, cfg=same)(MSG) == "old"
    changed = ModelConfig(free=True, think=True)
    assert LLM(FakeLLM(["new"]), cache_dir=cache, cfg=changed)(MSG) == "new"


def test_empty_reply_is_not_cached(tmp_path):
    fake = FakeLLM(["", "ok"])
    llm = LLM(fake, cache_dir=tmp_path / "c")
    assert llm(MSG) == ""
    assert llm(MSG) == "ok"
    assert llm(MSG) == "ok" and len(fake.calls) == 2


def test_budget_precheck_prices_thinking_tokens():
    # $1 per 1M output tokens: 1,000 + 999,000 thinking headroom is a $1 worst case.
    cfg = ModelConfig(price_in=0.0, price_out=1.0, thinking_headroom=999_000)
    with pytest.raises(BudgetExceeded):
        LLM(FakeLLM(["a"]), cfg=cfg, budget_cap_usd=0.5)(MSG, max_tokens=1000)
    LLM(FakeLLM(["a"]), cfg=ModelConfig(price_in=0.0, price_out=1.0), budget_cap_usd=0.5)(
        MSG, max_tokens=1000
    )


def test_spend_ledger_carries_the_cap_across_out_dirs(tmp_path):
    spend = tmp_path / "spend.jsonl"
    first = LLM(
        FakeLLM(["a b"]), ledger=tmp_path / "run1" / "l.jsonl", cfg=PAID, spend_ledger=spend
    )
    first(MSG)
    second = LLM(FakeLLM(["x"]), ledger=tmp_path / "run2" / "l.jsonl", cfg=PAID, spend_ledger=spend)
    assert second.spent == pytest.approx(first.spent) and second.spent > 0
    free = LLM(FakeLLM(["x"]), cfg=ModelConfig(free=True), spend_ledger=spend)
    free(MSG)
    assert len(read_ledger(spend)) == 1  # free calls never count toward the cap


def test_spend_ledger_is_only_written_by_paid_calls(tmp_path):
    spend = tmp_path / "spend.jsonl"
    LLM(FakeLLM(["x"]), cfg=ModelConfig(free=True), spend_ledger=spend)(MSG)
    assert not spend.exists()
