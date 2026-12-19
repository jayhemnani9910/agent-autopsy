import json

import pytest

from agent_autopsy.llm import LLM, FakeLLM, get_backend, summarize_ledger

MSG = [{"role": "user", "content": "one two three"}]


def test_fake_replies_in_order_then_repeats_last():
    fake = FakeLLM(["a", "b"])
    llm = LLM(fake)
    assert [llm(MSG), llm(MSG), llm(MSG)] == ["a", "b", "b"]
    assert len(fake.calls) == 3


def test_ledger_logs_tokens_and_cost(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    llm = LLM(FakeLLM(["four five"]), ledger=ledger, price=(1.0, 2.0))
    llm.tag = "trace-1"
    llm(MSG)
    (row,) = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert row["tag"] == "trace-1" and row["model"] == "fake"
    assert (row["input_tokens"], row["output_tokens"]) == (3, 2)
    assert row["cost_usd"] == pytest.approx((3 * 1.0 + 2 * 2.0) / 1e6)
    assert row["cached"] is False


def test_cache_hit_skips_backend_and_costs_nothing(tmp_path):
    fake = FakeLLM(["first", "second"])
    llm = LLM(fake, ledger=tmp_path / "l.jsonl", cache_dir=tmp_path / "c", price=(1.0, 1.0))
    assert llm(MSG) == "first"
    assert llm(MSG) == "first"
    assert len(fake.calls) == 1
    s = summarize_ledger(tmp_path / "l.jsonl")
    assert s["calls"] == 2 and s["cached"] == 1
    assert s["input_tokens"] == 3
    assert s["cost_usd"] == pytest.approx(4 / 1e6)


def test_cost_is_none_without_price(tmp_path):
    LLM(FakeLLM(["x"]), ledger=tmp_path / "l.jsonl")(MSG)
    assert summarize_ledger(tmp_path / "l.jsonl")["cost_usd"] is None


def test_unwired_provider_raises():
    assert get_backend("fake").model == "fake"
    with pytest.raises(NotImplementedError):
        get_backend("openai:gpt-4o")
