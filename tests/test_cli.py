import json
from pathlib import Path

import pytest

from agent_autopsy.cli import main

FIX = Path(__file__).parent / "fixtures"


def test_stats(capsys):
    main(["--data-dir", str(FIX), "stats", "--dataset", "whowhen-hc", "--dataset", "mast"])
    out = capsys.readouterr().out
    assert "| whowhen-hc | 1 |" in out and "| mast | 3 |" in out


def test_eval_writes_predictions_and_metrics(tmp_path, capsys):
    main(
        [
            "--data-dir",
            str(FIX),
            "eval",
            "--dataset",
            "agentrx-magentic",
            "--method",
            "last_agent",
            "--out",
            str(tmp_path),
        ]
    )
    run = tmp_path / "agentrx-magentic-last_agent"
    pred = json.loads((run / "predictions.jsonl").read_text())
    assert pred["trace_id"] == "5f982798-16b9-4051-ab57-cfc7ebdb2a91"
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["n_traces"] == 1
    assert "agentrx-magentic" in capsys.readouterr().out


def run_fake(tmp_path, *extra):
    main(
        [
            "--data-dir",
            str(FIX),
            "eval",
            "--dataset",
            "whowhen-ag",
            "--method",
            "binary_search",
            "--model",
            "fake",
            "--out",
            str(tmp_path),
            *extra,
        ]
    )
    return [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]


def test_eval_llm_method_with_fake_backend_logs_calls(tmp_path):
    rows = run_fake(tmp_path)
    assert len(rows) == 3  # 8 steps -> 3 halvings
    assert {r["tag"] for r in rows} == {"whowhen-ag-binary_search-fake/3"}
    metrics = json.loads((tmp_path / "whowhen-ag-binary_search-fake" / "metrics.json").read_text())
    assert metrics["llm_calls"] == 3 and metrics["n_errors"] == 0


def test_rerun_resumes_from_cache(tmp_path):
    run_fake(tmp_path)
    rows = run_fake(tmp_path)
    assert [r["cached"] for r in rows] == [False] * 3 + [True] * 3


def test_no_ground_truth_gets_its_own_run(tmp_path):
    run_fake(tmp_path, "--no-ground-truth")
    assert (tmp_path / "whowhen-ag-binary_search-fake-nogt" / "metrics.json").exists()


def test_quota_stop_exits_2_and_keeps_partial(tmp_path):
    cfg = tmp_path / "models.toml"
    cfg.write_text("[budget]\ncap_usd = 1.0\n[models.fake]\nfree = true\nrpd = 1\n")
    with pytest.raises(SystemExit) as e:
        run_fake(tmp_path, "--config", str(cfg))
    assert e.value.code == 2
    run = tmp_path / "whowhen-ag-binary_search-fake"
    assert (run / "predictions.partial.jsonl").exists()
    assert not (run / "metrics.json").exists()


def test_a_non_default_seed_gets_its_own_run(tmp_path):
    args = ["--data-dir", str(FIX), "eval", "--dataset", "mast", "--method", "random"]
    main([*args, "--out", str(tmp_path)])
    main([*args, "--seed", "3", "--out", str(tmp_path)])
    main([*args[:-1], "last_agent", "--seed", "3", "--out", str(tmp_path)])
    assert sorted(p.name for p in tmp_path.glob("mast-*")) == [
        "mast-last_agent",
        "mast-random",
        "mast-random-seed3",
    ]


def test_ids_filter(tmp_path):
    main(
        [
            "--data-dir",
            str(FIX),
            "eval",
            "--dataset",
            "mast",
            "--method",
            "last_agent",
            "--ids",
            "ChatDev-ProgramDev-3-1",
            "--out",
            str(tmp_path),
        ]
    )
    (run,) = tmp_path.glob("mast-last_agent-ids*")  # a subset never overwrites a full run
    lines = (run / "predictions.jsonl").read_text().splitlines()
    assert [json.loads(x)["trace_id"] for x in lines] == ["ChatDev-ProgramDev-3-1"]


def test_category_vocab_comes_from_the_whole_dataset_not_the_filtered_traces(tmp_path, monkeypatch):
    from agent_autopsy.methods import baselines

    seen = []
    real = baselines.random_guess
    monkeypatch.setattr(
        baselines, "random_guess", lambda t, seed, categories: seen.append(categories) or real(t)
    )
    args = ["--data-dir", str(FIX), "eval", "--dataset", "mast", "--method", "random"]
    main([*args, "--ids", "ChatDev-ProgramDev-0-0", "--out", str(tmp_path)])
    assert seen == [["2.2", "2.3"]]  # that trace has no gold categories of its own


def test_tau_cf_picks_the_flagged_step_with_the_largest_executed_delta(
    tmp_path, capsys, monkeypatch
):
    from agent_autopsy import tau_replay

    run = tmp_path / "b-run"
    run.mkdir()
    raw = json.dumps({"symptoms": [[4, "x"], [6, "y"], [9, "z"]]})
    pred = {"trace_id": "2", "agent": "assistant", "step": 4, "raw": raw}
    overflow = {"trace_id": "2", "agent": None, "step": None, "raw": "error: too long"}
    (run / "predictions.jsonl").write_text(json.dumps(pred) + "\n" + json.dumps(overflow) + "\n")

    def fake(task, traj, candidates, llm, samples, max_steps):
        return {k: {"redo": 0.0, "keep": 0.0, "delta": 1.0 if k == 6 else 0.0} for k in candidates}

    monkeypatch.setattr(tau_replay, "executed_deltas", fake)
    main(["--data-dir", str(FIX), "tau-cf", "--model", "ollama:qwen3.5:9b",
          "--symptoms-from", "b-run", "--out", str(tmp_path)])  # fmt: skip
    out = capsys.readouterr().out
    row = json.loads(out.splitlines()[0])
    assert (row["root"], row["b_pick"], row["executed_pick"]) == (6, 4, 6)
    assert "| AgentRx root among B's flagged steps | 1 |" in out
    assert "| B's pick (earliest flagged) is the root | 0 |" in out
    assert "| largest executed delta is the root | 1 |" in out
    assert "| every delta = 0 | 0 |" in out
    assert "| largest delta shared by 2+ flagged steps | 0 |" in out
    assert "skipped 1 predictions with no symptoms" in out


def test_every_command_reads_keys_from_dotenv(tmp_path, monkeypatch):
    import os

    monkeypatch.setattr(os, "environ", {})
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=from-dotenv\n")
    main(["--data-dir", str(FIX), "stats", "--dataset", "mast"])
    assert os.environ["GEMINI_API_KEY"] == "from-dotenv"


def test_tau_cf_keeps_finished_rows_and_exits_2_on_quota(tmp_path, monkeypatch):
    from agent_autopsy import tau_replay
    from agent_autopsy.llm import QuotaExhausted

    run = tmp_path / "b-run"
    run.mkdir()
    pred = {"trace_id": "2", "agent": "a", "step": 4, "raw": json.dumps({"symptoms": [[4, "x"]]})}
    (run / "predictions.jsonl").write_text((json.dumps(pred) + "\n") * 2)
    calls = []

    def fake(task, traj, candidates, llm, samples, max_steps):
        calls.append(1)
        if len(calls) == 2:
            raise QuotaExhausted("daily quota")
        return {k: {"redo": 0.0, "keep": 0.0, "delta": 0.0} for k in candidates}

    monkeypatch.setattr(tau_replay, "executed_deltas", fake)
    with pytest.raises(SystemExit) as e:
        main(["--data-dir", str(FIX), "tau-cf", "--model", "ollama:qwen3.5:9b",
              "--symptoms-from", "b-run", "--out", str(tmp_path)])  # fmt: skip
    assert e.value.code == 2
    results = tmp_path / "agentrx-tau-tau_cf-ollama_qwen3.5_9b" / "results.jsonl"
    assert len(results.read_text().splitlines()) == 1


def test_position_prior_is_learned_on_dev_and_saved_with_the_metrics(tmp_path):
    args = ["--data-dir", str(FIX), "eval", "--dataset", "agentrx-tau", "--method"]
    main([*args, "position_prior", "--out", str(tmp_path)])
    metrics = json.loads((tmp_path / "agentrx-tau-position_prior" / "metrics.json").read_text())
    assert set(metrics["position_priors"]) >= {"*"}
