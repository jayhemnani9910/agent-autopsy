import json
from pathlib import Path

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


def test_eval_llm_method_with_fake_backend_logs_cost(tmp_path):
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
        ]
    )
    ledger = tmp_path / "whowhen-ag-binary_search" / "ledger.jsonl"
    assert len(ledger.read_text().splitlines()) == 3  # 8 steps -> 3 halvings
