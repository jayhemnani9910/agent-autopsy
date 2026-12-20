import json
from pathlib import Path

import pytest

from agent_autopsy import report
from agent_autopsy.cli import main
from agent_autopsy.methods import Prediction
from agent_autopsy.schema import Label, Step, Trace

FIX = Path(__file__).parent / "fixtures"
LONG = [f"step {i} " + "x" * 100 for i in range(8)]
MAG = "5f982798-16b9-4051-ab57-cfc7ebdb2a91"  # the AgentRx Magentic fixture


def run(out: Path, run_id: str, rows: list[dict]) -> None:
    (out / run_id).mkdir(parents=True)
    (out / run_id / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def pred(tid, agent, step, raw=""):
    return {"trace_id": tid, "agent": agent, "step": step, "raw": raw}


def shared(tid, source, labels):
    return Trace(tid, source, "", [Step(i, f"A{i % 2}", c) for i, c in enumerate(LONG)], labels)


def test_collect_aligns_methods_across_datasets(tmp_path):
    run(tmp_path, "m", [pred(MAG, "x", 32)])
    run(tmp_path, "t", [pred("2", "x", 6)])
    run(tmp_path, "n", [pred("2", "x", 0, raw="error: context too long")])
    run(tmp_path, "o", [pred(MAG, None, None)])
    runs = {
        "good": {"agentrx-magentic": "m", "agentrx-tau": "t"},
        "bad": {"agentrx-magentic": "o", "agentrx-tau": "n"},
    }
    traces, preds, errors = report.collect(tmp_path, FIX, runs)
    assert [t.source for t in traces] == ["agentrx-magentic", "agentrx-tau"]
    assert [p.step for p in preds["good"]] == [32, 6]
    assert errors == {"good": [False, False], "bad": [False, True]}


def test_collect_refuses_missing_runs_and_mismatched_traces(tmp_path):
    run(tmp_path, "t", [pred("2", "x", 6)])
    run(tmp_path, "m", [pred(MAG, "x", 32)])
    with pytest.raises(FileNotFoundError):
        report.collect(tmp_path, FIX, {"a": {"agentrx-tau": "missing"}})
    with pytest.raises(ValueError):
        report.collect(tmp_path, FIX, {"a": {"agentrx-tau": "t"}, "b": {"agentrx-magentic": "m"}})


def test_build_prints_methods_paired_and_the_fitting_subset(tmp_path):
    run(tmp_path, "right", [pred("2", "x", 6)])
    run(tmp_path, "overflow", [pred("2", None, None, raw="error: context too long")])
    run(tmp_path, "right-m", [pred(MAG, "x", 32)])
    run(tmp_path, "fits-m", [pred(MAG, "x", 31)])
    runs = {
        "B": {"agentrx-tau": "right", "agentrx-magentic": "right-m"},
        "all-at-once": {"agentrx-tau": "overflow", "agentrx-magentic": "fits-m"},
    }
    out = report.build(tmp_path, FIX, runs, "B", "all-at-once", n=50)
    assert "## Methods (n = 2)" in out
    assert "| B | 1.000 [1.000, 1.000] |" in out
    assert "| all-at-once | +1.000" in out  # B minus all-at-once
    assert "n = 1, 1 left out" in out
    runs["all-at-once"]["agentrx-magentic"] = "overflow-m"
    run(tmp_path, "overflow-m", [pred(MAG, None, None, raw="error: context too long")])
    assert "left out" not in report.build(tmp_path, FIX, runs, "B", "all-at-once", n=50)


def test_label_flip_scores_the_same_predictions_against_both_label_sets():
    rx = shared("r", "agentrx-magentic", [Label("A1", 5, root_cause=True), Label("A0", 6)])
    ww = shared("w", "whowhen-hc", [Label("A0", 2)])
    other = shared("o", "agentrx-tau", [Label("A0", 1)])
    preds = {"late": [Prediction("A0", 6), Prediction("A0", 1)], "early": [Prediction("A0", 2)] * 2}
    out = report.label_flip_table([rx, other], preds, [ww])
    assert "n = 1 runs" in out
    assert "| late | 0.000 | 1.000 | 0.000 |" in out
    assert "| early | 0.000 | 0.000 | 1.000 |" in out


def test_disagreement_counts_shared_runs_and_mpbench_majority():
    rx = [shared("r", "agentrx-magentic", [Label("A1", 5, root_cause=True), Label("A0", 2)])]
    hc = [shared("w", "whowhen-hc", [Label("A0", 2)])]
    mp = {"w": shared("m", "mpbench-manual", [Label(None, 2), Label(None, 7)])}
    out = report.disagreement_table(rx, hc, mp)
    assert "on 1 shared runs" in out
    assert "| same step | 0 |" in out
    assert "| within ±3 steps | 1 |" in out
    assert "| Who&When step earlier than AgentRx root | 1 |" in out
    assert "| same agent | 0 |" in out
    assert "| Who&When step is any AgentRx-labelled failure | 1 |" in out
    assert "| MP-Bench majority includes AgentRx root | 0 |" in out
    assert "| MP-Bench majority includes Who&When step | 1 |" in out
    assert report.disagreement_table(rx, [], {}) == "(no shared runs)"


def test_report_cli_reads_the_run_ids_eval_writes(tmp_path, capsys):
    for method in ("random", "last_agent", "position_prior"):
        main(
            [
                "--data-dir",
                str(FIX),
                "eval",
                "--dataset",
                "agentrx-tau",
                "--method",
                method,
                "--out",
                str(tmp_path),
            ]
        )
        main(
            [
                "--data-dir",
                str(FIX),
                "eval",
                "--dataset",
                "agentrx-magentic",
                "--method",
                method,
                "--out",
                str(tmp_path),
            ]
        )
    for ds, tid, step in (("agentrx-tau", "2", 6), ("agentrx-magentic", MAG, 32)):
        for method in ("autopsy_b", "all_at_once"):
            run(tmp_path, f"{ds}-{method}-ollama_qwen3.5_9b-nogt", [pred(tid, "x", step)])
    capsys.readouterr()
    main(
        [
            "--data-dir",
            str(FIX),
            "report",
            "--split",
            "test",
            "--model",
            "ollama:qwen3.5:9b",
            "--no-ground-truth",
            "--n-boot",
            "50",
            "--out",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out
    assert "## Methods (n = 2)" in out and "| B | 1.000" in out
    assert "## Label disagreement" in out


def test_report_cli_mpbench_split_reads_the_mast_runs(tmp_path, capsys):
    for method in ("random", "last_agent", "position_prior"):
        main(["--data-dir", str(FIX), "eval", "--dataset", "mpbench-manual", "--ids", "80",
              "--method", method, "--out", str(tmp_path)])  # fmt: skip
    for method in ("autopsy_b", "all_at_once"):
        run_id = report_run_id("mpbench-manual", method, "80")
        run(tmp_path, run_id, [pred("80", "x", 2)])
    capsys.readouterr()
    main(["--data-dir", str(FIX), "report", "--split", "mpbench", "--model", "ollama:qwen3.5:9b",
          "--n-boot", "50", "--out", str(tmp_path)])  # fmt: skip
    out = capsys.readouterr().out
    assert "## Methods (n = 1)" in out and "| B | 1.000" in out
    assert "Label disagreement" not in out


def report_run_id(dataset, method, ids):
    import argparse

    from agent_autopsy.cli import _run_id

    ns = argparse.Namespace(
        method=method, model="ollama:qwen3.5:9b", no_ground_truth=False, strict_parse=False,
        ids=ids, limit=None,
    )  # fmt: skip
    return _run_id(dataset, ns)


def test_report_cli_missing_run_is_a_one_line_error(tmp_path, capsys):
    args = ["--data-dir", str(FIX), "report", "--split", "test", "--model", "m"]
    with pytest.raises(SystemExit) as e:
        main([*args, "--out", str(tmp_path)])
    assert str(e.value).startswith("autopsy report: random: no finished run at ")
    with pytest.raises(SystemExit) as e:
        main([*args, "--n-boot", "0"])
    assert e.value.code == 2 and "must be at least 1" in capsys.readouterr().err


def test_best_constant_picks_the_most_common_gold_step_per_source():
    def trace(source, gold):
        steps = [Step(i, f"A{i}", "x") for i in range(4)]
        return Trace("t", source, "task", steps, [Label(f"A{gold}", gold)])

    traces = [trace("s", 2), trace("s", 2), trace("s", 1), trace("u", 3)]
    assert [(p.agent, p.step) for p in report.best_constant(traces)] == [
        ("A2", 2),
        ("A2", 2),
        ("A2", 2),
        ("A3", 3),
    ]


def test_report_dev_no_trail_split_needs_no_trail_runs(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["--data-dir", str(FIX), "report", "--split", "dev-no-trail", "--model", "m",
              "--out", str(tmp_path)])  # fmt: skip
    assert str(e.value).endswith("/whowhen-hc-random/predictions.jsonl")  # not a TRAIL run


def test_annotator_table_scores_each_annotator_against_the_other_two():
    def trace(marks):
        t = Trace("t", "mpbench-manual", "task", [Step(i, "a", "x") for i in range(9)], [])
        t.meta["annotators"] = marks
        return t

    traces = [
        trace({"1": [3, 5], "2": [3], "3": [4, 3]}),  # everyone's earliest is 3
        trace({"1": [], "2": [6], "3": [7]}),  # 2 and 3 one step apart; no shared step
        trace({"1": [], "2": [2], "3": [2]}),  # the other two agree on 2, 1 marked none
    ]
    out = report.annotator_table(traces)
    assert "| 1 vs 2 | 1 | 1.000 | 1.000 |" in out
    assert "| 2 vs 3 | 3 | 0.667 | 1.000 |" in out
    assert "| 1 | 2 | 0.500 | 0.500 |" in out  # a miss when 1 marked nothing
    assert "| all | 4 | 0.750 | 0.750 |" in out
