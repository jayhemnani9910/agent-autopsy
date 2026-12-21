import pytest

from agent_autopsy.eval import (
    attribution_metrics,
    bootstrap_ci,
    category_f1,
    category_metrics,
    evaluate,
    paired_bootstrap_diff,
    upstream_substring_metrics,
)
from agent_autopsy.methods import Prediction
from agent_autopsy.schema import Label, Step, Trace


def trace(labels, n_steps=10, tid="t"):
    steps = [Step(i, f"A{i % 2}", "") for i in range(n_steps)]
    return Trace(id=tid, source="test", task="", steps=steps, labels=labels)


def test_agent_and_step_accuracy_hand_computed():
    traces = [
        trace([Label("WebSurfer", 4)]),
        trace([Label("Orchestrator", 2)]),
        trace([Label("Coder", 9)]),
        trace([Label("Coder", 0)]),
    ]
    preds = [
        Prediction("websurfer", 4),  # agent hit (case-insensitive), step hit
        Prediction("Orchestrator", 3),  # agent hit, step off by 1
        Prediction("WebSurfer", 5),  # miss, off by 4
        Prediction(None, None),  # missing prediction counts as wrong
    ]
    m = attribution_metrics(traces, preds)
    assert m["n_agent"] == 4 and m["n_step"] == 4
    assert m["agent_acc"] == 2 / 4
    assert m["step_acc"] == 1 / 4
    assert m["step_acc_pm1"] == 2 / 4
    assert m["step_acc_pm3"] == 2 / 4
    assert m["step_acc_pm5"] == 3 / 4


def test_root_cause_vs_any_failure():
    # Root cause at 7, symptoms at 2 and 5. Predicting a symptom is an any-failure hit only.
    t = trace([Label("A", 2), Label("B", 5), Label("C", 7, root_cause=True)])
    assert t.primary.step == 7
    m = attribution_metrics([t, t], [Prediction("B", 5), Prediction("C", 7)])
    assert m["step_acc"] == 1 / 2
    assert m["any_failure_step_acc"] == 2 / 2
    assert m["agent_acc"] == 1 / 2


def test_primary_without_root_is_earliest_step():
    t = trace([Label("B", 5), Label("A", 2), Label("X", None)])
    assert t.primary.step == 2


def test_traces_without_step_labels_are_skipped():
    t = trace([Label(None, None, category="1.1")])
    m = attribution_metrics([t], [Prediction("A0", 0)])
    assert m["n_agent"] == 0 and m["agent_acc"] is None
    assert m["n_step"] == 0 and m["step_acc"] is None


def test_category_f1_hand_computed():
    gold = [{"a", "b"}, {"a"}, set()]
    pred = [{"a"}, {"b"}, {"c"}]
    # a: tp=1 fp=0 fn=1 -> F1 2/3; b: tp=0 fp=1 fn=1 -> 0; c: tp=0 fp=1 fn=0 -> 0
    # micro: tp=1 fp=2 fn=2 -> 2*1/(2*1+2+2) = 1/3
    m = category_f1(gold, pred, ["a", "b", "c", "d"])
    assert m["micro_f1"] == pytest.approx(1 / 3)
    assert m["per_code"] == pytest.approx({"a": 2 / 3, "b": 0.0, "c": 0.0})
    assert m["macro_f1"] == pytest.approx((2 / 3) / 3)


def test_category_f1_skips_unknown_codes():
    m = category_f1([{"a"}], [{"a", "b"}], ["a", "b"], unknown=[{"b"}])
    assert m["micro_f1"] == 1.0
    assert "b" not in m["per_code"]


def test_category_metrics_single_label_uses_primary():
    t = trace([Label("A", 1, category="x"), Label("B", 3, category="y", root_cause=True)])
    m = category_metrics([t], [Prediction("B", 3, categories=["y"])])
    assert m["micro_f1"] == 1.0


def test_evaluate_reports_categories_only_when_present():
    plain = evaluate([trace([Label("A0", 0)])], [Prediction("A0", 0)])
    assert "category_micro_f1" not in plain and plain["step_acc"] == 1.0
    cat = evaluate([trace([Label("A0", 0, category="x")])], [Prediction("A0", 0, categories=["x"])])
    assert cat["category_micro_f1"] == 1.0


def test_upstream_substring_matches_like_the_paper():
    traces = [trace([Label("WebSurfer", 1)]), trace([Label("Orchestrator", 3)])]
    preds = [Prediction("WebSurfer", 12), Prediction("orchestrator", 3)]
    m = upstream_substring_metrics(traces, preds)
    assert m["upstream_substring_step_acc"] == 2 / 2  # "1" in "12" counts upstream
    assert m["upstream_substring_agent_acc"] == 1 / 2  # case-sensitive upstream
    exact = attribution_metrics(traces, preds)
    assert exact["step_acc"] == 1 / 2 and exact["agent_acc"] == 2 / 2


def _step_acc(ts, ps):
    return attribution_metrics(ts, ps)["step_acc"]


def test_bootstrap_ci_brackets_the_estimate_and_is_reproducible():
    traces = [trace([Label("A0", i % 10)], tid=str(i)) for i in range(40)]
    preds = [Prediction("A0", i % 10 if i < 10 else None) for i in range(40)]  # 10/40 right
    lo, hi = bootstrap_ci(traces, preds, _step_acc, n=500)
    assert lo < 0.25 < hi
    assert 0.0 < lo and hi < 0.5
    assert (lo, hi) == bootstrap_ci(traces, preds, _step_acc, n=500)


def test_bootstrap_ci_is_a_point_when_every_trace_agrees():
    traces = [trace([Label("A0", 3)], tid=str(i)) for i in range(20)]
    preds = [Prediction("A0", 3)] * 20
    assert bootstrap_ci(traces, preds, _step_acc, n=200) == (1.0, 1.0)


def test_bootstrap_ci_keeps_pairs_for_a_gap():
    # prediction always hits a symptom (step 7) but never the root (step 2): gap is exactly 1
    traces = [
        trace([Label("A0", 2, root_cause=True), Label("A1", 7)], tid=str(i)) for i in range(15)
    ]
    preds = [Prediction("A1", 7)] * 15

    def gap(ts, ps):
        m = attribution_metrics(ts, ps)
        return m["any_failure_step_acc"] - m["step_acc"]

    assert bootstrap_ci(traces, preds, gap, n=200) == (1.0, 1.0)


def test_bootstrap_ci_rejects_a_stat_that_is_never_defined():
    with pytest.raises(ValueError):
        bootstrap_ci([trace([])], [Prediction(None, None)], lambda ts, ps: None, n=10)


def test_paired_bootstrap_diff_sees_a_consistent_edge():
    traces = [trace([Label("A0", 3)], tid=str(i)) for i in range(30)]
    a = [Prediction("A0", 3 if i % 2 == 0 else 1) for i in range(30)]  # 15/30
    b = [Prediction("A0", 3 if i % 6 == 0 else 1) for i in range(30)]  # 5/30, subset of a
    out = paired_bootstrap_diff(traces, a, b, n=500)
    assert out["diff"] == pytest.approx(1 / 3)
    assert 0 < out["ci"][0] < out["ci"][1]
    assert out["p_a_not_better"] < 0.01
    same = paired_bootstrap_diff(traces, a, a, n=100)
    assert same["diff"] == 0 and same["ci"] == (0, 0) and same["p_a_not_better"] == 1


def test_paired_bootstrap_diff_is_a_clear_error_when_undefined():
    no_step = Trace("t", "s", "task", [Step(0, "a", "x")], [Label("a", None)])
    with pytest.raises(ValueError, match="undefined"):
        paired_bootstrap_diff([no_step], [Prediction("a", 0)], [Prediction("a", 0)])


def test_evaluate_counts_unparsed_predictions():
    t = Trace("t", "s", "task", [Step(0, "a", "x")], [Label("a", 0)])
    out = evaluate([t, t], [Prediction("a", 0), Prediction(None, None, parsed=False)])
    assert out["n_unparsed"] == 1
