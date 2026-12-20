import json
from pathlib import Path

from agent_autopsy.loaders import load
from agent_autopsy.loaders.mpbench import _majority_labels
from agent_autopsy.loaders.trail import _read_lenient
from agent_autopsy.schema import Step

FIX = Path(__file__).parent / "fixtures"


def test_whowhen_hand_crafted_step_is_zero_based():
    (t,) = load("whowhen-hc", FIX)
    gold = t.primary
    assert (gold.agent, gold.step) == ("WebSurfer", 12)
    assert t.steps[12].agent == "WebSurfer"
    assert t.steps[11].speaker == "Orchestrator (thought)"
    assert t.steps[11].agent == "Orchestrator"
    assert t.ground_truth == "Renzo Gracie Jiu-Jitsu Wall Street"
    assert t.task.startswith("Where can I take martial arts classes")


def test_whowhen_algorithm_generated_uses_name_field():
    (t,) = load("whowhen-ag", FIX)
    assert (t.primary.agent, t.primary.step) == ("Verification_Expert", 4)
    assert t.steps[4].agent == "Verification_Expert"
    assert t.steps[3].agent == "Computer_terminal"


def test_agentrx_magentic_root_cause_and_one_based_steps():
    (t,) = load("agentrx-magentic", FIX)
    assert len(t.labels) == 3
    root = t.primary
    assert root.root_cause and root.category == "Invention of new information"
    assert root.step == 32  # step_number 33, 1-based
    assert t.steps[32].agent == "FileSurfer"
    assert [lb.step for lb in t.labels] == [12, 16, 32]
    assert all(t.steps[lb.step].agent == "WebSurfer" for lb in t.labels[:2])


def test_agentrx_tau_counts_system_message():
    (t,) = load("agentrx-tau", FIX)
    assert t.steps[0].agent == "system"
    first = t.labels[0]
    assert first.step == 2 and t.steps[2].agent == "assistant"
    assert t.task.startswith("Hey!")


def test_trail_span_ids_map_to_dfs_steps():
    (t,) = load("trail-gaia", FIX)
    assert len(t.steps) == 11
    assert [lb.step for lb in t.labels] == [6, 8, 8]
    assert t.steps[6].content.startswith("LiteLLMModel.__call__")
    assert t.steps[6].agent == "CodeAgent"
    assert t.steps[0].agent == "system"
    assert t.primary.step == 6  # no root cause in TRAIL: earliest error
    assert t.labels[1].extra["impact"] == "HIGH"


def test_trail_lenient_json(tmp_path):
    p = tmp_path / "a.json"
    p.write_text('{"errors": [{"location": "x"},\n]}')
    assert _read_lenient(p) == {"errors": [{"location": "x"}]}


def test_mast_codes_and_unknowns():
    traces = load("mast", FIX)
    assert [sorted(lb.category for lb in t.labels) for t in traces] == [[], ["2.2", "2.3"], []]
    assert traces[0].meta["unknown_categories"] == []
    assert len(traces[2].meta["unknown_categories"]) == 14
    assert all(len(t.steps) == 1 and lb.step is None for t in traces for lb in t.labels)


def test_fixtures_are_small():
    assert sum(p.stat().st_size for p in FIX.rglob("*.json")) < 300_000
    json.loads((FIX / "mast" / "MAD_full_dataset.json").read_text())


def test_mpbench_automatic_majority_labels_on_whowhen_steps():
    (t,) = load("mpbench-auto", FIX)
    assert t.id == "3" and t.steps == load("whowhen-ag", FIX)[0].steps
    # votes: step 2 x2, 4 x3, 6 x3, 7 x1 -> majority is 2, 4, 6
    assert [(lb.step, lb.extra["votes"]) for lb in t.labels] == [(2, 2), (4, 3), (6, 3)]
    assert t.labels[1].agent == "Verification_Expert"
    assert t.primary.step == 2  # no root-cause flag: earliest majority step
    assert t.meta["vote_ranking"] == [4, 6, 2, 7]  # upstream nDCG order: votes, then step


def test_mpbench_manual_reads_console_logs_and_whowhen_runs():
    by_id = {t.id: t for t in load("mpbench-manual", FIX)}
    log = by_id["80"]
    assert [s.agent for s in log.steps] == [
        "user",
        "MagenticOneOrchestrator",
        "WebSurfer",
        "MagenticOneOrchestrator",
        "Assistant",
    ]  # blocks before the scenario marker are dropped
    assert log.steps[1].content == "turn 1 text"
    assert [lb.step for lb in log.labels] == [2, 4]
    assert (log.task, log.ground_truth) == ("What is 2 + 2?", "4")
    hc = by_id["113"]
    assert hc.steps == load("whowhen-hc", FIX)[0].steps
    assert [lb.step for lb in hc.labels] == [12, 20]


def test_mpbench_category_needs_two_annotators_to_agree():
    def mark(cat):
        return {"annotation": [{"step": 0, "fail_annotation": "1", "fail_category": cat}]}

    steps = [Step(0, "a", "x")]
    (label,) = _majority_labels([mark(c) for c in ["Zeta", "Alpha", "Alpha"]], steps)
    assert label.category == "Alpha"
    (label,) = _majority_labels([mark(c) for c in ["Zeta", "Alpha", "Mid"]], steps)
    assert label.category is None and label.extra["categories"] == ["Zeta", "Alpha", "Mid"]
    (label,) = _majority_labels([mark(c) for c in ["", "", "Mid"]], steps)
    assert label.category is None
