from pathlib import Path

import pytest

from agent_autopsy import splits
from agent_autopsy.loaders import load
from agent_autopsy.schema import Step, Trace
from agent_autopsy.splits import DEV_SETS, TEST_SETS, WHOWHEN_HC_IN_AGENTRX, same_run

FIX = Path(__file__).parent / "fixtures"
DATA = Path(__file__).parents[1] / "data"


def _t(tid, contents):
    return Trace(tid, "x", "", [Step(i, "a", c) for i, c in enumerate(contents)], [])


def test_same_run_matches_shared_long_steps_only():
    long = [f"step {i} " + "x" * 100 for i in range(5)]
    assert same_run(_t("a", long), _t("b", long + ["extra " + "y" * 100]))
    assert not same_run(_t("a", long), _t("b", ["other " + "z" * 100]))
    assert not same_run(_t("a", ["short"]), _t("b", ["short"]))


def test_dev_drops_the_whowhen_runs_that_agentrx_relabels():
    assert "1" in WHOWHEN_HC_IN_AGENTRX  # the HC fixture is one of them
    assert not any(t.source == "whowhen-hc" for t in splits.dev_traces(FIX))
    assert {t.source for t in splits.test_traces(FIX)} == {"agentrx-magentic", "agentrx-tau"}


@pytest.mark.skipif(not (DATA / "agentrx").exists(), reason="needs scripts/download_data.sh")
def test_dev_and_test_share_no_runs_on_real_data():
    dev, test = splits.dev_traces(DATA), splits.test_traces(DATA)
    assert not {(t.source, t.id) for t in dev} & {(t.source, t.id) for t in test}
    assert not [(d.id, t.id) for d in dev for t in test if same_run(d, t)]
    # the excluded ids are exactly the relabelled runs
    hc = load("whowhen-hc", DATA)
    rx = load("agentrx-magentic", DATA)
    found = {h.id for h in hc if any(same_run(h, r) for r in rx)}
    assert found == WHOWHEN_HC_IN_AGENTRX and len(rx) == 44
    assert set(DEV_SETS).isdisjoint(TEST_SETS)


def test_mpbench_mast_ids_keep_only_runs_from_mast_logs():
    assert splits.mpbench_mast_ids(FIX) == ["80"]  # 113 re-annotates a Who&When run
