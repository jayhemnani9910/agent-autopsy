"""Dev/test split. Prompts and settings are tuned on dev only; test is run once per config.

All 44 AgentRx Magentic traces are Who&When Hand-Crafted runs with new labels (same steps,
matched by step content), so those 44 are left out of dev. The ids below were found by that
match; `same_run` repeats it so a test can check the split on any data.
"""

from __future__ import annotations

from pathlib import Path

from agent_autopsy.loaders import load
from agent_autopsy.schema import Trace

DEV_SETS = ("whowhen-hc", "whowhen-ag", "trail-gaia")
TEST_SETS = ("agentrx-magentic", "agentrx-tau")

WHOWHEN_HC_IN_AGENTRX = frozenset(
    "1 2 3 4 6 7 8 10 11 12 13 16 17 18 20 21 22 24 25 26 27 28 29 30 31 32 33 34 36 37 "
    "38 40 41 44 45 46 48 49 50 51 52 53 56 57".split()
)


def dev_traces(data_dir: Path) -> list[Trace]:
    return [
        t
        for name in DEV_SETS
        for t in load(name, data_dir)
        if not (name == "whowhen-hc" and t.id in WHOWHEN_HC_IN_AGENTRX)
    ]


def test_traces(data_dir: Path) -> list[Trace]:
    return [t for name in TEST_SETS for t in load(name, data_dir)]


def _signature(t: Trace) -> set[str]:
    return {" ".join(s.content.split())[:300] for s in t.steps if len(s.content.strip()) > 80}


def same_run(a: Trace, b: Trace) -> bool:
    """True when most long steps of the shorter trace also appear in the other."""
    sa, sb = _signature(a), _signature(b)
    return bool(sa and sb) and len(sa & sb) >= 0.9 * min(len(sa), len(sb))


def mpbench_mast_ids(data_dir: Path) -> list[str]:
    """MP-Bench manual runs that come from MAST logs, not from Who&When: runs that no dev or
    test set holds, so they were never used for tuning."""
    return [t.id for t in load("mpbench-manual", data_dir) if "/MAST/" in t.meta["log_source"]]
