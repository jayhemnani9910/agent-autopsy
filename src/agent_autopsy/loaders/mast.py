"""MAST / MAD (arXiv 2503.13657). Trace-level failure-mode codes, no agent or step.

Layout (hf.co/datasets/mcemri/MAST-Data): <root>/MAD_full_dataset.json.
Codes 1.1-3.3 come from an LLM judge, not humans, so scores against them are "vs LLM judge".
Each trajectory is one raw log string in a framework-specific format; it is kept unsplit as a
single step. The human-labelled file is skipped: its rounds use different taxonomy revisions.
"""

from __future__ import annotations

import json
from pathlib import Path

from agent_autopsy.schema import Label, Step, Trace

CODES = [
    "1.1",
    "1.2",
    "1.3",
    "1.4",
    "1.5",
    "2.1",
    "2.2",
    "2.3",
    "2.4",
    "2.5",
    "2.6",
    "3.1",
    "3.2",
    "3.3",
]


def load_mast(root: Path) -> list[Trace]:
    records = json.loads((Path(root) / "MAD_full_dataset.json").read_text())
    return [_parse(i, r) for i, r in enumerate(records)]


def _parse(i: int, r: dict) -> Trace:
    ann = r["mast_annotation"]
    labels = [Label(agent=None, step=None, category=c) for c in CODES if ann.get(c) == 1]
    return Trace(
        id=f"{r['mas_name']}-{r['benchmark_name']}-{r['trace_id']}-{i}",
        source="mast",
        task="",
        steps=[Step(0, "unknown", r["trace"]["trajectory"], "")],
        labels=labels,
        meta={
            "mas_name": r["mas_name"],
            "llm_name": r.get("llm_name"),
            "benchmark_name": r["benchmark_name"],
            "unknown_categories": [c for c in CODES if ann.get(c) is None],
        },
    )
