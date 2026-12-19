"""Per-dataset summary: size, trace length, agents and label coverage."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import median

from agent_autopsy.schema import Trace


def dataset_stats(traces: Sequence[Trace]) -> dict:
    n = len(traces)
    lengths = [len(t.steps) for t in traces]
    labels = [lb for t in traces for lb in t.labels]

    def share(pred) -> float:
        return sum(1 for t in traces if pred(t)) / n if n else 0.0

    return {
        "traces": n,
        "steps_median": median(lengths) if lengths else 0,
        "steps_max": max(lengths, default=0),
        "agents_total": len({a for t in traces for a in t.agents}),
        "agents_per_trace": median(len(t.agents) for t in traces) if n else 0,
        "labels": len(labels),
        "with_label": share(lambda t: t.labels),
        "with_agent": share(lambda t: t.primary and t.primary.agent),
        "with_step": share(lambda t: t.primary and t.primary.step is not None),
        "with_category": share(lambda t: any(lb.category for lb in t.labels)),
        "with_root_cause": share(lambda t: any(lb.root_cause for lb in t.labels)),
        "labels_without_step": sum(lb.step is None for lb in labels),
    }
