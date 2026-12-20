"""Floors that need no LLM."""

from __future__ import annotations

import random as _random
import statistics
from collections import defaultdict
from collections.abc import Sequence

from agent_autopsy.methods import Prediction
from agent_autopsy.schema import Trace


def random_guess(trace: Trace, seed: int = 0, categories: list[str] | None = None) -> Prediction:
    """Agent and step drawn independently and uniformly, plus one category if a set is given.

    Seeded per trace, so a run is reproducible and does not depend on trace order.
    """
    rng = _random.Random(f"{seed}:{trace.source}:{trace.id}")
    agent = rng.choice(trace.agents) if trace.steps else None
    step = rng.randrange(len(trace.steps)) if trace.steps else None
    cats = [rng.choice(sorted(categories))] if categories else []
    return Prediction(agent=agent, step=step, categories=cats)


def last_agent(trace: Trace) -> Prediction:
    """Blame the final step and whoever took it."""
    if not trace.steps:
        return Prediction(agent=None, step=None)
    last = trace.steps[-1]
    return Prediction(agent=last.agent, step=last.index)


def learn_position_priors(traces: Sequence[Trace]) -> dict[str, float]:
    """Median relative position of the gold step (0 = first step, 1 = last), per source and
    pooled under "*". Learn it on dev only."""
    rel: dict[str, list[float]] = defaultdict(list)
    for t in traces:
        gold = t.primary
        if gold is not None and gold.step is not None and len(t.steps) > 1:
            r = gold.step / (len(t.steps) - 1)
            rel[t.source].append(r)
            rel["*"].append(r)
    return {source: statistics.median(rs) for source, rs in rel.items()}


def position_prior(trace: Trace, priors: dict[str, float]) -> Prediction:
    """Blame the step at the learned relative position of this source (pooled if the source
    was not in dev), and whoever took it."""
    if not trace.steps:
        return Prediction(agent=None, step=None)
    k = round(priors.get(trace.source, priors["*"]) * (len(trace.steps) - 1))
    return Prediction(agent=trace.steps[k].agent, step=k)
