"""Floors that need no LLM."""

from __future__ import annotations

import random as _random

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
