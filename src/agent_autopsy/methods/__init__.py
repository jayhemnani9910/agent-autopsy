"""Attribution methods. Each takes a Trace and returns a Prediction."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Prediction:
    agent: str | None
    step: int | None
    reason: str = ""
    categories: list[str] = field(default_factory=list)
    raw: str = ""
    parsed: bool = True  # False when the model's answer could not be read and a fallback chose


AUTOPSY_METHODS = {"autopsy": "A", "autopsy_b": "B", "autopsy_c": "C", "autopsy_d": "D"}
METHODS = [
    "random",
    "last_agent",
    "position_prior",
    "all_at_once",
    "step_by_step",
    "binary_search",
    *AUTOPSY_METHODS,
]
LLM_METHODS = {"all_at_once", "step_by_step", "binary_search", *AUTOPSY_METHODS}
