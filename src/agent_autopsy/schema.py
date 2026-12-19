"""Unified trace schema shared by every dataset, method and metric."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Step:
    """One turn of a run. `index` is 0-based and equals the position in `Trace.steps`."""

    index: int
    agent: str  # normalized agent name, e.g. "Orchestrator"
    content: str
    speaker: str = ""  # raw speaker label as written in the trace, e.g. "Orchestrator (thought)"


@dataclass(frozen=True)
class Label:
    """One annotated failure. `step` is a 0-based index into `Trace.steps`, or None if unknown."""

    agent: str | None
    step: int | None
    reason: str = ""
    category: str | None = None
    root_cause: bool = False
    extra: dict = field(default_factory=dict)


@dataclass
class Trace:
    id: str
    source: str  # dataset name, e.g. "whowhen-hc"
    task: str
    steps: list[Step]
    labels: list[Label]
    ground_truth: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def agents(self) -> list[str]:
        return sorted({s.agent for s in self.steps})

    @property
    def primary(self) -> Label | None:
        """The label methods are scored against: the marked root cause, else the earliest step."""
        roots = [lb for lb in self.labels if lb.root_cause]
        if roots:
            return roots[0]
        stepped = [lb for lb in self.labels if lb.step is not None]
        if stepped:
            return min(stepped, key=lambda lb: lb.step or 0)
        return self.labels[0] if self.labels else None


def norm_agent(name: str | None) -> str:
    """Compare agent names loosely: "Websurfer", "WebSurfer" and "web_surfer" are the same."""
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def agent_from_speaker(speaker: str) -> str:
    """Drop a Magentic-One style suffix: "Orchestrator (-> WebSurfer)" -> "Orchestrator"."""
    return re.sub(r"\s*\(.*\)\s*$", "", speaker).strip() or speaker
