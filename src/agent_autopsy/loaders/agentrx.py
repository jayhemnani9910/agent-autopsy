"""AgentRx (arXiv 2602.02475). Several failures per run, one marked as the root cause.

Layout (github.com/microsoft/AgentRx): <root>/data/ground_truth/*.json plus trajectories in
data/magentic_dataset*/ (one file per run) and data/tau_retail/tau_dataset_failed.json.
`step_number` is 1-based and counts every message, the tau system prompt included
(failed_agent matches the role at step_number-1 in 293/295 Magentic and 38/39 tau failures).
"""

from __future__ import annotations

import json
from pathlib import Path

from agent_autopsy.schema import Label, Step, Trace, agent_from_speaker


def load_agentrx(root: Path, domain: str) -> list[Trace]:
    root = Path(root) / "data"
    if domain == "magentic":
        gt = json.loads((root / "ground_truth" / "magentic_one_ground_truth.json").read_text())
        runs = {}
        for p in sorted(root.glob("magentic_dataset*/*.json")):
            runs.setdefault(p.stem, json.loads(p.read_text()))
        return [_trace(g, _magentic_steps(runs[g["trajectory_id"]]), domain) for g in gt]
    if domain == "tau":
        gt = json.loads((root / "ground_truth" / "tau_ground_truth.json").read_text())
        failed = json.loads((root / "tau_retail" / "tau_dataset_failed.json").read_text())
        runs = {r["task_id"]: r for r in failed}
        return [_trace(g, _tau_steps(runs[g["trajectory_id"]]["traj"]), domain) for g in gt]
    raise ValueError(f"unknown AgentRx domain: {domain}")


def _magentic_steps(history: list[dict]) -> list[Step]:
    return [
        Step(i, agent_from_speaker(h["role"]), h.get("content", ""), h["role"])
        for i, h in enumerate(history)
    ]


def _tau_steps(traj: list[dict]) -> list[Step]:
    steps = []
    for i, m in enumerate(traj):
        content = m.get("content") or ""
        if m.get("tool_calls"):
            content = (content + "\n" + json.dumps(m["tool_calls"])).strip()
        steps.append(Step(i, m["role"], content, m["role"]))
    return steps


def _trace(g: dict, steps: list[Step], domain: str) -> Trace:
    root_id = (g.get("root_cause") or {}).get("failure_id")
    labels = [
        Label(
            agent=f["failed_agent"],
            step=f["step_number"] - 1,
            reason=f.get("step_reason", ""),
            category=f.get("failure_category"),
            root_cause=f["failure_id"] == root_id,
            extra={"category_reason": f.get("category_reason", "")},
        )
        for f in g["failures"]
    ]
    task = next((s.content for s in steps if s.speaker in ("human", "user")), "")
    return Trace(
        id=str(g["trajectory_id"]),
        source=f"agentrx-{domain}",
        task=task,
        steps=steps,
        labels=labels,
        meta={
            "failure_summary": g.get("failure_summary", ""),
            "root_cause_reason": (g.get("root_cause") or {}).get("reason_for_root_cause", ""),
        },
    )
