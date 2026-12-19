"""Who&When (arXiv 2505.00212). One decisive error per failed run.

Layout: <root>/Who&When/{Hand-Crafted,Algorithm-Generated}/<n>.json
`mistake_step` is a 0-based index into `history` (checked by hand on 4 records; the agent
at that index matches `mistake_agent` in 56/58 Hand-Crafted and 123/126 Algorithm-Generated).
"""

from __future__ import annotations

import json
from pathlib import Path

from agent_autopsy.schema import Label, Step, Trace, agent_from_speaker

SUBSETS = {"hc": "Hand-Crafted", "ag": "Algorithm-Generated"}


def load_whowhen(root: Path, subset: str) -> list[Trace]:
    folder = Path(root) / "Who&When" / SUBSETS[subset]
    files = sorted(folder.glob("*.json"), key=lambda p: int(p.stem))
    return [_parse(json.loads(p.read_text()), p.stem, subset) for p in files]


def _parse(d: dict, file_id: str, subset: str) -> Trace:
    # Hand-Crafted names the speaker in "role"; Algorithm-Generated in "name".
    key = "role" if subset == "hc" else "name"
    steps = []
    for i, h in enumerate(d["history"]):
        speaker = str(h.get(key, "Unknown Agent"))
        steps.append(Step(i, agent_from_speaker(speaker), h.get("content", ""), speaker))
    label = Label(
        agent=d["mistake_agent"],
        step=int(d["mistake_step"]),
        reason=d.get("mistake_reason", ""),
    )
    meta = {k: d[k] for k in ("question_ID", "level", "is_correct", "is_corrected") if k in d}
    return Trace(
        id=file_id,
        source=f"whowhen-{subset}",
        task=d.get("question", ""),
        steps=steps,
        labels=[label],
        ground_truth=d.get("ground_truth", d.get("groundtruth", "")),
        meta=meta,
    )
