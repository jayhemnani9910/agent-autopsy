"""MP-Bench (arXiv 2603.25001): three annotators each mark every failing step of a run.

Layout: <root>/MP-Bench/<annotator>/{automatic,manual}/<n>.json, each holding a `log_source`
link and step annotations. Automatic runs are Who&When Algorithm-Generated; manual runs are
Who&When Hand-Crafted or MAST Magentic-One console logs (fetched into <root>/logs by
scripts/download_data.sh). Steps index the run's history from 0, as in upstream
build_annotated_from_log_source.py (yeonjun-in/MP-Bench@65cae1f).

A step is labelled when a majority of annotators (2 of 3) marked it. There is no root-cause
flag, so `Trace.primary` is the earliest such step. `meta["vote_ranking"]` holds upstream's
ranking for nDCG: every step any annotator marked, by votes, then by step;
`meta["annotators"]` the steps each annotator marked.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

from agent_autopsy.loaders.whowhen import load_whowhen
from agent_autopsy.schema import Label, Step, Trace, agent_from_speaker

_AGENT_DELIMITER = re.compile(r"^-{10} (.+?) -{10}$")
_START = "SCENARIO.PY STARTING !#!#"
_WHOWHEN = re.compile(r"Who&When/(Hand-Crafted|Algorithm-Generated)/(\d+)\.json$")


def load_mpbench(root: Path, whowhen_root: Path, split: str) -> list[Trace]:
    root = Path(root)
    by_run: dict[str, list[dict]] = defaultdict(list)
    names: dict[str, list[str]] = defaultdict(list)  # annotator directory of each file
    for p in sorted(root.glob(f"MP-Bench/*/{split}/*.json")):
        by_run[p.stem].append(json.loads(p.read_text()))
        names[p.stem].append(p.parts[-3])
    whowhen: dict[str, dict[str, Trace]] = {}
    traces = []
    for run_id in sorted(by_run, key=int):
        files = by_run[run_id]
        source = files[0]["log_source"]
        m = _WHOWHEN.search(unquote(source))
        if m:
            subset = "hc" if m.group(1) == "Hand-Crafted" else "ag"
            if subset not in whowhen:
                whowhen[subset] = {t.id: t for t in load_whowhen(whowhen_root, subset)}
            base = whowhen[subset][m.group(2)]
            steps, task, answer = base.steps, base.task, base.ground_truth
        else:
            run_dir = root / "logs" / source.split("/tree/main/", 1)[1].rsplit("/", 1)[0]
            steps = parse_console_log((run_dir / "console_log.txt").read_text())
            task = _read(run_dir / "prompt.txt")
            answer = _read(run_dir / "expected_answer.txt")
        traces.append(
            Trace(
                id=run_id,
                source=f"mpbench-{split}",
                task=task,
                steps=steps,
                labels=_majority_labels(files, steps),
                ground_truth=answer,
                meta={
                    "log_source": source,
                    "vote_ranking": _vote_ranking(files),
                    "annotators": {
                        name: sorted(
                            int(a["step"])
                            for a in f["annotation"]
                            if str(a.get("fail_annotation")) == "1"
                        )
                        for name, f in zip(names[run_id], files, strict=True)
                    },
                },
            )
        )
    return traces


def parse_console_log(text: str) -> list[Step]:
    """One step per '---------- Agent ----------' block after the scenario start marker."""
    pos = text.find(_START)
    if pos != -1:
        text = text[pos + len(_START) :]
    turns: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        m = _AGENT_DELIMITER.match(line.strip())
        if m:
            turns.append((m.group(1).strip(), []))
        elif turns:
            turns[-1][1].append(line)
    return [
        Step(i, agent_from_speaker(who), "\n".join(lines).strip(), who)
        for i, (who, lines) in enumerate(turns)
    ]


def _votes(files: list[dict]) -> dict[int, list[dict]]:
    votes: dict[int, list[dict]] = defaultdict(list)
    for f in files:
        for a in f["annotation"]:
            if str(a.get("fail_annotation")) == "1":
                votes[int(a["step"])].append(a)
    return votes


def _majority_labels(files: list[dict], steps: list[Step]) -> list[Label]:
    need = len(files) // 2 + 1
    labels = []
    for step, marks in sorted(_votes(files).items()):
        if len(marks) < need:
            continue
        cats = [m.get("fail_category", "") for m in marks]
        top, votes = Counter(c for c in cats if c).most_common(1)[0] if any(cats) else ("", 0)
        labels.append(
            Label(
                agent=steps[step].agent if step < len(steps) else None,
                step=step,
                reason=marks[0].get("fail_reason", ""),
                category=top if votes >= 2 else None,  # no category 2 annotators share: unknown
                extra={"votes": len(marks), "categories": cats},
            )
        )
    return labels


def _vote_ranking(files: list[dict]) -> list[int]:
    votes = _votes(files)
    return sorted(votes, key=lambda s: (-len(votes[s]), s))


def _read(p: Path) -> str:
    return p.read_text().strip() if p.exists() else ""
