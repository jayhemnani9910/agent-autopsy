"""TRAIL (arXiv 2505.08638). OpenTelemetry span trees with span-level error annotations.

Layout (github.com/patronus-ai/trail-benchmark): <root>/benchmarking/data/{GAIA,SWE Bench}/<id>.json
and <root>/benchmarking/processed_annotations_{gaia,swe_bench}/<id>.json.

Steps are the spans in depth-first pre-order, which equals timestamp order in all 148 traces.
An annotation's `location` is a span_id and maps to that span's step index (834/836 map;
the rest get step=None). The agent of a step is the nearest enclosing `*Agent.run` span.
TRAIL marks no root cause, so `Trace.primary` falls back to the earliest annotated error.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from agent_autopsy.schema import Label, Step, Trace

SPLITS = {
    "gaia": ("GAIA", "processed_annotations_gaia"),
    "swe": ("SWE Bench", "processed_annotations_swe_bench"),
}


def load_trail(root: Path, split: str) -> list[Trace]:
    traces_dir, ann_dir = SPLITS[split]
    base = Path(root) / "benchmarking"
    out = []
    for p in sorted((base / "data" / traces_dir).glob("*.json")):
        ann_path = base / ann_dir / p.name
        ann = _read_lenient(ann_path) if ann_path.exists() else {"errors": []}
        out.append(_parse(json.loads(p.read_text()), ann, split))
    return out


def _read_lenient(path: Path) -> dict:
    """One upstream annotation file has a trailing comma; strip those and retry."""
    text = path.read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",(\s*[\]}])", r"\1", text))


def _flatten(span: dict, agent: str, out: list[tuple[dict, str]]) -> None:
    name = span["span_name"]
    if name.endswith("Agent.run"):
        agent = name.removesuffix(".run")
    out.append((span, agent))
    for child in span.get("child_spans", []):
        _flatten(child, agent, out)


def _content(span: dict) -> str:
    attrs = span.get("span_attributes", {})
    parts = [span["span_name"]]
    kind = attrs.get("openinference.span.kind")
    if kind == "TOOL" and attrs.get("input.value"):
        parts.append(f"input: {attrs['input.value']}")
    if attrs.get("output.value"):
        parts.append(f"output: {attrs['output.value']}")
    return "\n".join(parts)


def _task(spans: list[tuple[dict, str]]) -> str:
    for span, _ in spans:
        if span["span_name"].endswith("Agent.run"):
            raw = span.get("span_attributes", {}).get("input.value", "")
            try:
                return json.loads(raw).get("task", raw)
            except (json.JSONDecodeError, AttributeError):
                return raw
    return ""


def _parse(t: dict, ann: dict, split: str) -> Trace:
    spans: list[tuple[dict, str]] = []
    for root in t["spans"]:
        _flatten(root, "system", spans)
    steps = [Step(i, agent, _content(s), agent) for i, (s, agent) in enumerate(spans)]
    index = {s["span_id"]: i for i, (s, _) in enumerate(spans)}
    labels = []
    for e in ann.get("errors", []):
        i = index.get(e.get("location"))
        labels.append(
            Label(
                agent=steps[i].agent if i is not None else None,
                step=i,
                reason=e.get("description", ""),
                category=e.get("category"),
                extra={
                    "impact": e.get("impact"),
                    "evidence": e.get("evidence", ""),
                    "span_id": e.get("location"),
                },
            )
        )
    return Trace(
        id=t["trace_id"],
        source=f"trail-{split}",
        task=_task(spans),
        steps=steps,
        labels=labels,
        meta={"scores": ann.get("scores", [])},
    )
