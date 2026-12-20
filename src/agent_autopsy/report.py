"""Rebuild the result tables from run directories, so every reported number can be regenerated.

Tables: per-method metrics with bootstrap CIs; paired differences against a reference method;
the same comparison on only the traces a method fit into its context; for AgentRx Magentic,
the same predictions scored against Who&When's labels; and how the benchmarks' labels for
the shared runs disagree.
"""

from __future__ import annotations

import json
from pathlib import Path

from agent_autopsy.eval import attribution_metrics, bootstrap_ci, paired_bootstrap_diff
from agent_autopsy.loaders import load
from agent_autopsy.methods import Prediction
from agent_autopsy.schema import Trace
from agent_autopsy.splits import same_run

Runs = dict[str, dict[str, str]]  # method -> dataset -> run id


def collect(
    out: Path, data_dir: Path, runs: Runs
) -> tuple[list[Trace], dict[str, list[Prediction]], dict[str, list[bool]]]:
    """Traces and each method's predictions, aligned by (dataset, trace id); plus which
    predictions were errors (e.g. the trace did not fit the model's context)."""
    datasets = sorted({ds for by_ds in runs.values() for ds in by_ds})
    by_id = {ds: {t.id: t for t in load(ds, data_dir)} for ds in datasets}
    keys: list[tuple[str, str]] | None = None
    preds: dict[str, list[Prediction]] = {}
    errors: dict[str, list[bool]] = {}
    for name, by_ds in runs.items():
        got: dict[tuple[str, str], dict] = {}
        for ds, run_id in by_ds.items():
            path = Path(out) / run_id / "predictions.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"{name}: no finished run at {path}")
            for line in path.read_text().splitlines():
                p = json.loads(line)
                got[(ds, p["trace_id"])] = p
        if keys is None:
            keys = sorted(got)
        elif sorted(got) != keys:
            raise ValueError(f"{name} covers different traces than {next(iter(runs))}")
        preds[name] = [Prediction(got[k]["agent"], got[k]["step"]) for k in keys]
        errors[name] = [got[k].get("raw", "").startswith("error:") for k in keys]
    traces = [by_id[ds][tid] for ds, tid in keys or []]
    return traces, preds, errors


def best_constant(traces: list[Trace]) -> list[Prediction]:
    """Per source, the one step index that is most often the gold step on these traces. Chosen
    on the scored traces themselves, so it is an in-sample upper bound, not a method."""
    best = {}
    for source in {t.source for t in traces}:
        golds = [t.primary.step for t in traces if t.source == source and t.primary]
        hits = {k: golds.count(k) for k in golds if k is not None}
        best[source] = max(sorted(hits), key=hits.get) if hits else 0
    return [
        Prediction(t.steps[k].agent if (k := best[t.source]) < len(t.steps) else None, k)
        for t in traces
    ]


def _f(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def _ci(lo: float, hi: float) -> str:
    return f"[{lo:.3f}, {hi:.3f}]"


def _gap(ts, ps) -> float:
    m = attribution_metrics(ts, ps)
    return m["any_failure_step_acc"] - m["step_acc"]


def method_table(traces: list[Trace], preds: dict[str, list[Prediction]], n: int = 2000) -> str:
    rows = [
        "| method | root step acc [95% CI] | any-failure | gap [95% CI] | ±3 "
        "| agent acc [95% CI] |",
        "|---|---|---|---|---|---|",
    ]

    def stat(key):
        return lambda ts, ps: attribution_metrics(ts, ps)[key]

    for name, ps in preds.items():
        m = attribution_metrics(traces, ps)
        root = _ci(*bootstrap_ci(traces, ps, stat("step_acc"), n))
        gap = _ci(*bootstrap_ci(traces, ps, _gap, n))
        agent = _ci(*bootstrap_ci(traces, ps, stat("agent_acc"), n))
        rows.append(
            f"| {name} | {_f(m['step_acc'])} {root} | {_f(m['any_failure_step_acc'])}"
            f" | {_f(m['any_failure_step_acc'] - m['step_acc'])} {gap}"
            f" | {_f(m['step_acc_pm3'])} | {_f(m['agent_acc'])} {agent} |"
        )
    return "\n".join(rows)


def paired_table(
    traces: list[Trace], preds: dict[str, list[Prediction]], ref: str, n: int = 5000
) -> str:
    rows = [
        f"| {ref} minus | root step acc [95% CI] | P({ref} not better) | any-failure [95% CI] "
        f"| P({ref} not better) |",
        "|---|---|---|---|---|",
    ]
    for name, ps in preds.items():
        if name == ref:
            continue
        cells = []
        for metric in ("step_acc", "any_failure_step_acc"):
            d = paired_bootstrap_diff(traces, preds[ref], ps, metric, n=n)
            cells += [
                f"{d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]",
                f"{d['p_a_not_better']:.3f}",
            ]
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def subset(traces, preds, keep: list[bool]):
    idx = [i for i, k in enumerate(keep) if k]
    return [traces[i] for i in idx], {n: [p[i] for i in idx] for n, p in preds.items()}


def label_flip_table(
    traces: list[Trace], preds: dict[str, list[Prediction]], hc: list[Trace]
) -> str:
    """Score predictions on AgentRx Magentic against both AgentRx's and Who&When's labels."""
    idx, ww = [], []
    for i, t in enumerate(traces):
        if t.source != "agentrx-magentic":
            continue
        match = [h for h in hc if same_run(h, t)]
        if len(match) == 1:
            idx.append(i)
            ww.append(match[0])
    if not idx:
        return "(no AgentRx Magentic traces matched a Who&When run)"
    rx = [traces[i] for i in idx]
    rows = [
        f"n = {len(idx)} runs labelled by both benchmarks",
        "",
        "| method | AgentRx root | AgentRx any-failure | Who&When decisive step |",
        "|---|---|---|---|",
    ]
    for name, ps in preds.items():
        sub = [ps[i] for i in idx]
        a, b = attribution_metrics(rx, sub), attribution_metrics(ww, sub)
        rows.append(
            f"| {name} | {_f(a['step_acc'])} | {_f(a['any_failure_step_acc'])}"
            f" | {_f(b['step_acc'])} |"
        )
    return "\n".join(rows)


def mpbench_by_whowhen_id(data_dir: Path) -> dict[str, Trace]:
    """MP-Bench's re-annotations of Who&When Hand-Crafted runs, keyed by Who&When id."""
    try:
        manual = load("mpbench-manual", data_dir)
    except FileNotFoundError:
        return {}
    return {
        t.meta["log_source"].rsplit("/", 1)[1].removesuffix(".json"): t
        for t in manual
        if "Hand-Crafted" in t.meta["log_source"]
    }


def disagreement_table(rx: list[Trace], hc: list[Trace], mp: dict[str, Trace]) -> str:
    """How Who&When, AgentRx and MP-Bench label the runs they share; `mp` is keyed by
    Who&When id."""
    pairs = []
    for r in rx:
        match = [h for h in hc if same_run(h, r)]
        if len(match) == 1:
            pairs.append((match[0], r))
    if not pairs:
        return "(no shared runs)"
    d = [h.primary.step - r.primary.step for h, r in pairs]
    n = len(pairs)
    same_agent = sum(
        (h.primary.agent or "").lower() == (r.primary.agent or "").lower() for h, r in pairs
    )
    ww_any = sum(h.primary.step in {lb.step for lb in r.labels} for h, r in pairs)
    rows = [
        f"Who&When vs AgentRx on {n} shared runs",
        "",
        "| measure | runs |",
        "|---|---|",
        f"| same step | {sum(x == 0 for x in d)} |",
        f"| within ±1 step | {sum(abs(x) <= 1 for x in d)} |",
        f"| within ±3 steps | {sum(abs(x) <= 3 for x in d)} |",
        f"| Who&When step earlier than AgentRx root | {sum(x < 0 for x in d)} |",
        f"| Who&When step later than AgentRx root | {sum(x > 0 for x in d)} |",
        f"| same agent | {same_agent} |",
        f"| Who&When step is any AgentRx-labelled failure | {ww_any} |",
        f"| median / max distance (steps) | {sorted(map(abs, d))[n // 2]} / {max(map(abs, d))} |",
    ]
    covered = [(h, r, mp[h.id]) for h, r in pairs if h.id in mp]
    if covered:
        maj = [{lb.step for lb in m.labels} for _, _, m in covered]
        ww_in = [h.primary.step in s for (h, _, _), s in zip(covered, maj, strict=True)]
        rx_in = [r.primary.step in s for (_, r, _), s in zip(covered, maj, strict=True)]
        rows += [
            f"| MP-Bench re-annotates | {len(covered)} |",
            f"| MP-Bench majority includes AgentRx root | {sum(rx_in)} |",
            f"| MP-Bench majority includes Who&When step | {sum(ww_in)} |",
            f"| ... both | {sum(a and b for a, b in zip(rx_in, ww_in, strict=True))} |",
            f"| ... neither | {sum(not a and not b for a, b in zip(rx_in, ww_in, strict=True))} |",
        ]
    return "\n".join(rows)


def _agree(pairs: list[tuple[int | None, int | None]]) -> str:
    """`| n | exact | ±1 |` over (step, target) pairs; a missing step counts as a miss."""
    n = len(pairs)
    exact = sum(a is not None and a == b for a, b in pairs)
    near = sum(a is not None and abs(a - b) <= 1 for a, b in pairs)
    return f"| {n} | {_f(exact / n if n else None)} | {_f(near / n if n else None)} |"


def annotator_table(traces: list[Trace]) -> str:
    """Human ceiling on MP-Bench: each annotator's earliest failing step against the other
    annotators, and against the earliest step both others marked (the same kind of target
    our root metric uses); plus how often annotators who agree a step failed disagree on why."""
    marked = [t.meta["annotators"] for t in traces if "annotators" in t.meta]
    if not marked:
        return "(no per-annotator labels)"
    names = sorted({a for m in marked for a in m})

    def first(steps):
        return min(steps) if steps else None

    rows = ["| annotator pair | runs both marked | exact | ±1 |", "|---|---|---|---|"]
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pairs = [
                (first(m[a]), first(m[b])) for m in marked if a in m and b in m and m[a] and m[b]
            ]
            rows.append(f"| {a} vs {b} " + _agree(pairs))
    rows += ["", "| annotator vs the other two | runs | exact | ±1 |", "|---|---|---|---|"]
    every = []
    for a in names:
        pairs = []
        for m in marked:
            others = [set(m[b]) for b in names if b != a and b in m]
            both = set.intersection(*others) if others else set()
            if a in m and both:
                pairs.append((first(m[a]), min(both)))
        every += pairs
        rows.append(f"| {a} " + _agree(pairs))
    rows.append("| all " + _agree(every))
    labels = [lb for t in traces for lb in t.labels if lb.extra.get("categories")]
    unclear = sum(lb.category is None for lb in labels)
    rows += [
        "",
        f"Majority-failing steps whose annotators share no category: {unclear} of "
        f"{len(labels)}; they are left out of category F1.",
    ]
    return "\n".join(rows)


def build(out: Path, data_dir: Path, runs: Runs, ref: str, fits_of: str | None, n: int) -> str:
    traces, preds, errors = collect(out, data_dir, runs)
    preds["best constant step (in-sample)"] = best_constant(traces)
    parts = [f"## Methods (n = {len(traces)})", "", method_table(traces, preds, n)]
    if ref in preds:
        parts += ["", f"## Paired differences against {ref}", "", paired_table(traces, preds, ref)]
    if fits_of in errors and any(errors[fits_of]) and not all(errors[fits_of]):
        keep = [not e for e in errors[fits_of]]
        ts, ps = subset(traces, preds, keep)
        parts += [
            "",
            f"## Only traces that fit {fits_of}'s context (n = {len(ts)}, "
            f"{len(traces) - len(ts)} left out)",
            "",
            method_table(ts, ps, n),
        ]
        if ref in ps:
            parts += ["", paired_table(ts, ps, ref)]
    if any(t.source == "agentrx-magentic" for t in traces):
        hc = load("whowhen-hc", data_dir)
        rx = load("agentrx-magentic", data_dir)
        mp = mpbench_by_whowhen_id(data_dir)
        parts += [
            "",
            "## Same predictions, two label sets",
            "",
            label_flip_table(traces, preds, hc),
        ]
        parts += ["", "## Label disagreement", "", disagreement_table(rx, hc, mp)]
    if any("annotators" in t.meta for t in traces):
        parts += ["", "## Annotator agreement (human ceiling)", "", annotator_table(traces)]
    return "\n".join(parts)
