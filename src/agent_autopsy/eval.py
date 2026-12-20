"""Metrics. Every metric is scored against `Trace.primary` unless noted.

A missing prediction (None) counts as wrong. Traces whose primary label has no agent (or no
step) are left out of the agent (or step) metrics; `n_agent` / `n_step` say how many counted.
Upstream Who&When matched with substring tests ("1" in "12"); here matches are exact, with
agent names compared by `norm_agent`.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

from agent_autopsy.methods import Prediction
from agent_autopsy.schema import Trace, norm_agent

STEP_TOLERANCES = (1, 3, 5)


def _mean(xs: list[bool]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def attribution_metrics(traces: Sequence[Trace], preds: Sequence[Prediction]) -> dict:
    agent_hits, step_hits, any_hits = [], [], []
    near = {k: [] for k in STEP_TOLERANCES}
    for t, p in zip(traces, preds, strict=True):
        gold = t.primary
        if gold is None:
            continue
        if gold.agent is not None:
            agent_hits.append(p.agent is not None and norm_agent(p.agent) == norm_agent(gold.agent))
        if gold.step is not None:
            step_hits.append(p.step == gold.step)
            for k in STEP_TOLERANCES:
                near[k].append(p.step is not None and abs(p.step - gold.step) <= k)
            failure_steps = {lb.step for lb in t.labels if lb.step is not None}
            any_hits.append(p.step in failure_steps)
    out = {
        "n_agent": len(agent_hits),
        "agent_acc": _mean(agent_hits),
        "n_step": len(step_hits),
        "step_acc": _mean(step_hits),
    }
    for k in STEP_TOLERANCES:
        out[f"step_acc_pm{k}"] = _mean(near[k])
    out["any_failure_step_acc"] = _mean(any_hits)
    return out


def upstream_substring_metrics(traces: Sequence[Trace], preds: Sequence[Prediction]) -> dict:
    """Who&When's own scoring (evaluate.py), only for comparing with the paper.

    A hit is `gold in predicted` as raw strings, so gold step "1" matches a predicted "12".
    """
    agent_hits, step_hits = [], []
    for t, p in zip(traces, preds, strict=True):
        gold = t.primary
        if gold is None or gold.agent is None or gold.step is None:
            continue
        agent_hits.append(p.agent is not None and gold.agent in p.agent)
        step_hits.append(p.step is not None and str(gold.step) in str(p.step))
    return {
        "upstream_substring_agent_acc": _mean(agent_hits),
        "upstream_substring_step_acc": _mean(step_hits),
    }


def category_f1(
    gold: Sequence[set[str]],
    pred: Sequence[set[str]],
    vocab: Sequence[str],
    unknown: Sequence[set[str]] | None = None,
) -> dict:
    """Multi-label micro and macro F1 over `vocab`.

    `unknown[i]` lists codes with no gold annotation for item i; they are not scored there.
    Macro F1 averages over codes that appear in gold or prediction at least once.
    """
    unknown = unknown or [set()] * len(gold)
    tp = dict.fromkeys(vocab, 0)
    fp = dict.fromkeys(vocab, 0)
    fn = dict.fromkeys(vocab, 0)
    for g, p, u in zip(gold, pred, unknown, strict=True):
        for c in vocab:
            if c in u:
                continue
            tp[c] += c in g and c in p
            fp[c] += c not in g and c in p
            fn[c] += c in g and c not in p

    def f1(t: int, f_p: int, f_n: int) -> float:
        return 2 * t / (2 * t + f_p + f_n) if t + f_p + f_n else 0.0

    per_code = {c: f1(tp[c], fp[c], fn[c]) for c in vocab if tp[c] + fp[c] + fn[c]}
    return {
        "micro_f1": f1(sum(tp.values()), sum(fp.values()), sum(fn.values())),
        "macro_f1": sum(per_code.values()) / len(per_code) if per_code else 0.0,
        "per_code": per_code,
    }


def category_vocab(traces: Sequence[Trace]) -> list[str]:
    return sorted({lb.category for t in traces for lb in t.labels if lb.category})


def category_metrics(traces: Sequence[Trace], preds: Sequence[Prediction]) -> dict | None:
    """Multi-label for MAST (every code is a gold label); single-label elsewhere, scored
    against the primary label's category. None when the dataset has no categories."""
    vocab = category_vocab(traces)
    if not vocab:
        return None
    multi = all(lb.step is None for t in traces for lb in t.labels)
    gold, pred, unknown = [], [], []
    for t, p in zip(traces, preds, strict=True):
        if multi:
            gold.append({lb.category for lb in t.labels if lb.category})
        elif t.primary and t.primary.category:
            gold.append({t.primary.category})
        else:
            continue
        pred.append(set(p.categories))
        unknown.append(set(t.meta.get("unknown_categories", [])))
    return category_f1(gold, pred, vocab, unknown)


def evaluate(traces: Sequence[Trace], preds: Sequence[Prediction]) -> dict:
    out = {
        "n_traces": len(traces),
        "n_unparsed": sum(not p.parsed for p in preds),
        **attribution_metrics(traces, preds),
        **upstream_substring_metrics(traces, preds),
    }
    cats = category_metrics(traces, preds)
    if cats is not None:
        out["category_micro_f1"] = cats["micro_f1"]
        out["category_macro_f1"] = cats["macro_f1"]
    return out


def bootstrap_ci(
    traces: Sequence[Trace],
    preds: Sequence[Prediction],
    stat: Callable[[Sequence[Trace], Sequence[Prediction]], float | None],
    n: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap CI of `stat`, resampling traces with their predictions.

    Traces and predictions are resampled together, so paired statistics (such as the gap
    between any-failure and root-cause accuracy) keep their pairing. Resamples where `stat`
    is undefined (None) are skipped.
    """
    rng = random.Random(seed)
    k = len(traces)
    values = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        v = stat([traces[i] for i in idx], [preds[i] for i in idx])
        if v is not None:
            values.append(v)
    if not values:
        raise ValueError("stat was undefined on every resample")
    values.sort()
    tail = (1 - level) / 2
    lo = values[int(tail * (len(values) - 1))]
    hi = values[int(round((1 - tail) * (len(values) - 1)))]
    return lo, hi


def paired_bootstrap_diff(
    traces: Sequence[Trace],
    preds_a: Sequence[Prediction],
    preds_b: Sequence[Prediction],
    metric: str = "step_acc",
    n: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Difference a - b of an attribution metric, with a CI from resampling traces once for
    both methods, and the share of resamples where a is not better (a one-sided p-value)."""
    pairs = list(zip(preds_a, preds_b, strict=True))

    def diff(ts, ps):
        a = attribution_metrics(ts, [p for p, _ in ps])[metric]
        b = attribution_metrics(ts, [q for _, q in ps])[metric]
        return None if a is None or b is None else a - b

    rng = random.Random(seed)
    k = len(traces)
    values = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        v = diff([traces[i] for i in idx], [pairs[i] for i in idx])
        if v is not None:
            values.append(v)
    if not values:
        raise ValueError("stat was undefined on every resample")
    values.sort()
    tail = (1 - level) / 2
    return {
        "diff": diff(traces, pairs),
        "ci": (
            values[int(tail * (len(values) - 1))],
            values[int(round((1 - tail) * (len(values) - 1)))],
        ),
        "p_a_not_better": sum(v <= 0 for v in values) / len(values),
    }
