"""Command line: `autopsy stats` and `autopsy eval`."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from agent_autopsy import eval as metrics
from agent_autopsy.llm import LLM, get_backend, summarize_ledger
from agent_autopsy.loaders import DATASETS, load
from agent_autopsy.methods import LLM_METHODS, METHODS, Prediction, baselines, whowhen
from agent_autopsy.schema import Trace
from agent_autopsy.stats import dataset_stats


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _table(rows: list[dict]) -> str:
    cols = list(dict.fromkeys(c for r in rows for c in r))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def _predict(method: str, trace: Trace, llm: LLM | None, vocab: list[str], args) -> Prediction:
    if method == "random":
        return baselines.random_guess(trace, seed=args.seed, categories=vocab)
    if method == "last_agent":
        return baselines.last_agent(trace)
    assert llm is not None
    llm.tag = f"{trace.source}/{trace.id}"
    gt = not args.no_ground_truth
    if method == "all_at_once":
        return whowhen.all_at_once(trace, llm, with_ground_truth=gt)
    if method == "step_by_step":
        return whowhen.step_by_step(trace, llm, with_ground_truth=gt)
    return whowhen.binary_search(trace, llm, with_ground_truth=gt, seed=args.seed)


def cmd_stats(args) -> None:
    names = args.dataset or list(DATASETS)
    rows = [{"dataset": n, **dataset_stats(load(n, args.data_dir))} for n in names]
    print(_table(rows))


def cmd_eval(args) -> None:
    names = args.dataset or list(DATASETS)
    rows = []
    for name in names:
        traces = load(name, args.data_dir)[: args.limit]
        vocab = metrics.category_vocab(traces)
        run_dir = args.out / f"{name}-{args.method}"
        llm = None
        if args.method in LLM_METHODS:
            llm = LLM(
                get_backend(args.model),
                ledger=run_dir / "ledger.jsonl",
                cache_dir=args.out / "cache",
            )
        preds = [_predict(args.method, t, llm, vocab, args) for t in traces]
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "predictions.jsonl").open("w") as f:
            for t, p in zip(traces, preds, strict=True):
                f.write(json.dumps({"trace_id": t.id, **asdict(p)}) + "\n")
        result = metrics.evaluate(traces, preds)
        (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))
        if llm is not None:
            print(name, summarize_ledger(run_dir / "ledger.jsonl"))
        rows.append({"dataset": name, "method": args.method, **result})
    print(_table(rows))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="autopsy")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("stats", help="summarize datasets")
    p.add_argument("--dataset", action="append", choices=list(DATASETS))
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("eval", help="run a method on datasets and score it")
    p.add_argument(
        "--dataset", action="append", choices=list(DATASETS), help="repeatable; default: all"
    )
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--model", default="fake", help="provider:model for LLM methods")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--no-ground-truth", action="store_true", help="hide the task's correct answer from the LLM"
    )
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
