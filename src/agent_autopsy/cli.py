"""Command line: `autopsy stats` and `autopsy eval`."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import asdict
from pathlib import Path

from agent_autopsy import eval as metrics
from agent_autopsy import pins, report
from agent_autopsy.backends import get_backend
from agent_autopsy.config import load_config, load_dotenv
from agent_autopsy.llm import LLM, BudgetExceeded, ContextTooLong, QuotaExhausted, summarize_ledger
from agent_autopsy.loaders import DATASETS, load
from agent_autopsy.methods import (
    AUTOPSY_METHODS,
    LLM_METHODS,
    METHODS,
    Prediction,
    baselines,
    whowhen,
)
from agent_autopsy.methods.autopsy import autopsy
from agent_autopsy.schema import Trace
from agent_autopsy.splits import (
    DEV_SETS,
    TEST_SETS,
    WHOWHEN_HC_IN_AGENTRX,
    dev_traces,
    mpbench_mast_ids,
)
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
    if method == "position_prior":
        return baselines.position_prior(trace, args.priors)
    assert llm is not None
    gt = not args.no_ground_truth
    if method in AUTOPSY_METHODS:
        return autopsy(trace, llm, AUTOPSY_METHODS[method], with_ground_truth=gt, categories=vocab)
    if method == "all_at_once":
        return whowhen.all_at_once(trace, llm, with_ground_truth=gt, strict=args.strict_parse)
    if method == "step_by_step":
        return whowhen.step_by_step(trace, llm, with_ground_truth=gt)
    return whowhen.binary_search(trace, llm, with_ground_truth=gt, seed=args.seed)


def cmd_stats(args) -> None:
    names = args.dataset or list(DATASETS)
    rows = [{"dataset": n, **dataset_stats(load(n, args.data_dir))} for n in names]
    print(_table(rows))


SEEDED_METHODS = {"random", "binary_search"}


def _run_id(name: str, args) -> str:
    run_id = f"{name}-{args.method}"
    if args.method in LLM_METHODS:
        run_id += "-" + re.sub(r"[^A-Za-z0-9.]+", "_", args.model)
        if args.no_ground_truth:
            run_id += "-nogt"
    if args.strict_parse:
        run_id += "-strict"
    seed = getattr(args, "seed", 0)
    if seed and args.method in SEEDED_METHODS:
        run_id += f"-seed{seed}"
    if args.ids:
        run_id += "-ids" + hashlib.sha256(args.ids.encode()).hexdigest()[:8]
    if args.limit is not None:
        run_id += f"-limit{args.limit}"
    return run_id


def _write_predictions(path: Path, traces: list[Trace], preds: list[Prediction]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for t, p in zip(traces, preds, strict=False):
            f.write(json.dumps({"trace_id": t.id, **asdict(p)}) + "\n")


def _data_versions(data_dir: Path, names: list[str]) -> dict | str:
    """The pinned versions of the data a run reads; fails if a pinned data dir has changed."""
    if not (data_dir / pins.MARKER).exists():
        return "unpinned (run `autopsy check-data`)"
    try:
        return pins.check(data_dir, names)
    except pins.DataMismatch as e:
        raise SystemExit(f"autopsy: {e}") from e


def cmd_check_data(args) -> None:
    names = [n for n in DATASETS if n in args.dataset] if args.dataset else list(DATASETS)
    try:
        found = pins.check(args.data_dir, names)
    except pins.DataMismatch as e:
        raise SystemExit(f"autopsy check-data: {e}") from e
    if not args.dataset:  # every source matches: runs on this dir are checked from now on
        (args.data_dir / pins.MARKER).write_text(json.dumps(found, indent=1) + "\n")
    for source, v in found.items():
        print(f"{source}: {v['rev'][:12]} ok")


def cmd_eval(args) -> None:
    config = load_config(args.config)
    names = args.dataset or list(DATASETS)
    ledger = args.out / "ledger.jsonl"
    data = _data_versions(args.data_dir, names)
    args.priors = (
        baselines.learn_position_priors(dev_traces(args.data_dir))
        if args.method == "position_prior"
        else None
    )
    rows = []
    for name in names:
        traces = load(name, args.data_dir)
        vocab = metrics.category_vocab(traces)  # from the whole dataset, before any filter
        if args.ids:
            wanted = set(args.ids.split(","))
            traces = [t for t in traces if t.id in wanted]
        traces = traces[: args.limit]
        run_id = _run_id(name, args)
        run_dir = args.out / run_id
        llm = None
        if args.method in LLM_METHODS:
            cfg = config.model(args.model)
            llm = LLM(
                get_backend(args.model, cfg),
                ledger=ledger,
                cache_dir=args.out / "cache",
                cfg=cfg,
                budget_cap_usd=config.budget_cap_usd,
                spend_ledger=config.spend_ledger,
            )
        started = time.time()
        preds: list[Prediction] = []
        errors = 0
        for t in traces:
            if llm is not None:
                llm.tag = f"{run_id}/{t.id}"
            try:
                preds.append(_predict(args.method, t, llm, vocab, args))
            except ContextTooLong as e:
                preds.append(Prediction(agent=None, step=None, raw=f"error: {e}"))
                errors += 1
            except (QuotaExhausted, BudgetExceeded) as e:
                _write_predictions(run_dir / "predictions.partial.jsonl", traces, preds)
                print(f"stopped {run_id} after {len(preds)}/{len(traces)} traces: {e}")
                print("re-run the same command to resume; finished calls come from the cache")
                raise SystemExit(2) from e
        _write_predictions(run_dir / "predictions.jsonl", traces, preds)
        (run_dir / "predictions.partial.jsonl").unlink(missing_ok=True)
        result = {**metrics.evaluate(traces, preds), "n_errors": errors, "data": data}
        if args.priors is not None:
            result["position_priors"] = args.priors  # learned on dev
        if llm is not None:
            usage = summarize_ledger(ledger, tag_prefix=f"{run_id}/", since=started)
            result.update({f"llm_{k}": v for k, v in usage.items()})
        (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))
        rows.append({"dataset": name, "method": args.method, **result})
    print(_table(rows))


REPORT_METHODS = {
    "random": "random",
    "last-agent": "last_agent",
    "position prior": "position_prior",
    "all-at-once": "all_at_once",
    "B": "autopsy_b",
}


def cmd_report(args) -> None:
    if args.split == "test":
        datasets = {name: None for name in TEST_SETS}
    elif args.split == "mpbench":
        datasets = {"mpbench-manual": ",".join(mpbench_mast_ids(args.data_dir))}
    else:
        hc = [t.id for t in load("whowhen-hc", args.data_dir) if t.id not in WHOWHEN_HC_IN_AGENTRX]
        datasets = {name: None for name in DEV_SETS} | {"whowhen-hc": ",".join(hc)}
        if args.split == "dev-no-trail":
            datasets = {k: v for k, v in datasets.items() if not k.startswith("trail-")}
    runs = {}
    for label, method in REPORT_METHODS.items():
        if method == "position_prior" and args.split.startswith("dev"):
            label += " (in-sample)"  # learned on these very traces
        runs[label] = {}
        for name, ids in datasets.items():
            ns = argparse.Namespace(
                method=method,
                model=args.model,
                no_ground_truth=args.no_ground_truth,
                strict_parse=False,
                ids=ids,
                limit=None,
            )
            runs[label][name] = _run_id(name, ns)
    try:
        print(report.build(args.out, args.data_dir, runs, "B", "all-at-once", args.n_boot))
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"autopsy report: {e}") from e


def cmd_tau_cf(args) -> None:
    """Executed counterfactual on the AgentRx tau failures, for the steps B flagged."""
    from agent_autopsy import tau_replay

    config = load_config(args.config)
    cfg = config.model(args.model)
    llm = LLM(
        get_backend(args.model, cfg),
        ledger=args.out / "ledger.jsonl",
        cache_dir=args.out / "cache",
        cfg=cfg,
        budget_cap_usd=config.budget_cap_usd,
        spend_ledger=config.spend_ledger,
    )
    traces = {t.id: t for t in load("agentrx-tau", args.data_dir)}
    failed = args.data_dir / "agentrx" / "data" / "tau_retail" / "tau_dataset_failed.json"
    runs = {str(r["task_id"]): r for r in json.loads(failed.read_text())}
    preds = [
        json.loads(line) for line in (args.out / args.symptoms_from / "predictions.jsonl").open()
    ]
    run_id = "agentrx-tau-tau_cf-" + re.sub(r"[^A-Za-z0-9.]+", "_", args.model)
    (args.out / run_id).mkdir(parents=True, exist_ok=True)
    results = (args.out / run_id / "results.jsonl").open("w")  # a row as each run finishes
    rows = []
    skipped = 0
    for p in preds:
        try:
            symptoms = json.loads(p["raw"])["symptoms"]
        except (json.JSONDecodeError, KeyError, TypeError):  # context overflow, empty trace
            skipped += 1
            continue
        trace, run = traces[p["trace_id"]], runs[p["trace_id"]]
        candidates = [k for k, _ in symptoms] or [p["step"]]
        llm.tag = f"{run_id}/{trace.id}"
        try:
            deltas = tau_replay.executed_deltas(
                run["info"]["task"], run["traj"], candidates, llm, args.samples, args.max_steps
            )
        except (QuotaExhausted, BudgetExceeded) as e:
            print(f"stopped {run_id} after {len(rows)} runs: {e}")
            print("re-run the same command to resume; finished calls come from the cache")
            raise SystemExit(2) from e
        best = max(candidates, key=lambda k: (deltas[k]["delta"], -candidates.index(k)))
        rows.append(
            {
                "trace_id": trace.id,
                "root": trace.primary.step,
                "b_pick": p["step"],
                "executed_pick": best,
                "candidates": {str(k): v for k, v in deltas.items()},
            }
        )
        print(json.dumps(rows[-1]), flush=True)
        results.write(json.dumps(rows[-1]) + "\n")
        results.flush()
    results.close()
    deltas = [[c["delta"] for c in r["candidates"].values()] for r in rows]
    counts = {
        "AgentRx root among B's flagged steps": sum(
            str(r["root"]) in r["candidates"] for r in rows
        ),
        "B's pick (earliest flagged) is the root": sum(r["b_pick"] == r["root"] for r in rows),
        "largest executed delta is the root": sum(r["executed_pick"] == r["root"] for r in rows),
        "some flagged step has delta > 0": sum(max(d) > 0 for d in deltas),
        "every delta = 0": sum(all(x == 0 for x in d) for d in deltas),
        "largest delta shared by 2+ flagged steps": sum(d.count(max(d)) > 1 for d in deltas),
    }
    if skipped:
        print(f"\nskipped {skipped} predictions with no symptoms (context overflow or empty trace)")
    print(f"\n| over {len(rows)} tau failures | runs |\n|---|---|")
    for name, count in counts.items():
        print(f"| {name} | {count} |")


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="autopsy")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("stats", help="summarize datasets")
    p.add_argument("--dataset", action="append", choices=list(DATASETS))
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("check-data", help="check the data against the pinned versions")
    p.add_argument("--dataset", action="append", choices=list(DATASETS))
    p.set_defaults(func=cmd_check_data)

    p = sub.add_parser("eval", help="run a method on datasets and score it")
    p.add_argument(
        "--dataset", action="append", choices=list(DATASETS), help="repeatable; default: all"
    )
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--model", default="fake", help="provider:model for LLM methods")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--ids", help="comma-separated trace ids to run, default: all")
    p.add_argument(
        "--no-ground-truth", action="store_true", help="hide the task's correct answer from the LLM"
    )
    p.add_argument(
        "--strict-parse",
        action="store_true",
        help="all_at_once: upstream regexes only, for comparison with published numbers",
    )
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--config", type=Path, default=Path("models.toml"))
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("report", help="rebuild the result tables from finished runs")
    p.add_argument("--split", choices=["dev", "dev-no-trail", "test", "mpbench"], required=True)
    p.add_argument("--model", required=True, help="provider:model the LLM methods ran with")
    p.add_argument("--no-ground-truth", action="store_true")
    p.add_argument("--n-boot", type=_positive, default=2000, help="resamples per method CI")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("tau-cf", help="executed counterfactual on the AgentRx tau failures")
    p.add_argument("--model", required=True, help="provider:model that redoes the runs")
    p.add_argument("--symptoms-from", required=True, help="run id of an autopsy_b run")
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--config", type=Path, default=Path("models.toml"))
    p.set_defaults(func=cmd_tau_cf)

    args = parser.parse_args(argv)
    load_dotenv()  # API keys kept in .env, for every command
    args.func(args)


if __name__ == "__main__":
    main()
