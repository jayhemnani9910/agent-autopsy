"""The autopsy pipeline: from symptoms back to the root cause.

Stages, each one or more LLM calls (cached by prompt, so variants that share a stage reuse it):
  0. render   clip long steps so the whole trace fits the context budget
  1. symptoms rule flags (errors, repeats) plus one call listing up to 3 wrong steps,
              earliest first
  2. trace    per symptom, provenance proposes the steps that introduced its facts and one
              call picks the origin (one hop; a second hop hurt on dev)
  3. check    counterfactual judge on the top 2 origins plus the earliest symptom: had
              step k been right, would the run have succeeded?
  4-5. explain category and repair for the chosen step (variants A and B)

Variants for ablation: A full; B blames the earliest symptom (no stage 2-3); C takes the
top origin (no stage 3); D lets the LLM pick origins from all earlier steps (no provenance).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence

from agent_autopsy.llm import LLM
from agent_autopsy.methods import Prediction
from agent_autopsy.provenance import introducers, ranked_parents
from agent_autopsy.schema import Step, Trace

VARIANTS = ("A", "B", "C", "D")
BUDGET_CHARS = 60_000  # whole-trace prompts; ~20k tokens, fits a 32k context
STEP_CHARS = 3_000  # one step shown on its own
MAX_SYMPTOMS = 3
TOP_K = 3
NO_SYMPTOMS = "final step of a failed run"  # the fallback when no step could be parsed
SYSTEM = {"role": "system", "content": "You analyze failed runs of LLM multi-agent systems."}

_FLAG = re.compile(
    r"Traceback|Exception|\bError\b|exitcode: [1-9]|exit code [1-9]|timed? ?out|not found|"
    r"failed|unable to|cannot",
    re.IGNORECASE,
)


# --- stage 0: rendering ---


def _clip(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    head = int(cap * 0.7)
    tail = cap - head
    return f"{text[:head]}\n…[{len(text) - cap} chars omitted]…\n{text[-tail:]}"


def _who(s: Step) -> str:
    return s.speaker or s.agent


def render(steps: Sequence[Step], budget: int = BUDGET_CHARS) -> str:
    """Every step as `[i] speaker: content`, long steps clipped evenly to fit `budget`."""
    sizes = [len(s.content) for s in steps]
    cap = max(sizes, default=0)
    if sum(sizes) > budget:
        lo, hi = 200, cap
        while lo < hi:  # largest per-step cap that fits
            mid = (lo + hi + 1) // 2
            if sum(min(n, mid) for n in sizes) <= budget:
                lo = mid
            else:
                hi = mid - 1
        cap = lo
    return "\n\n".join(f"[{s.index}] {_who(s)}: {_clip(s.content, cap)}" for s in steps)


def _header(trace: Trace, with_ground_truth: bool) -> str:
    out = f"The task was:\n{trace.task}\n"
    if with_ground_truth and trace.ground_truth:
        out += f"The correct answer is: {trace.ground_truth}\n"
    return out + "The run failed.\n"


# --- stage 1: symptoms ---


def rule_flags(trace: Trace, limit: int = 5) -> list[int]:
    """Steps with error text, or repeating the previous step by the same agent."""
    flags = []
    for i, s in enumerate(trace.steps[1:], start=1):
        prev = trace.steps[i - 1]
        repeat = s.agent == prev.agent and s.content.strip() and s.content == prev.content
        if _FLAG.search(s.content) or repeat:
            flags.append(i)
    return flags[-limit:]


def find_symptoms(trace: Trace, llm: LLM, with_ground_truth: bool) -> list[tuple[int, str]]:
    flags = rule_flags(trace)
    hint = (
        f"Automatic checks flagged steps {', '.join(map(str, flags))} (error text or repeats).\n"
        if flags
        else ""
    )
    prompt = (
        _header(trace, with_ground_truth)
        + hint
        + "\nHere is the run, one step per entry:\n\n"
        + render(trace.steps)
        + f"\n\nList up to {MAX_SYMPTOMS} steps where something goes wrong: an error, a wrong "
        "or unsupported claim, a wrong action, a wrong final answer. Start from the EARLIEST "
        "step that is wrong, not only where the failure becomes obvious. Answer one per line, "
        "earliest first, exactly as:\nSTEP <number>: <what is wrong>"
    )
    text = llm([SYSTEM, {"role": "user", "content": prompt}], 400)
    found: dict[int, str] = {}
    for m in re.finditer(r"STEP\s*\[?(\d+)\]?\s*[:\-]\s*(.*)", text, re.IGNORECASE):
        k = int(m.group(1))
        if 0 <= k < len(trace.steps) and k not in found:
            found[k] = m.group(2).strip()
    if not found:
        found[len(trace.steps) - 1] = NO_SYMPTOMS
    return sorted(found.items())[:MAX_SYMPTOMS]


# --- stage 2: backward trace ---


def _candidates(trace: Trace, k: int, provenance: bool) -> tuple[list[int], dict[int, list[str]]]:
    if not provenance:
        return list(range(k)), {}
    shared = introducers(trace.steps, k, trace.task)
    cands = ranked_parents(trace.steps, k, trace.task)
    prev = next(
        (j for j in range(k - 1, -1, -1) if trace.steps[j].agent != trace.steps[k].agent), None
    )
    if prev is not None and prev not in cands:
        cands.append(prev)  # the instruction or input right before, even without shared facts
    return sorted(cands), shared


def find_origin(
    trace: Trace, llm: LLM, k: int, problem: str, with_ground_truth: bool, provenance: bool
) -> tuple[int, str]:
    cands, shared = _candidates(trace, k, provenance)
    if not cands:
        return k, "no earlier step"
    if provenance:
        shown = "\n\n".join(
            f"[{j}] {_who(trace.steps[j])}"
            + (
                f" (first introduced: {', '.join(f.split(':', 1)[1] for f in shared[j][:6])})"
                if j in shared
                else ""
            )
            + f": {_clip(trace.steps[j].content, STEP_CHARS)}"
            for j in cands
        )
    else:
        shown = render(trace.steps[:k], BUDGET_CHARS - STEP_CHARS)
    prompt = (
        _header(trace, with_ground_truth) + f"\nStep {k} shows a problem: {problem}\n\n"
        f"[{k}] {_who(trace.steps[k])}: {_clip(trace.steps[k].content, STEP_CHARS)}\n\n"
        "Earlier steps it may depend on:\n\n"
        + shown
        + f"\n\nDid the problem at step {k} come from an earlier step whose own content is "
        "wrong: a false fact, a wrong action or result, or a wrong instruction? Stating the "
        "task or giving a reasonable plan is not wrong. Name an earlier step only if it is "
        f"clearly wrong itself; otherwise answer {k}.\n"
        "Answer exactly as:\nORIGIN: <number>\nWHY: <one sentence>"
    )
    text = llm([SYSTEM, {"role": "user", "content": prompt}], 300)
    m = re.search(r"ORIGIN:\s*\[?(\d+)", text, re.IGNORECASE)
    why = re.search(r"WHY:\s*(.*)", text, re.IGNORECASE)
    origin = int(m.group(1)) if m else k
    if origin != k and origin not in cands:
        origin = k
    return origin, why.group(1).strip() if why else problem


def trace_back(
    trace: Trace,
    llm: LLM,
    symptoms: list[tuple[int, str]],
    with_ground_truth: bool,
    provenance: bool,
    hops: int = 1,
) -> list[list[int]]:
    """One chain per symptom: [symptom, origin, origin of origin, ...]."""
    chains = []
    for k, problem in symptoms:
        chain = [k]
        for _ in range(hops):
            origin, problem = find_origin(
                trace, llm, chain[-1], problem, with_ground_truth, provenance
            )
            if origin == chain[-1]:
                break
            chain.append(origin)
        chains.append(chain)
    return chains


def rank_origins(chains: list[list[int]]) -> list[int]:
    """Deepest origin of each chain by votes then earliest; other chain steps after."""
    votes = Counter(c[-1] for c in chains)
    ranked = sorted(votes, key=lambda j: (-votes[j], j))
    rest = sorted({j for c in chains for j in c} - set(ranked))
    return ranked + rest


# --- stage 3: counterfactual check ---


def cf_candidates(ranked: list[int], earliest_symptom: int) -> list[int]:
    """Top origins, keeping the earliest symptom in: tracing often climbs past the cause."""
    return list(dict.fromkeys([*ranked[: TOP_K - 1], earliest_symptom, *ranked]))[:TOP_K]


def counterfactual(trace: Trace, llm: LLM, k: int, with_ground_truth: bool) -> float:
    """Judge's probability that the run would have succeeded had step k been right."""
    prompt = (
        _header(trace, with_ground_truth)
        + "\nHere is the run:\n\n"
        + render(trace.steps)
        + f"\n\nConsider step {k} ({_who(trace.steps[k])}). Suppose step {k} had been done "
        "correctly and every later step adapted to it. Would the run then have succeeded? "
        "Give the verdict first, then one short sentence. Answer exactly as:\n"
        f"WOULD SUCCEED: yes or no\nCONFIDENCE: <0-100>\nCORRECT VERSION: <what step {k} "
        "should have done>"
    )
    text = llm([SYSTEM, {"role": "user", "content": prompt}], 400)
    yes = re.search(r"WOULD SUCCEED:\s*\**\s*(yes|no)", text, re.IGNORECASE)
    conf = re.search(r"CONFIDENCE:\s*(\d+)", text, re.IGNORECASE)
    c = min(int(conf.group(1)), 100) / 100 if conf else 0.5
    if not yes:
        return 0.5
    return c if yes.group(1).lower() == "yes" else 1 - c


# --- stage 4-5: explanation ---


def explain(
    trace: Trace, llm: LLM, k: int, with_ground_truth: bool, categories: Sequence[str]
) -> tuple[str, list[str]]:
    cat = f"Pick the failure category from: {', '.join(categories)}.\n" if categories else ""
    prompt = (
        _header(trace, with_ground_truth)
        + f"\nThe root cause is step {k}:\n[{k}] {_who(trace.steps[k])}: "
        + _clip(trace.steps[k].content, STEP_CHARS)
        + f"\n\n{cat}Answer exactly as:\n"
        + ("CATEGORY: <category>\n" if categories else "")
        + "CAUSE: <what went wrong, one sentence>\nREPAIR: <how to fix it, one sentence>"
    )
    text = llm([SYSTEM, {"role": "user", "content": prompt}], 200)
    cats = [c for c in categories if re.search(rf"CATEGORY:.*{re.escape(c)}", text, re.IGNORECASE)]
    return text.strip(), cats[:1]


# --- entry point ---


def autopsy(
    trace: Trace,
    llm: LLM,
    variant: str = "A",
    with_ground_truth: bool = True,
    categories: Sequence[str] = (),
) -> Prediction:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if not trace.steps:
        return Prediction(None, None, raw="empty trace")
    stages: dict = {"symptoms": find_symptoms(trace, llm, with_ground_truth)}
    if variant == "B":
        k = stages["symptoms"][0][0]
    else:
        chains = trace_back(trace, llm, stages["symptoms"], with_ground_truth, variant != "D")
        ranked = rank_origins(chains)
        stages.update(chains=chains, ranked=ranked)
        k = ranked[0]
        if variant in ("A", "D"):
            cands = cf_candidates(ranked, stages["symptoms"][0][0])
            scores = {j: counterfactual(trace, llm, j, with_ground_truth) for j in cands}
            stages["counterfactual"] = scores
            k = max(scores, key=lambda j: (scores[j], -cands.index(j)))
    reason, cats = "", []
    if variant in ("A", "B"):  # explaining never changes the chosen step
        reason, cats = explain(trace, llm, k, with_ground_truth, categories)
    parsed = stages["symptoms"][0][1] != NO_SYMPTOMS
    return Prediction(
        agent=trace.steps[k].agent,
        step=k,
        reason=reason,
        categories=cats,
        raw=json.dumps(stages),
        parsed=parsed,
    )
