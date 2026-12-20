# agent-autopsy

Failure attribution for LLM multi-agent systems. Given the trace of a failed run, agent-autopsy
names the agent and the step that caused the failure, explains the root cause, and suggests a
repair.

> Status: research code. The results below are on a local 9B model (qwen3.5:9b).

Main findings, from the tables below:

- The labels have a low ceiling. MP-Bench's three annotators agree with each other on the
  earliest failing step in only about 26% of runs, so every step accuracy here sits under a
  low ceiling. Benchmarks that label the same runs disagree too.
- Labels are positional. A step chosen by position alone, with no reading of the run, is a
  strong baseline, and on TRAIL it beats every method.
- `autopsy_b` (blame the earliest visible mistake) beats a position prior learned on dev,
  both on dev and on unseen MP-Bench runs. It does not beat the best constant step chosen
  on the evaluated data itself, and it does not find AgentRx's root causes.

## Install

```bash
uv sync
```

For Claude models: `ant auth login`, or set `ANTHROPIC_API_KEY`.

## Data

Datasets are downloaded, never committed:

```bash
scripts/download_data.sh          # into ./data
uv run autopsy stats
```

Every source is pinned to a commit or Hugging Face revision in `agent_autopsy/pins.py`,
with a sha256 over the files the loaders read. The download script ends with
`autopsy check-data`, which fails if anything differs from the pins. After that, every
`eval` checks the data again, refuses to run on changed data, and writes the versions it
read into `metrics.json`.

| Dataset | Source | License | Labels |
|---|---|---|---|
| Who&When | [Kevin355/Who_and_When](https://huggingface.co/datasets/Kevin355/Who_and_When) | MIT | agent, step, reason |
| AgentRx | [microsoft/AgentRx](https://github.com/microsoft/AgentRx) | MIT | agent, step, category, root cause |
| TRAIL | [patronus-ai/trail-benchmark](https://github.com/patronus-ai/trail-benchmark) | MIT | span, category, impact |
| MAST | [mcemri/MAST-Data](https://huggingface.co/datasets/mcemri/MAST-Data) | CC-BY-4.0 | trace-level failure modes (LLM judge) |
| MP-Bench | [adobe-research/multi-agent-eval-bench](https://github.com/adobe-research/multi-agent-eval-bench) | Adobe Research License | every failing step, 3 annotators |

The 44 AgentRx Magentic traces are Who&When Hand-Crafted runs with new labels, and MP-Bench
re-annotates Who&When runs, so `agent_autopsy.splits` keeps tuning (dev) and test traces apart.

Small trimmed records from these datasets are used as test fixtures under `tests/fixtures/`;
MP-Bench fixtures are synthetic, in its format.

## Usage

```bash
uv run autopsy eval --dataset whowhen-hc --method random
uv run autopsy eval --dataset agentrx-magentic --method last_agent
```

Methods: `random`, `last_agent`, `position_prior`, `all_at_once`, `step_by_step`,
`binary_search`, and the autopsy pipeline. `autopsy_b` asks once for the steps where something
goes wrong, blames the earliest, then explains it and suggests a repair. `autopsy` adds a fact-provenance trace back
and an LLM counterfactual; `autopsy_c` and `autopsy_d` drop one of those each.
`position_prior` reads nothing: it learns the median relative position of the labelled step
per source on dev, and predicts that position in each trace.

LLM methods take `--model provider:model` with provider `gemini`, `anthropic` or `ollama`,
and `--no-ground-truth` to hide the task's answer from the model:

```bash
uv run autopsy eval --dataset whowhen-hc --method all_at_once --model ollama:qwen3.5:9b
```

API keys (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`) are read from the environment or a `.env`
file. `models.toml` holds each model's price or free-tier limits and a hard spend cap across
all paid calls. Every call is logged to `runs/ledger.jsonl` and cached under `runs/cache/`,
so an interrupted run resumes where it stopped.

Rebuild the result tables from finished runs:

```bash
uv run autopsy report --split test --model ollama:qwen3.5:9b --no-ground-truth
```

`--split` is `dev`, `dev-no-trail`, `test` or `mpbench`.

## Results

Dev (257 traces: Who&When minus the runs AgentRx relabels, and TRAIL-GAIA) was used to pick
the method; test (73 AgentRx traces: 44 Magentic, 29 tau-bench retail) was run once. qwen3.5:9b;
dev runs see the task's answer, test traces have none. Brackets are 95% bootstrap CIs.
"In-sample" rows are fit on the traces they are scored on: an upper bound, not a method.
The position prior is learned on dev, so it is in-sample there and out-of-sample elsewhere.

| | dev root | dev any-failure | dev without TRAIL root | test root | test any-failure |
|---|---|---|---|---|---|
| random | .110 [.071, .152] | .146 | .157 | .068 [.014, .123] | .082 |
| last agent | .008 [.000, .020] | .035 | .007 | .137 [.068, .219] | .356 |
| position prior | .126 [.087, .169] | .157 | .150 | .000 [.000, .000] | .068 |
| all at once | .071 [.040, .106] | .071 | .129 | .027 [.000, .068] | .068 |
| autopsy_b | .201 [.152, .252] | .256 | .307 [.229, .386] | .041 [.000, .096] | .164 |
| best constant step (in-sample) | .303 [.247, .361] | .303 | .264 | .137 [.068, .219] | .219 |

A bug fix changed `autopsy_b` on test after it was first run. When the model listed more than
3 mistakes, the code kept the 3 latest instead of the 3 earliest, so the earliest was
dropped. Fixed, this changes 2 of 73 test predictions and test root
accuracy goes from .055 to .041 (any-failure .164 either way). Dev has no such case.

Same 44 Magentic runs, same predictions, scored against each benchmark's label:

| | AgentRx root | AgentRx any-failure | Who&When step |
|---|---|---|---|
| random | .045 | .068 | .000 |
| last agent | .205 | .545 | .159 |
| position prior | .000 | .114 | .000 |
| all at once | .045 | .114 | .023 |
| autopsy_b | .045 | .227 | .091 |
| best constant step (in-sample) | .136 | .250 | .205 |

MP-Bench, the 112 runs taken from MAST logs (Magentic-One, none of them in dev or test, never
used for tuning). MP-Bench has no root-cause label; here "root" is the earliest step that at
least 2 of its 3 annotators marked as failing (our reading), and any-failure is any such step.

| | root [95% CI] | any-failure |
|---|---|---|
| random | .034 [.000, .076] | .239 |
| last agent | .045 [.011, .092] | .864 |
| position prior | .057 [.012, .110] | .182 |
| all at once | .045 [.011, .093] | .080 |
| autopsy_b | .170 [.092, .253] | .398 |
| best constant step (in-sample) | .159 [.087, .242] | .182 |
| one annotator vs the other two (human ceiling) | .259 | |

The last row scores each annotator's earliest failing step against the earliest step the other
two both marked, over the 247 (annotator, run) pairs where those two agree on some step.
Pairs of annotators agree on the earliest failing step in 25-28% of the runs both marked
(33-43% within one step).

- The ceiling is low. Humans who agree that a run failed mostly disagree on where it first
  went wrong, so a method at .170 on MP-Bench is about two thirds of the way to human
  agreement, and small differences between methods are within label noise.
- Labels are positional, most of all on TRAIL. TRAIL marks no root, so its primary label is
  our pick of the earliest annotated span. Predicting step 6 for every TRAIL-GAIA trace scores
  .351, the dev-learned position prior .096, and `autopsy_b` .070. This is why the in-sample
  best constant step tops dev; without TRAIL, `autopsy_b` leads it (+.043 [-.050, +.136]).
- `autopsy_b` beats the position prior: on dev, where the prior is in-sample, by +.075
  [+.016, +.134], and on the unseen MP-Bench runs, where it was learned on other data, by
  +.114 [+.023, +.207]. So its MP-Bench result is not just a guess at an early step. It only
  ties the best constant step chosen on MP-Bench itself (+.011 [-.097, +.118]). On AgentRx,
  the prior learned on dev scores .000 on both Magentic and tau-bench, and nothing beats the
  in-sample constant.
- Methods often name a symptom, not the cause. Blaming the last agent finds a labelled
  failure in 55% of AgentRx Magentic runs but the root cause in only 20%; on MP-Bench, a
  marked failure in 86% but the earliest in under 5%.
- The benchmarks disagree. On the 44 runs both label, Who&When and AgentRx name the same step
  in 16 and the same agent in 27; MP-Bench's annotators include neither step in 20 of 43.
  Which label set is used changes how methods rank. Annotators also disagree on why: of the
  479 steps a majority of MP-Bench annotators mark as failing, 278 have no failure category
  that two of them share, and those are left out of category F1.
- All at once is also limited by context: 27 dev and 13 test traces do not fit 32k tokens.
  Leaving those out does not change the ranking.
- Executed counterfactual (tau-bench failures, qwen redoing each flagged step 3 times): the step
  whose redo helps most is the root cause in 1 of 29 runs, the same as `autopsy_b`. qwen rarely
  recovers a failed run (15% of redos succeed), so every flagged step scores 0 in 17 runs. A
  Haiku 5.5 pilot on 5 of the failures recovered 3/10 redos against qwen's 2/10 on the same
  resumes, so a stronger model was not run at scale.
- Gemini: only `all_at_once` with gemini-3.5-flash-lite was completed (Who&When, TRAIL,
  AgentRx; results in `runs/`). Binary search and the larger Gemini model were stopped before
  they finished and are not reported.

Related: [Structural Baselines Matter for Agent Failure Detection and
Attribution](https://arxiv.org/abs/2610.16661) (Naagarajan and Streif, 2026) argues for
reporting attribution as gain over a positional baseline; these results agree on these
benchmarks. [TRIAGE](https://aclanthology.org/2026.aacl-short.27/) (Wang, AACL 2026) finds that
an LLM council ranks a different step first for repair than the Who&When label in 59.3% of
traces, in line with the label disagreement above.

## Replay

`uv sync --extra replay` installs [tau-bench](https://github.com/sierra-research/tau-bench).
`agent_autopsy.tau_replay` re-executes a logged tau-bench retail run on a fresh database and
scores it; with no changes it reproduces the logged reward on all 129 AgentRx runs.
`tau_replay.resume` replays a run up to a step, then lets a model continue as both the agent
and the simulated user (with tau-bench's own prompts), so a step's effect on success can be
measured by running it, not by asking a model to imagine it.

## Metrics

- **agent acc**: predicted agent equals the labelled agent.
- **step acc**, **step ±k**: predicted step equals, or is within k of, the labelled step.
- **any-failure step acc**: predicted step is any labelled failure, root cause or not.
  On AgentRx, step acc scores the root cause, so the gap between the two shows how often a
  method finds a symptom instead of the cause.
- **bootstrap CI**: `eval.bootstrap_ci` resamples traces with their predictions, so paired
  statistics such as the gap keep their pairing.
- **category F1**: micro and macro F1 over failure categories (on MAST: vs an LLM judge).

## License

MIT
