# agent-autopsy

Failure attribution for LLM multi-agent systems. Given the trace of a failed run, agent-autopsy
names the agent and the step that caused the failure, explains the root cause, and suggests a
repair.

> Status: research code. The results below are on a local 9B model (qwen3.5:9b).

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

| Dataset | Source | License | Labels |
|---|---|---|---|
| Who&When | [mingyin1/Agents_Failure_Attribution](https://github.com/mingyin1/Agents_Failure_Attribution) | MIT | agent, step, reason |
| AgentRx | [microsoft/AgentRx](https://github.com/microsoft/AgentRx) | MIT | agent, step, category, root cause |
| TRAIL | [patronus-ai/trail-benchmark](https://github.com/patronus-ai/trail-benchmark) | MIT | span, category, impact |
| MAST | [mcemri/MAST-Data](https://huggingface.co/datasets/mcemri/MAST-Data) | CC-BY-4.0 | trace-level failure modes (LLM judge) |
| MP-Bench | [adobe-research/multi-agent-eval-bench](https://github.com/adobe-research/multi-agent-eval-bench) | Adobe Research License | every failing step, 3 annotators |

The 44 AgentRx Magentic traces are Who&When Hand-Crafted runs with new labels, and MP-Bench
re-annotates Who&When runs, so `agent_autopsy.splits` keeps tuning (dev) and test traces apart.

Small trimmed records from these datasets are used as test fixtures under `tests/fixtures/`.

## Usage

```bash
uv run autopsy eval --dataset whowhen-hc --method random
uv run autopsy eval --dataset agentrx-magentic --method last_agent
```

Methods: `random`, `last_agent`, `all_at_once`, `step_by_step`, `binary_search`, and the
autopsy pipeline. `autopsy_b` asks once for the steps where something goes wrong, blames the
earliest, then explains it and suggests a repair. `autopsy` adds a fact-provenance trace back
and an LLM counterfactual; `autopsy_c` and `autopsy_d` drop one of those each.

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

`--split` is `dev`, `test` or `mpbench`.

## Results

Dev (257 traces: Who&When minus the runs AgentRx relabels, and TRAIL-GAIA) was used to pick
the method; test (73 AgentRx traces: 44 Magentic, 29 tau-bench retail) was run once. qwen3.5:9b;
dev runs see the task's answer, test traces have none. Brackets are 95% bootstrap CIs.

| | dev root | dev any-failure | test root | test any-failure |
|---|---|---|---|---|
| random | .110 [.071, .152] | .146 | .068 [.014, .123] | .082 |
| last agent | .008 [.000, .020] | .035 | .137 [.068, .219] | .356 |
| all at once | .071 [.040, .106] | .071 | .027 [.000, .068] | .068 |
| autopsy_b | .201 [.152, .252] | .256 | .055 [.014, .110] | .164 |

Same 44 Magentic runs, same predictions, scored against each benchmark's label:

| | AgentRx root | AgentRx any-failure | Who&When step |
|---|---|---|---|
| random | .045 | .068 | .000 |
| last agent | .205 | .545 | .159 |
| all at once | .045 | .114 | .023 |
| autopsy_b | .068 | .250 | .114 |

MP-Bench, the 112 runs taken from MAST logs (Magentic-One, none of them in dev or test, never
used for tuning). MP-Bench has no root-cause label; here "root" is the earliest step that at
least 2 of its 3 annotators marked as failing (our reading), and any-failure is any such step.

| | root [95% CI] | any-failure |
|---|---|---|
| random | .034 [.000, .076] | .239 |
| last agent | .045 [.011, .092] | .864 |
| all at once | .045 [.011, .093] | .080 |
| autopsy_b | .159 [.082, .239] | .375 |

- Methods often name a symptom, not the cause. Blaming the last agent finds a labelled
  failure in 55% of AgentRx Magentic runs but the root cause in only 20%; on MP-Bench, a
  marked failure in 86% but the earliest in under 5%.
- The benchmarks disagree. On the 44 runs both label, Who&When and AgentRx name the same step
  in 16 and the same agent in 27; MP-Bench's annotators include neither step in 20 of 43.
  Which label set is used changes how methods rank.
- `autopsy_b` finds the first visible mistake. It beats every baseline where that is what is
  labelled: on dev (paired difference vs random +.091 [+.028, +.153]) and on the unseen
  MP-Bench runs (+.125 [+.036, +.215]). It does not beat them on AgentRx's root-cause labels.
- All at once is also limited by context: 27 dev and 13 test traces do not fit 32k tokens.
  Leaving those out does not change the ranking.
- Executed counterfactual (tau-bench failures, qwen redoing each flagged step 3 times): the step
  whose redo helps most is the root cause in 1 of 29 runs, the same as `autopsy_b`. qwen rarely
  recovers a failed run (15% of redos succeed), so every flagged step scores 0 in 17 runs. A
  Haiku 5.5 pilot on 5 of the failures recovered 3/10 redos against qwen's 2/10 on the same
  resumes, so a stronger model was not run at scale.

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
