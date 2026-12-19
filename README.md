# agent-autopsy

Failure attribution for LLM multi-agent systems. Given the trace of a failed run, agent-autopsy
names the agent and the step that caused the failure, explains the root cause, and suggests a
repair.

> Status: early. Loaders, metrics, the Who&When baselines and LLM backends are in place.

## Install

```bash
uv sync
```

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

Methods: `random`, `last_agent`, `all_at_once`, `step_by_step`, `binary_search`.

LLM methods take `--model provider:model` with provider `gemini`, `anthropic` or `ollama`,
and `--no-ground-truth` to hide the task's answer from the model:

```bash
uv run autopsy eval --dataset whowhen-hc --method all_at_once --model ollama:qwen3.5:9b
```

API keys (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`) are read from the environment or a `.env`
file. `models.toml` holds each model's price or free-tier limits and a hard spend cap across
all paid calls. Every call is logged to `runs/ledger.jsonl` and cached under `runs/cache/`,
so an interrupted run resumes where it stopped.

## Replay

`uv sync --extra replay` installs [tau-bench](https://github.com/sierra-research/tau-bench).
`agent_autopsy.tau_replay` re-executes a logged tau-bench retail run on a fresh database and
scores it; with no changes it reproduces the logged reward on all 129 AgentRx runs.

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
