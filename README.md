# agent-autopsy

Failure attribution for LLM multi-agent systems. Given the trace of a failed run, agent-autopsy
names the agent and the step that caused the failure, explains the root cause, and suggests a
repair.

> Status: early. Loaders, metrics and the Who&When baselines are in place; LLM backends are next.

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

Small trimmed records from these datasets are used as test fixtures under `tests/fixtures/`.

## Usage

```bash
uv run autopsy eval --dataset whowhen-hc --method random
uv run autopsy eval --dataset agentrx-magentic --method last_agent
```

Methods: `random`, `last_agent`, `all_at_once`, `step_by_step`, `binary_search`.

## Metrics

- **agent acc**: predicted agent equals the labelled agent.
- **step acc**, **step ±k**: predicted step equals, or is within k of, the labelled step.
- **any-failure step acc**: predicted step is any labelled failure, root cause or not.
  On AgentRx, step acc scores the root cause, so the gap between the two shows how often a
  method finds a symptom instead of the cause.
- **category F1**: micro and macro F1 over failure categories (on MAST: vs an LLM judge).

## License

MIT
