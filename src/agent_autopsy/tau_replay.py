"""Replay a logged tau-bench retail run against a fresh database and score it.

Needs the optional `replay` extra (tau-bench). A replay with no changes must reproduce the
logged reward before any counterfactual replay can be trusted.

Only the agent's actions are replayed: tool calls are executed against the database, and
plain replies are recorded (the reward checks them for required outputs) but not sent to a
simulated user, since the user's logged answers are already fixed by the log.
"""

from __future__ import annotations

import json


def logged_actions(traj: list[dict]) -> list[tuple[str, dict]]:
    """(name, kwargs) for every assistant action, in order; plain replies become "respond"."""
    actions = []
    for m in traj:
        if m.get("role") != "assistant":
            continue
        calls = m.get("tool_calls") or []
        for call in calls:
            fn = call["function"]
            actions.append((fn["name"], json.loads(fn["arguments"] or "{}")))
        if not calls and m.get("content"):
            actions.append(("respond", {"content": m["content"]}))
    return actions


def replay_reward(task: dict, actions: list[tuple[str, dict]]) -> float:
    """Run `actions` on a fresh retail database and return tau-bench's reward for `task`."""
    from tau_bench.envs.retail.env import MockRetailDomainEnv
    from tau_bench.types import RESPOND_ACTION_NAME, Action, Task

    env = MockRetailDomainEnv(user_strategy="human", task_split="test", task_index=0)
    env.task = Task(**task)
    env.data = env.data_load_func()
    env.actions = []
    for name, kwargs in actions:
        action = Action(name=name, kwargs=kwargs)
        if name == RESPOND_ACTION_NAME or name in env.terminate_tools:
            # recorded only: a terminating tool would score immediately and a reply
            # would go to a simulated user
            env.actions.append(action)
            if name in env.terminate_tools:
                break
            continue
        env.step(action)
    return env.calculate_reward().reward


USER_OPENING = "Hi! How can I help you today?"  # tau-bench's user simulator opening


def _agent_action(text: str) -> tuple[str, dict]:
    """Parse tau-bench's ACT format; anything unparsable is a reply, as tau-bench does."""
    tail = text.split("Action:")[-1].strip().strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(tail)
        return parsed["name"], parsed.get("arguments") or {}
    except (json.JSONDecodeError, KeyError, TypeError):
        return "respond", {"content": tail}


def resume(
    task: dict, traj: list[dict], k: int, llm, sample: int = 0, max_steps: int = 30
) -> float:
    """Replay a logged run exactly up to log position k, then let `llm` act as both the agent
    and the simulated user from there on; return tau-bench's reward.

    `llm(messages, max_tokens) -> str` plays the agent with tau-bench's ACT prompt and the user
    with tau-bench's user-simulator prompt. A tool output at k is deterministic, so resuming
    there resumes at the assistant message that made the call. `sample` only marks the
    prompts, so repeated samples are separate cache entries.
    """
    from tau_bench.agents.chat_react_agent import ACT_INSTRUCTION
    from tau_bench.envs.retail.env import MockRetailDomainEnv
    from tau_bench.envs.user import LLMUserSimulationEnv
    from tau_bench.types import Action, Task

    while k > 0 and traj[k]["role"] == "tool":
        k -= 1
    env = MockRetailDomainEnv(user_strategy="human", task_split="test", task_index=0)
    env.task = Task(**task)
    env.data = env.data_load_func()
    env.actions = []
    tag = f"\n(session {sample})"
    agent = [
        {
            "role": "system",
            "content": env.wiki
            + "\n#Available tools\n"
            + json.dumps(env.tools_info)
            + ACT_INSTRUCTION
            + tag,
        }
    ]
    user_sys = LLMUserSimulationEnv.build_system_prompt(None, task["instruction"]) + tag
    user = [{"role": "system", "content": user_sys}, {"role": "user", "content": USER_OPENING}]

    def act(name: str, kwargs: dict) -> tuple[str, bool]:
        """Run one agent action; returns (what the agent sees next, done)."""
        action = Action(name=name, kwargs=kwargs)
        if name == "respond":
            env.actions.append(action)
            user.append({"role": "user", "content": kwargs.get("content", "")})
            return "", False
        if name in env.terminate_tools:
            env.actions.append(action)
            return "", True
        return "API output: " + env.step(action).observation, False

    for m in traj[1:k]:  # the prefix, exactly as logged
        if m["role"] == "user":
            agent.append({"role": "user", "content": m["content"]})
            user.append({"role": "assistant", "content": m["content"]})
        elif m["role"] == "assistant":
            for call in m.get("tool_calls") or []:
                fn = call["function"]
                args = json.loads(fn["arguments"] or "{}")
                agent.append(
                    {
                        "role": "assistant",
                        "content": "Action:\n"
                        + json.dumps({"name": fn["name"], "arguments": args}),
                    }
                )
                obs, _ = act(fn["name"], args)
                agent.append({"role": "user", "content": obs})
            if not m.get("tool_calls") and m.get("content"):
                agent.append(
                    {
                        "role": "assistant",
                        "content": "Action:\n"
                        + json.dumps({"name": "respond", "arguments": {"content": m["content"]}}),
                    }
                )
                act("respond", {"content": m["content"]})

    user_turn = traj[k]["role"] == "user"
    for _ in range(max_steps):
        if user_turn:
            reply = llm(user, 300).strip()
            if "###STOP###" in reply:
                break
            user.append({"role": "assistant", "content": reply})
            agent.append({"role": "user", "content": reply})
            user_turn = False
            continue
        text = llm(agent, 500)
        name, kwargs = _agent_action(text)
        agent.append(
            {
                "role": "assistant",
                "content": "Action:\n" + json.dumps({"name": name, "arguments": kwargs}),
            }
        )
        obs, done = act(name, kwargs)
        if done:
            break
        if name == "respond":
            user_turn = True
        else:
            agent.append({"role": "user", "content": obs})
    return env.calculate_reward().reward


def next_point(traj: list[dict], k: int) -> int | None:
    """The first position after k that `resume` can start from (tool outputs are not), or
    None when k is the last message."""
    j = k + 1
    while j < len(traj) and traj[j]["role"] == "tool":
        j += 1
    return j if j < len(traj) else None


def executed_deltas(
    task: dict, traj: list[dict], candidates: list[int], llm, samples: int = 3, max_steps: int = 30
) -> dict[int, dict]:
    """For each candidate step k of a failed run, measure its effect on success by running it:
    the success rate when the model redoes the run from k, minus the rate when it keeps step k
    as logged and redoes the run from the next step. A large positive delta means step k, as
    logged, is what made the run fail."""
    rates: dict[int | None, float] = {}

    def rate(k: int | None) -> float:
        if k is not None:
            while k > 0 and traj[k]["role"] == "tool":
                k -= 1
        if k not in rates:
            if k is None:  # nothing left to redo: the run as logged
                rates[k] = replay_reward(task, logged_actions(traj))
            else:
                runs = [resume(task, traj, k, llm, s, max_steps) for s in range(samples)]
                rates[k] = sum(runs) / samples
        return rates[k]

    out = {}
    for k in candidates:
        redo, keep = rate(k), rate(next_point(traj, k))
        out[k] = {"redo": redo, "keep": keep, "delta": redo - keep}
    return out
