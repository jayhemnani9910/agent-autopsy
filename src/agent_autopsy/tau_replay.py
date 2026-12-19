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
