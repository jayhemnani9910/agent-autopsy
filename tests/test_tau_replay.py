import json
from pathlib import Path

import pytest

from agent_autopsy.tau_replay import logged_actions, replay_reward

pytest.importorskip("tau_bench")

FIX = Path(__file__).parent / "fixtures"
READ_ONLY = ("get_", "find_", "list_", "calculate", "think", "respond")


def test_logged_actions_reads_tool_calls_and_replies():
    traj = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"function": {"name": "get_user_details", "arguments": '{"user_id": "u1"}'}}
            ],
        },
        {"role": "tool", "content": "{}"},
        {"role": "assistant", "content": "Done."},
    ]
    assert logged_actions(traj) == [
        ("get_user_details", {"user_id": "u1"}),
        ("respond", {"content": "Done."}),
    ]


def test_unchanged_replay_reproduces_success():
    run = json.loads((FIX / "tau_success_40.json").read_text())
    assert replay_reward(run["info"]["task"], logged_actions(run["traj"])) == 1.0


def test_dropping_the_last_write_fails_the_task():
    run = json.loads((FIX / "tau_success_40.json").read_text())
    acts = logged_actions(run["traj"])
    last_write = max(i for i, (n, _) in enumerate(acts) if not n.startswith(READ_ONLY))
    cut = acts[:last_write] + acts[last_write + 1 :]
    assert replay_reward(run["info"]["task"], cut) == 0.0


def test_unchanged_replay_reproduces_failure():
    run = json.loads((FIX / "agentrx/data/tau_retail/tau_dataset_failed.json").read_text())[0]
    full = json.loads((FIX / "agentrx/data/ground_truth/tau_ground_truth.json").read_text())[0]
    assert run["task_id"] == full["trajectory_id"]
    assert run["reward"] == 0.0
    assert replay_reward(run["info"]["task"], logged_actions(run["traj"])) == 0.0


def _scripted(traj, k):
    """A fake LLM that replays the logged suffix from k: agent actions and user turns."""
    from agent_autopsy.tau_replay import USER_OPENING

    agent_out, user_out = [], []
    for m in traj[k:]:
        if m["role"] == "assistant":
            for call in m.get("tool_calls") or []:
                fn = call["function"]
                agent_out.append(
                    json.dumps({"name": fn["name"], "arguments": json.loads(fn["arguments"])})
                )
            if not m.get("tool_calls") and m.get("content"):
                agent_out.append(
                    json.dumps({"name": "respond", "arguments": {"content": m["content"]}})
                )
        elif m["role"] == "user":
            user_out.append(m["content"])
    user_out.append("###STOP###")

    def llm(messages, max_tokens):
        if messages[1]["content"] == USER_OPENING:  # the user simulator's history
            return user_out.pop(0)
        return "Action:\n" + agent_out.pop(0)

    return llm, agent_out


def _last_write(traj):
    return max(
        i
        for i, m in enumerate(traj)
        if m["role"] == "assistant"
        and any(not c["function"]["name"].startswith(READ_ONLY) for c in m.get("tool_calls") or [])
    )


def test_resume_with_the_logged_suffix_reproduces_success():
    from agent_autopsy.tau_replay import resume

    run = json.loads((FIX / "tau_success_40.json").read_text())
    k = _last_write(run["traj"])
    llm, left = _scripted(run["traj"], k)
    assert resume(run["info"]["task"], run["traj"], k, llm) == 1.0
    assert left == []  # every scripted agent action was used


def test_resume_that_skips_the_write_fails():
    from agent_autopsy.tau_replay import resume

    run = json.loads((FIX / "tau_success_40.json").read_text())
    traj = run["traj"]
    k = _last_write(traj)
    llm, _ = _scripted(traj[:k] + traj[k + 2 :], k)  # drop the write and its tool output
    assert resume(run["info"]["task"], traj, k, llm) == 0.0


def test_resume_at_a_tool_output_starts_at_its_call():
    from agent_autopsy.tau_replay import resume

    run = json.loads((FIX / "tau_success_40.json").read_text())
    k = _last_write(run["traj"])
    llm, left = _scripted(run["traj"], k)
    assert resume(run["info"]["task"], run["traj"], k + 1, llm) == 1.0
    assert left == []


def test_agent_action_parsing():
    from agent_autopsy.tau_replay import _agent_action

    assert _agent_action(
        'Thought\nAction:\n{"name": "get_user_details", "arguments": {"a": 1}}'
    ) == (
        "get_user_details",
        {"a": 1},
    )
    assert _agent_action('Action:\n```json\n{"name": "x", "arguments": {}}\n```') == ("x", {})
    assert _agent_action("Sure, one moment.") == ("respond", {"content": "Sure, one moment."})
