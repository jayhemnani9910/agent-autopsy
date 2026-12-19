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
