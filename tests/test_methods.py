from agent_autopsy.llm import LLM, FakeLLM
from agent_autopsy.methods.baselines import (
    last_agent,
    learn_position_priors,
    position_prior,
    random_guess,
)
from agent_autopsy.methods.whowhen import (
    all_at_once,
    binary_search,
    parse_all_at_once,
    step_by_step,
)
from agent_autopsy.schema import Label, Step, Trace


def make_trace(n=8):
    steps = [
        Step(i, ["Planner", "Coder"][i % 2], f"msg {i}", ["Planner", "Coder"][i % 2])
        for i in range(n)
    ]
    return Trace(
        id="x",
        source="test",
        task="Add 2+2",
        steps=steps,
        labels=[Label("Coder", 5)],
        ground_truth="4",
    )


def test_random_is_seeded_and_in_range():
    t = make_trace()
    a = random_guess(t, seed=1, categories=["p", "q"])
    b = random_guess(t, seed=1, categories=["p", "q"])
    assert (a.agent, a.step, a.categories) == (b.agent, b.step, b.categories)
    assert a.agent in t.agents and 0 <= a.step < 8 and a.categories[0] in {"p", "q"}


def test_last_agent():
    p = last_agent(make_trace())
    assert (p.agent, p.step) == ("Coder", 7)


def test_parse_all_at_once_upstream_format():
    text = "Agent Name: WebSurfer\n Step Number: 12\n Reason for Mistake: clicked ads"
    p = parse_all_at_once(text)
    assert (p.agent, p.step, p.reason) == ("WebSurfer", 12, "clicked ads")
    assert parse_all_at_once("no idea").step is None


def test_parse_all_at_once_fallback_for_loose_formats():
    agents = ["DataAnalysis_Expert", "Analysis_Expert", "Verifier"]
    cases = {
        "Agent Analysis_Expert:\nStep 4:\nReason": ("Analysis_Expert", 4),
        "DataAnalysis_Expert: 2  \nReason for Mistake: x": ("DataAnalysis_Expert", 2),
        "Verifier\n 7\n Verifier trusted a bad count": ("Verifier", 7),
        "1. **The agent**: `Verifier`\n2. **Step Number**: 3": ("Verifier", 3),
    }
    for text, want in cases.items():
        p = parse_all_at_once(text, agents)
        assert (p.agent, p.step) == want, text
    # strict format wins over the fallback, and nothing is guessed without known agents
    p = parse_all_at_once("Agent Name: Verifier\nStep Number: 9\nVerifier step 2", agents)
    assert (p.agent, p.step) == ("Verifier", 9)
    assert parse_all_at_once("Verifier did it").agent is None


def test_parse_all_at_once_takes_the_whole_agent_name_when_it_is_known():
    agents = ["Web", "WebSurfer", "Orchestrator"]
    assert parse_all_at_once("Agent Name: Web Surfer\nStep Number: 3", agents).agent == "WebSurfer"
    assert parse_all_at_once("Agent Name: Web\nStep Number: 3", agents).agent == "Web"
    assert parse_all_at_once("Agent Name: **WebSurfer**", agents).agent == "WebSurfer"
    strict = parse_all_at_once("Agent Name: Web Surfer", agents, strict=True)
    assert strict.agent == "Web"  # upstream regex, unchanged


def test_parse_all_at_once_strict_keeps_upstream_regexes_only():
    loose = "Agent Verifier:\nStep 4:\nReason"
    assert parse_all_at_once(loose, ["Verifier"]).step == 4
    p = parse_all_at_once(loose, ["Verifier"], strict=True)
    assert (p.agent, p.step) == (None, None)
    p = parse_all_at_once("Agent Name: Verifier\nStep Number: 2", strict=True)
    assert (p.agent, p.step) == ("Verifier", 2)


def test_all_at_once_prompt_and_ground_truth_toggle():
    fake = FakeLLM(["Agent Name: Coder\nStep Number: 5\nReason for Mistake: wrong sum"])
    p = all_at_once(make_trace(), LLM(fake))
    assert (p.agent, p.step) == ("Coder", 5)
    prompt = fake.calls[0][1]["content"]
    assert "The problem is:  Add 2+2" in prompt
    assert "The Answer for the problem is: 4" in prompt
    assert "Coder: msg 5" in prompt
    all_at_once(make_trace(), LLM(fake), with_ground_truth=False)
    assert "The Answer for the problem is" not in fake.calls[1][1]["content"]


def test_all_at_once_on_an_empty_trace_makes_no_call():
    fake = FakeLLM(["Agent Name: Coder\nStep Number: 0"])
    p = all_at_once(make_trace(0), LLM(fake))
    assert (p.agent, p.step) == (None, None) and fake.calls == []


def test_step_by_step_stops_at_first_yes():
    fake = FakeLLM(["1. No.\n2. Reason: fine"] * 3 + ["1. Yes.\n2. Reason: bad sum"])
    p = step_by_step(make_trace(), LLM(fake))
    assert (p.agent, p.step, p.reason) == ("Coder", 3, "bad sum")
    assert len(fake.calls) == 4
    assert "Step 3 - Coder: msg 3" in fake.calls[3][1]["content"]


def test_step_by_step_no_error_found():
    p = step_by_step(make_trace(), LLM(FakeLLM(["1. No."])))
    assert p.step is None and p.agent is None


def test_binary_search_follows_halves():
    # 0..7 -> lower (4..7) -> upper (4..5) -> lower (5)
    fake = FakeLLM(["lower half", "upper half", "lower half"])
    p = binary_search(make_trace(), LLM(fake))
    assert (p.agent, p.step) == ("Coder", 5)
    assert len(fake.calls) == 3
    assert "from step 0 to step 7" in fake.calls[0][1]["content"]
    assert "upper half (from step 4 to step 5)" in fake.calls[1][1]["content"]


def test_binary_search_ambiguous_is_seeded():
    runs = [binary_search(make_trace(), LLM(FakeLLM(["maybe"])), seed=3).step for _ in range(2)]
    assert runs[0] == runs[1] and 0 <= runs[0] < 8


def test_predictions_say_when_the_answer_could_not_be_read():
    t = make_trace()
    assert all_at_once(t, LLM(FakeLLM(["Agent Name: Coder\nStep Number: 5"]))).parsed
    assert not all_at_once(t, LLM(FakeLLM(["I cannot tell."]))).parsed
    assert step_by_step(t, LLM(FakeLLM(["1. No.", "1. Yes. Reason: x"]))).parsed
    assert not step_by_step(t, LLM(FakeLLM(["Yes, it is wrong."]))).parsed
    assert binary_search(t, LLM(FakeLLM(["upper half"]))).parsed
    assert not binary_search(t, LLM(FakeLLM(["upper half", "unsure"]))).parsed


def test_position_prior_learns_the_median_relative_position_per_source():
    def trace(source, n, gold):
        steps = [Step(i, f"A{i}", "x") for i in range(n)]
        return Trace("t", source, "task", steps, [Label(f"A{gold}", gold)])

    dev = [trace("s", 11, 2), trace("s", 5, 1), trace("s", 3, 2), trace("u", 3, 2)]
    priors = learn_position_priors(dev)
    assert priors == {"s": 0.25, "u": 1.0, "*": 0.625}
    p = position_prior(trace("s", 9, 0), priors)
    assert (p.agent, p.step) == ("A2", 2)
    assert position_prior(trace("unseen", 9, 0), priors).step == 5  # pooled
    assert position_prior(trace("s", 0, 0), priors).step is None
