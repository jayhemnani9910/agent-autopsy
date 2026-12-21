import json

import pytest

from agent_autopsy.llm import LLM, FakeLLM
from agent_autopsy.methods.autopsy import (
    autopsy,
    cf_candidates,
    counterfactual,
    find_symptoms,
    rank_origins,
    render,
    rule_flags,
)
from agent_autopsy.schema import Label, Step, Trace

STEPS = [
    ("Orchestrator", "Find the height of the Blue Tower and report it."),
    ("WebSurfer", "Searched https://towers.example/blue: the Blue Tower is 412 m tall."),
    ("Analyst", "Converting: 412 m is 1,352 ft. Rounding gives 1350 ft."),
    ("Coder", "Traceback (most recent call last): ValueError"),
    ("Orchestrator", "Final answer: 1350 ft, per https://towers.example/blue"),
]


def make_trace():
    steps = [Step(i, a, c) for i, (a, c) in enumerate(STEPS)]
    return Trace(
        "t",
        "test",
        "How tall is the Blue Tower in feet?",
        steps,
        [Label("WebSurfer", 1)],
        ground_truth="1150 ft",
    )


def replies(table):
    """FakeLLM reply chosen by the first key found in the last user message."""

    def reply(messages):
        text = messages[-1]["content"]
        for key, out in table:
            if key in text:
                return out
        raise AssertionError("unexpected prompt: " + text[-300:])

    return reply


SCRIPT = [
    ("List up to 3 steps", "STEP 4: final answer 1350 ft is wrong\nSTEP 3: crash"),
    ("Step 4 shows a problem", "ORIGIN: 1\nWHY: the height 412 m is wrong"),
    ("Step 3 shows a problem", "ORIGIN: 3\nWHY: crash is local"),
    ("Consider step 1 ", "CORRECT VERSION: 350 m\nWOULD SUCCEED: yes\nCONFIDENCE: 90"),
    ("Consider step 3 ", "CORRECT VERSION: no crash\nWOULD SUCCEED: no\nCONFIDENCE: 80"),
    ("Consider step 4 ", "CORRECT VERSION: same\nWOULD SUCCEED: no\nCONFIDENCE: 70"),
    ("The root cause is step", "CATEGORY: Misread source\nCAUSE: wrong height\nREPAIR: re-read"),
]


def run(variant, script=SCRIPT, **kw):
    fake = FakeLLM(replies(script))
    return autopsy(make_trace(), LLM(fake), variant, **kw), fake


def test_render_clips_long_steps_evenly_to_the_budget():
    steps = [Step(0, "a", "x" * 5000), Step(1, "b", "short")]
    out = render(steps, budget=1200)
    assert out.startswith("[0] a: ") and "[1] b: short" in out
    assert "chars omitted" in out and len(out) < 1500
    assert render(steps[1:]) == "[1] b: short"


def test_rule_flags_find_errors_and_repeats():
    t = make_trace()
    assert rule_flags(t) == [3]
    t.steps.append(Step(5, "Orchestrator", t.steps[4].content))
    assert rule_flags(t) == [3, 5]


def test_symptoms_parse_dedupe_and_fall_back_to_last_step():
    t = make_trace()
    out = find_symptoms(t, LLM(FakeLLM(["STEP 4: wrong\nSTEP [4]: again\nSTEP 99: bad"])), True)
    assert out == [(4, "wrong")]
    assert find_symptoms(t, LLM(FakeLLM(["no idea"])), True) == [(4, "final step of a failed run")]


def test_symptoms_keep_the_earliest_when_the_model_lists_too_many():
    reply = "STEP 4: d\nSTEP 0: a\nSTEP 2: c\nSTEP 1: b"
    out = find_symptoms(make_trace(), LLM(FakeLLM([reply])), True)
    assert [k for k, _ in out] == [0, 1, 2]


def test_autopsy_marks_a_fallback_to_the_last_step_as_unparsed():
    assert run("B", [("List up to 3 steps", "no idea"), *SCRIPT[1:]])[0].parsed is False
    assert run("B")[0].parsed is True


def test_symptom_prompt_shows_answer_and_rule_flags_only_when_asked():
    t = make_trace()
    fake = FakeLLM(["STEP 4: x"])
    find_symptoms(t, LLM(fake), True)
    assert "correct answer is: 1150 ft" in fake.calls[0][-1]["content"]
    assert "flagged steps 3" in fake.calls[0][-1]["content"]
    fake = FakeLLM(["STEP 4: x"])
    find_symptoms(t, LLM(fake), False)
    assert "1150" not in fake.calls[0][-1]["content"]


def test_rank_origins_votes_then_earliest_then_chain_steps():
    assert rank_origins([[4, 2, 1], [3], [5, 1]]) == [1, 3, 2, 4, 5]


def test_counterfactual_parses_yes_no_and_defaults():
    t = make_trace()
    score = lambda reply: counterfactual(t, LLM(FakeLLM([reply])), 1, True)  # noqa: E731
    assert score("WOULD SUCCEED: yes\nCONFIDENCE: 90") == pytest.approx(0.9)
    assert score("WOULD SUCCEED: **No**\nCONFIDENCE: 80") == pytest.approx(0.2)
    assert score("WOULD SUCCEED: no") == 0.5
    assert score("unclear") == 0.5


def test_variant_a_traces_back_and_checks_counterfactuals():
    p, fake = run("A", categories=["Misread source", "Other"])
    stages = json.loads(p.raw)
    assert stages["symptoms"] == [[3, "crash"], [4, "final answer 1350 ft is wrong"]]
    assert stages["chains"] == [[3], [4, 1]]  # one hop
    assert stages["ranked"] == [1, 3, 4]
    assert list(stages["counterfactual"]) == ["1", "3", "4"]
    assert (p.step, p.agent) == (1, "WebSurfer")
    assert p.categories == ["Misread source"] and "REPAIR" in p.reason
    # provenance showed step 4 the step that first introduced its URL
    prompt4 = next(c[-1]["content"] for c in fake.calls if "Step 4 shows" in c[-1]["content"])
    assert "[1] WebSurfer (first introduced: https://towers.example/blue" in prompt4


def test_variant_b_blames_the_earliest_symptom_and_explains_it():
    p, fake = run("B", categories=["Misread source", "Other"])
    assert p.step == 3 and len(fake.calls) == 2
    assert "The root cause is step 3" in fake.calls[1][-1]["content"]
    assert p.categories == ["Misread source"] and "REPAIR" in p.reason


def test_explanation_never_changes_the_step_b_picks():
    # same symptoms, explanations that name other steps or fail to parse
    for reply in ["CATEGORY: Other\nCAUSE: step 1 did it\nREPAIR: fix step 1", "", "STEP 0"]:
        script = [("The root cause is step", reply), *SCRIPT]
        p, _ = run("B", script)
        assert (p.step, p.agent) == (3, "Coder")


def test_variant_c_takes_the_top_origin_without_counterfactuals():
    p, fake = run("C")
    assert p.step == 1
    assert not any("Consider step" in c[-1]["content"] for c in fake.calls)


def test_variant_d_shows_all_earlier_steps_instead_of_provenance():
    p, fake = run("D")
    prompt4 = next(c[-1]["content"] for c in fake.calls if "Step 4 shows" in c[-1]["content"])
    assert "first introduced" not in prompt4
    assert "[0] Orchestrator: Find the height" in prompt4
    assert p.step == 1


def test_ablations_reuse_variant_a_prompts_from_the_cache(tmp_path):
    fake = FakeLLM(replies(SCRIPT))
    llm = LLM(fake, cache_dir=tmp_path)
    autopsy(make_trace(), llm, "A")
    n = len(fake.calls)
    autopsy(make_trace(), llm, "C")
    assert len(fake.calls) == n  # C is a subset of A's calls
    autopsy(make_trace(), llm, "B")
    assert len(fake.calls) == n + 1  # only B's own explanation is new


def test_origin_outside_the_candidates_is_ignored():
    script = [("Step 4 shows", "ORIGIN: 0\nWHY: ?"), *SCRIPT]
    p, _ = run("C", script)
    # step 0 shares no facts with step 4 and is not the step right before, so it is refused
    assert json.loads(p.raw)["chains"] == [[3], [4]]
    assert p.step == 3


def test_unknown_variant_and_empty_trace():
    with pytest.raises(ValueError):
        autopsy(make_trace(), LLM(FakeLLM()), "Z")
    empty = Trace("e", "test", "", [], [])
    assert autopsy(empty, LLM(FakeLLM())).step is None


def test_earliest_symptom_is_always_a_counterfactual_candidate():
    assert cf_candidates([1, 2, 5, 7], 7) == [1, 2, 7]
    assert cf_candidates([1, 7, 5], 7) == [1, 7, 5]
    assert cf_candidates([7], 7) == [7]
