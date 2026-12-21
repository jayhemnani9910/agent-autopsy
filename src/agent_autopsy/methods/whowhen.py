"""The three LLM baselines from Who&When (arXiv 2505.00212).

Ported from github.com/mingyin1/Agents_Failure_Attribution at commit
b2bae5c5b06d681d04ea5e9b63b7a30525c04925, file Automated_FA/Lib/utils.py (prompts) and
Automated_FA/evaluate.py (answer parsing). Prompts are copied verbatim, quirks included
(e.g. the literal "{idx}" in the step-by-step prompt, which upstream forgot to format).
`with_ground_truth=False` drops the "The Answer for the problem is" line, the paper's
other setting.
"""

from __future__ import annotations

import random
import re

from agent_autopsy.llm import LLM
from agent_autopsy.methods import Prediction
from agent_autopsy.schema import Step, Trace, norm_agent

MAX_TOKENS = 1024


def _speaker(step: Step) -> str:
    return step.speaker or step.agent


def _answer_line(trace: Trace, with_ground_truth: bool) -> str:
    return f"The Answer for the problem is: {trace.ground_truth}\n" if with_ground_truth else ""


# --- All-at-Once ---


def all_at_once(
    trace: Trace, llm: LLM, with_ground_truth: bool = True, strict: bool = False
) -> Prediction:
    if not trace.steps:
        return Prediction(agent=None, step=None, raw="empty trace")
    chat_content = "\n".join(f"{_speaker(s)}: {s.content}" for s in trace.steps)
    prompt = (
        "You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a real world problem. "
        f"The problem is:  {trace.task}\n"
        + _answer_line(trace, with_ground_truth)
        + "Identify which agent made an error, at which step, and explain the reason for the error. "
        "Here's the conversation:\n\n"
        + chat_content
        + "\n\nBased on this conversation, please predict the following:\n"
        "1. The name of the agent who made a mistake that should be directly responsible for the wrong solution to the real world problem. If there are no agents that make obvious mistakes, decide one single agent in your mind. Directly output the name of the Expert.\n"
        "2. In which step the mistake agent first made mistake. For example, in a conversation structured as follows: "
        """
            {
                "agent a": "xx",
                "agent b": "xxxx",
                "agent c": "xxxxx",
                "agent a": "xxxxxxx"
            },
            """
        "each entry represents a 'step' where an agent provides input. The 'x' symbolizes the speech of each agent. If the mistake is in agent c's speech, the step number is 2. If the second speech by 'agent a' contains the mistake, the step number is 3, and so on. Please determine the step number where the first mistake occurred.\n"
        "3. The reason for your prediction."
        "Please answer in the format: Agent Name: (Your prediction)\n Step Number: (Your prediction)\n Reason for Mistake: \n"
    )
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant skilled in analyzing conversations.",
        },
        {"role": "user", "content": prompt},
    ]
    agents = [] if strict else trace.agents
    return parse_all_at_once(llm(messages, MAX_TOKENS), agents=agents, strict=strict)


def parse_all_at_once(text: str, agents: list[str] = (), strict: bool = False) -> Prediction:
    """Same regexes as upstream evaluate.py; if one misses, a lenient fallback.

    `strict` keeps upstream's regexes only, for rows set beside the paper's numbers.

    Small models often drop the exact labels ("Agent X / Step 1", bare names, markdown). The
    fallback strips markdown, takes the first mention of a known agent, and the first number
    after "step" (or a number alone on one of the first lines). Upstream-format answers parse
    exactly as before.
    """
    agent = re.search(r"Agent Name:\s*([\w_]+)", text, re.IGNORECASE)
    step = re.search(r"Step Number:\s*(\d+)", text, re.IGNORECASE)
    reason = re.search(r"Reason for Mistake:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
    agent_name = agent.group(1) if agent else None
    if agent and agents and not strict:
        # The whole labelled name, if it is a known agent: "Web Surfer" is WebSurfer, not Web.
        line = re.search(r"Agent Name:\s*(.*)", text, re.IGNORECASE).group(1)
        whole = [a for a in agents if norm_agent(a) == norm_agent(re.sub(r"[*`]", "", line))]
        agent_name = whole[0] if whole else agent_name
    step_no = int(step.group(1)) if step else None
    head = re.sub(r"[*`#]", "", text)[:600]
    if agent_name is None and agents and not strict:
        hits = [
            (m.start(), a)
            for a in agents
            if (m := re.search(rf"(?<!\w){re.escape(a)}(?!\w)", head))
        ]
        agent_name = min(hits)[1] if hits else None
    if step_no is None and not strict:
        m = re.search(r"\bstep(?: number)?\s*[:#]?\s*(\d+)", head, re.IGNORECASE) or re.search(
            r"^\W*[\w ]*?:?\s*(\d+)\s*$", "\n".join(head.splitlines()[:3]), re.MULTILINE
        )
        step_no = int(m.group(1)) if m else None
    return Prediction(
        agent=agent_name,
        step=step_no,
        reason=reason.group(1).strip() if reason else "",
        raw=text,
        parsed=step_no is not None,
    )


# --- Step-by-Step ---


def step_by_step(trace: Trace, llm: LLM, with_ground_truth: bool = True) -> Prediction:
    """Ask about each step in turn; blame the first one judged an error. None if none is."""
    history = ""
    raw = []
    parsed = True  # every answer started "1. Yes" or "1. No"
    for s in trace.steps:
        history += f"Step {s.index} - {_speaker(s)}: {s.content}\n"
        prompt = (
            f"You are an AI assistant tasked with evaluating the correctness of each step in an ongoing multi-agent conversation aimed at solving a real-world problem. The problem being addressed is: {trace.task}. "
            + _answer_line(trace, with_ground_truth)
            + f"Here is the conversation history up to the current step:\n{history}\n"
            f"The most recent step ({s.index}) was by '{_speaker(s)}'.\n"
            "Your task is to determine whether this most recent agent's action (Step {idx}) contains an error that could hinder the problem-solving process or lead to an incorrect solution. "
            "Please respond with 'Yes' or 'No' and provide a clear explanation for your judgment. "
            "Note: Please avoid being overly critical in your evaluation. Focus on errors that clearly derail the process."
            "Respond ONLY in the format: 1. Yes/No.\n2. Reason: [Your explanation here]"
        )
        messages = [
            {"role": "system", "content": "You are a precise step-by-step conversation evaluator."},
            {"role": "user", "content": prompt},
        ]
        answer = llm(messages, MAX_TOKENS).strip()
        raw.append(answer)
        parsed = parsed and answer.lower().startswith(("1. yes", "1. no"))
        if answer.lower().startswith("1. yes"):
            return Prediction(
                agent=s.agent,
                step=s.index,
                reason=answer.split("Reason:", 1)[-1].strip(),
                raw="\n---\n".join(raw),
                parsed=parsed,
            )
    return Prediction(agent=None, step=None, raw="\n---\n".join(raw), parsed=parsed)


# --- Binary Search ---


def _binary_search_prompt(
    problem, answer_line, chat_segment_content, range_description, upper_half_desc, lower_half_desc
) -> str:
    return (
        "You are an AI assistant tasked with analyzing a segment of a multi-agent conversation. Multiple agents are collaborating to address a user query, with the goal of resolving the query through their collective dialogue.\n"
        "Your primary task is to identify the location of the most critical mistake within the provided segment. Determine which half of the segment contains the single step where this crucial error occurs, ultimately leading to the failure in resolving the user’s query.\n"
        f"The problem to address is as follows: {problem}\n"
        + answer_line
        + f"Review the following conversation segment {range_description}:\n\n{chat_segment_content}\n\n"
        f"Based on your analysis, predict whether the most critical error is more likely to be located in the upper half ({upper_half_desc}) or the lower half ({lower_half_desc}) of this segment.\n"
        "Please provide your prediction by responding with ONLY 'upper half' or 'lower half'. Remember, your answer should be based on identifying the mistake that directly contributes to the failure in resolving the user's query. If no single clear error is evident, consider the step you believe is most responsible for the failure, allowing for subjective judgment, and base your answer on that."
    )


def binary_search(
    trace: Trace, llm: LLM, with_ground_truth: bool = True, seed: int = 0
) -> Prediction:
    """Halve the range until one step is left. Ambiguous answers pick a half at random."""
    if not trace.steps:
        return Prediction(agent=None, step=None)
    rng = random.Random(f"{seed}:{trace.source}:{trace.id}")
    answer_line = _answer_line(trace, with_ground_truth)
    start, end = 0, len(trace.steps) - 1
    raw = []
    parsed = True  # every answer named a half
    while start < end:
        segment = trace.steps[start : end + 1]
        chat_content = "\n".join(f"{_speaker(s)}: {s.content}" for s in segment)
        mid = start + (end - start) // 2
        prompt = _binary_search_prompt(
            trace.task,
            answer_line,
            chat_content,
            f"from step {start} to step {end}",
            f"from step {start} to step {mid}",
            f"from step {mid + 1} to step {end}",
        )
        messages = [
            {
                "role": "system",
                "content": "You are an AI assistant specializing in localizing errors in conversation segments.",
            },
            {"role": "user", "content": prompt},
        ]
        result = llm(messages, MAX_TOKENS).lower()
        raw.append(result)
        if "upper half" in result:
            upper = True
        elif "lower half" in result:
            upper = False
        else:
            upper = rng.randint(0, 1) == 0
            parsed = False
        if upper:
            end = mid
        else:
            start = min(mid + 1, end)
    step = trace.steps[start]
    return Prediction(agent=step.agent, step=step.index, raw="\n---\n".join(raw), parsed=parsed)
