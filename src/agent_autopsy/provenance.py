"""Cheap, deterministic provenance: which earlier step first introduced each fact a step uses.

A fact is a URL, a file path, a number, a quoted string or a multi-word capitalized name.
Matching is on normalized text (lowercase, thousands separators dropped), so it finds exact
reuse only; paraphrases are left to the LLM.
"""

from __future__ import annotations

import re
from collections import Counter

from agent_autopsy.schema import Step

_URL = re.compile(r"https?://[^\s\"'<>()\[\]{}]+")
_PATH = re.compile(
    r"(?<![\w/])(?:~|\.{1,2})?/?(?:[\w.-]+/)+[\w.-]+\.\w{1,5}\b|\b[\w-]+\.(?:py|json|csv|txt|xlsx?|pdf|md|ya?ml|sh|html?|png|jpe?g)\b"
)
_NUMBER = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?")
_QUOTED = re.compile(r"[\"“']([^\"”'\n]{3,60})[\"”']")
_NAME = re.compile(r"\b[A-Z][\w'-]*(?:\s+(?:of|the|de|and|&)?\s*[A-Z][\w'-]*)+")

# words that start sentences or headers; a "name" made only of these is not a fact
_COMMON = set(
    "The This That These Here We I It Let Step Task Plan Final Answer Code Output Error Note "
    "Please Next Now Then If To In For Based Facts Thought Observation Action Result".split()
)


def extract_facts(text: str) -> set[str]:
    """Normalized facts mentioned in `text`."""
    facts: set[str] = set()
    for m in _URL.finditer(text):
        facts.add("url:" + m.group().rstrip(".,;:!?").lower())
    for m in _PATH.finditer(text):
        if not m.group().lower().startswith(("http", "www.")):
            facts.add("path:" + m.group().lower())
    for m in _NUMBER.finditer(_URL.sub(" ", text)):
        n = m.group().replace(",", "")
        digits = n.lstrip("-").replace(".", "")
        if len(digits) >= 2 and digits.strip("0"):  # single digits and zeros are everywhere
            facts.add("num:" + n)
    for m in _QUOTED.finditer(text):
        facts.add("quote:" + " ".join(m.group(1).lower().split()))
    for m in _NAME.finditer(text):
        words = m.group().split()
        while words and words[0] in _COMMON:
            words.pop(0)
        if len([w for w in words if w[0].isupper()]) >= 2:
            facts.add("name:" + " ".join(w.lower() for w in words))
    return facts


def _contains(text_norm: str, fact: str) -> bool:
    kind, value = fact.split(":", 1)
    if kind == "num":
        return re.search(rf"(?<![\w.]){re.escape(value)}(?![\w]|\.\d)", text_norm) is not None
    return value in text_norm


def _norm(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return " ".join(text.lower().split())


def introducers(steps: list[Step], k: int, task: str = "") -> dict[int, list[str]]:
    """Earlier steps that first introduced the facts step `k` uses: {step: [facts]}.

    Facts already in the task are given, not introduced, so they are skipped, as are facts
    that first appear in step k itself.
    """
    task_norm = _norm(task)
    norms = [_norm(s.content) for s in steps[:k]]
    out: dict[int, list[str]] = {}
    for fact in sorted(extract_facts(steps[k].content)):
        if task_norm and _contains(task_norm, fact):
            continue
        first = next((j for j, t in enumerate(norms) if _contains(t, fact)), None)
        if first is not None:
            out.setdefault(first, []).append(fact)
    return out


def ranked_parents(steps: list[Step], k: int, task: str = "", limit: int = 6) -> list[int]:
    """Introducing steps, most facts first, then latest first (closest to k)."""
    counts = Counter({j: len(f) for j, f in introducers(steps, k, task).items()})
    return [j for j, _ in sorted(counts.items(), key=lambda x: (-x[1], -x[0]))][:limit]
