"""Grounding check: every number in the agent's final answer must appear in some tool output.

LLMs invent plausible figures. This is a cheap, deterministic guard: extract the numbers from the answer and
verify each is present (allowing rounding, and sign flips like "gap -0.38%" vs "gapped down 0.38%") in the
evidence the tools returned. Small whole numbers (<= 20: "top 3", "5 days") are allowed. Dates/times and
tickers with digits are ignored.
"""
from __future__ import annotations

import re
from typing import Iterable, List

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}(?::\d{2})?")
_NUM = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d[\d,]*(?:\.\d+)?(?![\d.,]*[A-Za-z]{2,})")
SMALL_INT_MAX = 20


def extract_numbers(text: str, strip_dates: bool = True) -> List[str]:
    if strip_dates:
        text = _DATE.sub(" ", text)
    return [m.group(0).replace(",", "").lstrip("+") for m in _NUM.finditer(text)]


def _decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def ungrounded_numbers(answer: str, evidence: Iterable[str]) -> List[str]:
    """Numbers in `answer` that no evidence text supports (unique, in order of appearance)."""
    have = {d: set() for d in range(0, 6)}
    for text in evidence:
        for s in extract_numbers(str(text), strip_dates=False):
            try:
                v = abs(float(s))
            except ValueError:
                continue
            for d in have:
                have[d].add(round(v, d))
    bad, seen = [], set()
    for s in extract_numbers(answer):
        if s in seen:
            continue
        seen.add(s)
        try:
            v = abs(float(s))
        except ValueError:
            continue
        if v == int(v) and v <= SMALL_INT_MAX and "." not in s:
            continue
        d = min(_decimals(s), 5)
        if round(v, d) in have[d]:
            continue
        bad.append(s)
    return bad
