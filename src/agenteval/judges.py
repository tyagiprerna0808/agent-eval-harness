"""Answer judges: decide whether the final answer actually satisfied the goal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from agenteval.llm import LLM


@runtime_checkable
class AnswerJudge(Protocol):
    def score(self, goal: str, answer: str, expected: str | None) -> float: ...


class ContainsJudge:
    def score(self, goal: str, answer: str, expected: str | None) -> float:
        if not expected:
            return 0.0
        return 1.0 if expected.lower() in answer.lower() else 0.0


class ExactJudge:
    def score(self, goal: str, answer: str, expected: str | None) -> float:
        return 1.0 if expected is not None and answer.strip() == expected.strip() else 0.0


@dataclass
class LLMJudge:
    """Use an LLM as a grader for open-ended answers where string matching is too brittle."""

    llm: LLM

    def score(self, goal: str, answer: str, expected: str | None) -> float:
        system = 'Grade whether the answer satisfies the goal. Reply with only "yes" or "no".'
        prompt = f"GOAL: {goal}\nEXPECTED: {expected or 'n/a'}\nANSWER: {answer}"
        verdict = self.llm.complete([{"role": "user", "content": prompt}], system=system)
        return 1.0 if "yes" in verdict.strip().lower() else 0.0
