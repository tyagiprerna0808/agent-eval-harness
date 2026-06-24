"""Run an agent over a suite of cases and score each trajectory on a weighted blend of metrics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from agenteval import metrics
from agenteval.judges import AnswerJudge
from agenteval.trajectory import Trajectory

# Goal completion dominates; the path metrics shape ties and surface inefficiency.
_WEIGHTS = {
    "goal": 0.5, "success": 0.2, "efficiency": 0.15, "validity": 0.1, "non_redundancy": 0.05,
}


@dataclass(frozen=True)
class Case:
    goal: str
    expected: str | None = None
    optimal_steps: int = 3
    allowed_tools: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class Scored:
    case: Case
    trajectory: Trajectory
    breakdown: dict[str, float]
    score: float


@dataclass(frozen=True)
class Report:
    scored: list[Scored]

    @property
    def mean_score(self) -> float:
        return sum(s.score for s in self.scored) / len(self.scored) if self.scored else 0.0


@dataclass
class EvalHarness:
    judge: AnswerJudge

    def score_one(self, case: Case, traj: Trajectory) -> Scored:
        allowed = case.allowed_tools or {s.tool for s in traj.steps}
        breakdown = {
            "goal": self.judge.score(case.goal, traj.answer, case.expected),
            "success": metrics.tool_success(traj),
            "efficiency": metrics.efficiency(traj, case.optimal_steps),
            "validity": metrics.tool_validity(traj, allowed),
            "non_redundancy": metrics.non_redundancy(traj),
        }
        score = sum(_WEIGHTS[k] * v for k, v in breakdown.items())
        return Scored(case, traj, breakdown, score)

    def run(self, cases: list[Case], agent: Callable[[str], Trajectory]) -> Report:
        return Report([self.score_one(c, agent(c.goal)) for c in cases])
