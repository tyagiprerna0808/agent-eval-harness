"""The data an evaluator needs: the goal, the ordered tool steps, and the final answer."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Step:
    tool: str
    args: dict = field(default_factory=dict)
    observation: str = ""
    error: bool = False


@dataclass(frozen=True)
class Trajectory:
    goal: str
    steps: list[Step]
    answer: str
