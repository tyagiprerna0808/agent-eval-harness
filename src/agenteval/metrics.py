"""Per-trajectory metrics. Each returns a value in [0, 1] where higher is better."""

from __future__ import annotations

import json

from agenteval.trajectory import Trajectory


def _key(step) -> str:
    return f"{step.tool}:{json.dumps(step.args, sort_keys=True)}"


def tool_success(traj: Trajectory) -> float:
    """Share of tool calls that did not error."""
    if not traj.steps:
        return 1.0
    return 1.0 - sum(s.error for s in traj.steps) / len(traj.steps)


def non_redundancy(traj: Trajectory) -> float:
    """Penalize repeating an identical (tool, args) call already made earlier."""
    if not traj.steps:
        return 1.0
    seen: set[str] = set()
    duplicates = 0
    for step in traj.steps:
        key = _key(step)
        duplicates += key in seen
        seen.add(key)
    return 1.0 - duplicates / len(traj.steps)


def tool_validity(traj: Trajectory, allowed: set[str]) -> float:
    """Share of calls that used a tool the agent was actually allowed to use."""
    if not traj.steps:
        return 1.0
    return sum(s.tool in allowed for s in traj.steps) / len(traj.steps)


def efficiency(traj: Trajectory, optimal_steps: int) -> float:
    """1.0 when the agent solved it in <= optimal steps; decays as it takes more."""
    if not traj.steps:
        return 1.0
    return min(1.0, optimal_steps / len(traj.steps))
