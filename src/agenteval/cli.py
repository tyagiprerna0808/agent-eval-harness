"""Score a JSONL file of recorded trajectories.

Each line: {"goal", "expected"?, "optimal_steps"?, "allowed_tools"?, "answer", "steps": [...]}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agenteval.harness import Case, EvalHarness
from agenteval.judges import ContainsJudge
from agenteval.trajectory import Step, Trajectory


def _load(path: Path) -> list[tuple[Case, Trajectory]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        case = Case(d["goal"], d.get("expected"), d.get("optimal_steps", 3),
                    set(d.get("allowed_tools", [])))
        steps = [Step(s["tool"], s.get("args", {}), s.get("observation", ""),
                      s.get("error", False)) for s in d.get("steps", [])]
        rows.append((case, Trajectory(d["goal"], steps, d.get("answer", ""))))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Score recorded agent trajectories.")
    ap.add_argument("jsonl", type=Path)
    args = ap.parse_args()

    harness = EvalHarness(ContainsJudge())
    scored = [harness.score_one(c, t) for c, t in _load(args.jsonl)]
    for s in scored:
        print(f"{s.score:.3f}  {s.case.goal[:50]}  {s.breakdown}")
    mean = sum(s.score for s in scored) / len(scored) if scored else 0.0
    print(f"\nmean_score={mean:.3f}  n={len(scored)}")


if __name__ == "__main__":
    main()
