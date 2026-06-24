# agent-eval-harness

Most agent evals grade the final answer and stop there. This one grades the **trajectory** — the
sequence of tool calls the agent made to get there. Two agents can return the same answer while one
took 2 clean steps and the other took 9 with three duplicates and a crash. That difference is what
predicts production cost and reliability, and it's what this harness measures.

## Why it matters

"Did it get the right answer" hides regressions. An agent that starts looping, re-calling the same
tool, or reaching for tools it shouldn't will pass an answer-only eval right up until it doesn't.
Trajectory metrics make those failure modes a number you can gate a CI run on.

## What it scores

| Metric | Measures | Range |
|---|---|---|
| `goal` | Did the answer satisfy the goal (pluggable judge) | 0–1 |
| `success` | Share of tool calls that didn't error | 0–1 |
| `efficiency` | Steps used vs. optimal | 0–1 |
| `validity` | Calls that used an allowed tool | 0–1 |
| `non_redundancy` | Absence of repeated identical calls | 0–1 |

Composite score is a weighted blend (goal-completion dominates; path metrics break ties and surface
waste). Judges are swappable: `ContainsJudge`, `ExactJudge`, or `LLMJudge` for open-ended answers.

## Quickstart

```bash
uv sync --extra dev
uv run agenteval trajectories.jsonl     # score recorded runs
```

```python
from agenteval import EvalHarness, Case, ContainsJudge, Trajectory, Step

harness = EvalHarness(ContainsJudge())
case = Case("compute 6*7", expected="42", optimal_steps=1, allowed_tools={"calc"})
traj = Trajectory("compute 6*7", [Step("calc", {"e": "6*7"}, "42")], "the answer is 42")
print(harness.score_one(case, traj).score)
```

Record a `Trajectory` from any agent (including the sibling [hierarchical-agent](https://github.com/tyagiprerna0808/hierarchical-agent)) and feed it in — the harness is framework-agnostic.

## Develop

```bash
uv run pytest      # pure-logic metrics + a fake agent - deterministic, no network
uv run ruff check .
```

MIT licensed.
