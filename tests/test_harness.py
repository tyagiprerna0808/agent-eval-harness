from agenteval.harness import Case, EvalHarness
from agenteval.judges import ContainsJudge
from agenteval.trajectory import Step, Trajectory


def test_efficient_correct_trajectory_outscores_wasteful_one():
    harness = EvalHarness(ContainsJudge())
    case = Case("compute 6*7", expected="42", optimal_steps=1, allowed_tools={"calc"})

    good = Trajectory("compute 6*7", [Step("calc", {"e": "6*7"}, "42")], "the answer is 42")
    bad = Trajectory(
        "compute 6*7",
        [Step("calc", {"e": "6*7"}, "42"), Step("calc", {"e": "6*7"}, "42"),
         Step("rm_rf", error=True)],
        "the answer is 42",
    )

    sg = harness.score_one(case, good)
    sb = harness.score_one(case, bad)
    assert sg.score > sb.score          # same answer, but the path is cleaner
    assert sg.breakdown["goal"] == 1.0


def test_wrong_answer_tanks_the_score():
    harness = EvalHarness(ContainsJudge())
    case = Case("capital of France", expected="Paris", optimal_steps=1)
    traj = Trajectory("capital of France", [Step("lookup", {}, "Berlin")], "It is Berlin")
    assert harness.score_one(case, traj).breakdown["goal"] == 0.0


def test_report_mean():
    harness = EvalHarness(ContainsJudge())
    cases = [Case("g1", "a", 1, {"t"}), Case("g2", "b", 1, {"t"})]

    def agent(goal):
        return Trajectory(goal, [Step("t", {}, "")], "a" if goal == "g1" else "b")

    report = harness.run(cases, agent)
    assert 0.0 <= report.mean_score <= 1.0
    assert len(report.scored) == 2
