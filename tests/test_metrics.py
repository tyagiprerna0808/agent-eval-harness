from agenteval import metrics
from agenteval.trajectory import Step, Trajectory


def _traj(steps, answer="done"):
    return Trajectory("goal", steps, answer)


def test_tool_success_counts_errors():
    traj = _traj([Step("a"), Step("b", error=True)])
    assert metrics.tool_success(traj) == 0.5


def test_non_redundancy_penalizes_repeats():
    traj = _traj([Step("search", {"q": "x"}), Step("search", {"q": "x"})])
    assert metrics.non_redundancy(traj) == 0.5  # one duplicate of two


def test_tool_validity_against_allowed():
    traj = _traj([Step("search"), Step("rm_rf")])
    assert metrics.tool_validity(traj, {"search"}) == 0.5


def test_efficiency_decays_with_extra_steps():
    assert metrics.efficiency(_traj([Step("a"), Step("b")]), optimal_steps=2) == 1.0
    assert metrics.efficiency(_traj([Step("a")] * 4), optimal_steps=2) == 0.5


def test_empty_trajectory_is_neutral():
    empty = _traj([])
    assert metrics.tool_success(empty) == 1.0
    assert metrics.non_redundancy(empty) == 1.0
