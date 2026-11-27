"""Regression tests for distinct parent quotas, energy-window expansion and bounded dynamic filtering."""
import signal
import types
import contextlib

import pandas as pd
import pytest

from multistate_design._genetic_code import geneticAlgorithm

pytestmark = pytest.mark.stubbed


@contextlib.contextmanager
def bounded(seconds=8.0):
    def _fire(_s, _f):
        raise TimeoutError(f"exceeded the {seconds}s bound")
    old = signal.signal(signal.SIGALRM, _fire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


class FakeSequence:
    def __init__(self, label):
        self.label = label
        self.index = label
        self.parent = False
        self.child = True
        self.active = True


def make_ga(per_state, population_size=4, positive=(1,), negative=()):
    """per_state: {state: {label: total_score}} -> a ranked multi-state fixture."""
    labels = sorted({l for s in per_state.values() for l in s})
    seqs = {l: FakeSequence(l) for l in labels}
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    ga.msd = types.SimpleNamespace(
        positive_states=list(positive), negative_states=list(negative),
        active_chains=["A"], sequences={"A": seqs},
        getSequencesPool=lambda *a, **k: {})
    ga.netsolp_label = "Solubility"
    ga.population_size = population_size
    ga.countrng = 0

    class RNG:
        def random(self):
            return 0.0
    ga.rng = RNG()

    idx, rows = [], []
    for state in sorted(per_state):
        for label in sorted(per_state[state]):
            idx.append((0, label, state))
            rows.append({"total_score": per_state[state][label]})
    frame = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(
        idx, names=["Iteration", "Sequence", "State"])).sort_index()
    ga.readIterationScores = lambda iterations: frame.copy()
    return ga, seqs


OBJ1 = [("total_score", 1)]
OBJ2 = [("total_score", 1), ("total_score", 2)]


# --- Crowding ------------------------------------------------------------------

def test_crowding_counts_distinct_labels_not_rows_per_state():
    """Count each sequence once when its score records span two structural states."""
    per_state = {1: {"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0},
                 2: {"A": 5.0, "B": 5.0, "C": 5.0, "D": 5.0}}
    ga, seqs = make_ga(per_state, population_size=4, positive=(1, 2))
    with bounded():
        ga.selectParentsByNonDominatedRank(1, OBJ2, percentage=50.0,
                                           bias_type="crowding")
    parents = sorted(k for k, v in seqs.items() if v.parent)
    assert len(parents) == 2, f"expected 2 distinct parents, got {parents}"
    assert len(set(parents)) == len(parents)


def test_crowding_rejects_an_infeasible_quota():
    ga, _ = make_ga({1: {"A": 1.0}}, population_size=4)
    with bounded():
        with pytest.raises(ValueError, match="cannot select 2 distinct parents"):
            ga.selectParentsByNonDominatedRank(1, OBJ1, percentage=50.0,
                                               bias_type="crowding")


# --- max_energy over a wide spread --------------------------------------------

def test_max_energy_handles_a_spread_far_wider_than_the_pass_budget():
    """Advance the energy window to the next eligible score boundary when a pass makes no progress."""
    per_state = {1: {"A": 0.0, "B": 5000.0, "C": 10000.0, "D": 20000.0}}
    ga, seqs = make_ga(per_state, population_size=4)
    with bounded():
        ga.selectParentsByNonDominatedRank(1, OBJ1, percentage=100.0,
                                           bias_type="max_energy")
    assert sorted(k for k, v in seqs.items() if v.parent) == ["A", "B", "C", "D"]


def test_max_energy_still_returns_the_best_two_on_a_narrow_spread():
    """Legacy equivalence on the ordinary case."""
    per_state = {1: {"A": 0.0, "B": 1.0, "C": 50.0, "D": 60.0}}
    ga, seqs = make_ga(per_state, population_size=4)
    with bounded():
        ga.selectParentsByNonDominatedRank(1, OBJ1, percentage=50.0,
                                           bias_type="max_energy")
    assert sorted(k for k, v in seqs.items() if v.parent) == ["A", "B"]


# --- Dynamic filters -----------------------------------------------------------

def test_dynamic_filters_reject_an_unreachable_row_target():
    """Reject a target requiring more score records than are available."""
    per_state = {1: {"A": 1.0, "B": 2.0}}
    ga, _ = make_ga(per_state, population_size=4)
    with bounded():
        with pytest.raises(ValueError, match="cannot reach the target"):
            ga.selectParentsByNonDominatedRank(
                1, OBJ1, percentage=50.0, bias_type="max_energy",
                filters=[("total_score", 0.0)], dynamic_filters=True)


def test_dynamic_filters_converge_when_the_target_is_reachable():
    """A reachable target still converges, and the result is usable."""
    per_state = {1: {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "E": 5.0, "F": 6.0}}
    ga, seqs = make_ga(per_state, population_size=4)
    with bounded():
        ga.selectParentsByNonDominatedRank(
            1, OBJ1, percentage=50.0, bias_type="max_energy",
            filters=[("total_score", 3.5)], dynamic_filters=True)
    assert len([k for k, v in seqs.items() if v.parent]) == 2


def test_filters_without_dynamic_relaxation_apply_once():
    """The static filter is applied once and the surviving sequences are ranked."""
    per_state = {1: {"A": 1.0, "B": 2.0, "C": 9.0, "D": 10.0}}
    ga, seqs = make_ga(per_state, population_size=4)
    with bounded():
        ga.selectParentsByNonDominatedRank(
            1, OBJ1, percentage=50.0, bias_type="max_energy",
            filters=[("total_score", 5.0)])
    assert sorted(k for k, v in seqs.items() if v.parent) == ["A", "B"]
