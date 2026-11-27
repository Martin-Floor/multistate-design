"""Regression tests for parent selection with bounded execution times.

A fixture frame supplies the score records; the package's ranking, bias and
selection functions operate on that frame.
"""
import contextlib
import signal
import types

import pandas as pd
import pytest

from multistate_design._genetic_code import geneticAlgorithm

pytestmark = pytest.mark.stubbed


@contextlib.contextmanager
def bounded(seconds=10.0):
    """Hard wall-clock bound on a call that may not terminate.

    pytest-timeout is not a dependency of this suite, so the bound is enforced here with
    SIGALRM rather than relying on a marker that is silently ignored when the plugin is
    absent. A loop that cannot meet its quota raises TimeoutError instead of hanging the
    run.
    """
    def _fire(_sig, _frm):
        raise TimeoutError(f"call exceeded the {seconds}s test bound")

    old = signal.signal(signal.SIGALRM, _fire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


class FakeSequence:
    def __init__(self, label, index):
        self.label = label
        self.index = index
        self.parent = False
        self.child = True
        self.active = True


def make_ga(scores, population_size=4, positive=(1,), rng_values=None):
    """scores: {sequence_label: total_score} for a single state-1 population."""
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    labels = list(scores)
    seqs = {lab: FakeSequence(lab, i) for i, lab in enumerate(labels)}
    ga.msd = types.SimpleNamespace(
        positive_states=list(positive), negative_states=[], active_chains=["A"],
        sequences={"A": seqs},
        getSequencesPool=lambda chain, active=None, child=None, parent=None: {})
    ga.netsolp_label = "Solubility"
    ga.population_size = population_size
    ga.countrng = 0

    class RNG:
        def __init__(self, vals):
            self.vals = list(vals) if vals else None
        def random(self):
            if self.vals is None:
                return 0.0          # always accept, deterministic
            return self.vals.pop(0) if self.vals else 1.0
    ga.rng = RNG(rng_values)

    idx = pd.MultiIndex.from_tuples([(0, lab, 1) for lab in labels],
                                    names=["Iteration", "Sequence", "State"])
    frame = pd.DataFrame({"total_score": [scores[lab] for lab in labels]}, index=idx)
    # injected data source - the on-disk score reader is the only thing replaced
    ga.readIterationScores = lambda iterations: frame.copy()
    return ga, seqs


OBJ = [("total_score", 1)]


def test_unknown_bias_type_is_rejected():
    ga, _ = make_ga({"A": 1.0, "B": 2.0})
    with pytest.raises(ValueError, match="Unknown bias type"):
        ga.selectParentsByNonDominatedRank(1, OBJ, bias_type="not_a_bias")


def test_max_energy_selects_the_quota_and_marks_parents():
    """Four sequences, quota 50% of population 4 = 2, verbose default True."""
    ga, seqs = make_ga({"A": 0.0, "B": 1.0, "C": 50.0, "D": 60.0}, population_size=4)
    ga.selectParentsByNonDominatedRank(1, OBJ, percentage=50.0, bias_type="max_energy")
    parents = sorted(k for k, v in seqs.items() if v.parent)
    assert parents == ["A", "B"], "the two lowest total_score sequences inside the window"
    assert all(not seqs[k].active for k in ("C", "D"))


def test_max_energy_window_is_relative_to_each_rank_own_minimum():
    """Use each front's minimum score as the reference for its energy window.

    For scores 0 and 40 in different fronts, each candidate lies within 10 REU of
    its own front's minimum. Both are selected for a quota of two.
    """
    ga, seqs = make_ga({"A": 0.0, "B": 40.0}, population_size=4)
    ga.selectParentsByNonDominatedRank(1, OBJ, percentage=50.0, bias_type="max_energy")
    assert sorted(k for k, v in seqs.items() if v.parent) == ["A", "B"]


def test_parent_flags_are_independent_of_verbose():
    """Compare the complete parent, child and active flag states with verbosity enabled and disabled."""
    def run(verbose):
        ga, seqs = make_ga({"A": 0.0, "B": 1.0, "C": 50.0, "D": 60.0}, population_size=4)
        ga.selectParentsByNonDominatedRank(1, OBJ, percentage=50.0,
                                           bias_type="max_energy", verbose=verbose)
        return {k: (v.parent, v.active, v.child) for k, v in seqs.items()}

    quiet, loud = run(False), run(True)
    assert quiet == loud, f"flags differ with verbose: {quiet} vs {loud}"
    assert sorted(k for k, v in loud.items() if v[0]) == ["A", "B"]
    assert all(not loud[k][2] for k in ("A", "B")), "parents must not stay children"
    assert all(not loud[k][1] for k in ("C", "D")), "unselected must be deactivated"


def test_chosen_label_set_is_identical_for_both_settings():
    """The selection itself must not depend on verbosity either."""
    def chosen(verbose):
        ga, seqs = make_ga({"A": 0.0, "B": 1.0, "C": 50.0, "D": 60.0}, population_size=4)
        ga.selectParentsByNonDominatedRank(1, OBJ, percentage=50.0,
                                           bias_type="max_energy", verbose=verbose)
        return sorted(k for k, v in seqs.items() if v.parent)

    assert chosen(True) == chosen(False) == ["A", "B"]


def test_boltzmann_selects_distinct_parents():
    """The boltzmann branch does de-duplicate, unlike max_energy."""
    ga, seqs = make_ga({"A": 0.0, "B": 1.0, "C": 2.0, "D": 3.0}, population_size=4)
    ga.selectParentsByNonDominatedRank(1, OBJ, percentage=50.0, bias_type="boltzmann")
    parents = sorted(k for k, v in seqs.items() if v.parent)
    assert len(parents) == 2 and len(set(parents)) == 2


def test_boltzmann_bias_uses_the_default_KT_not_the_loop_KT():
    """Check that the bias calculation uses KT=1.2 rather than the local loop temperature."""
    import numpy as np
    ga, _ = make_ga({"A": 0.0, "B": 2.0, "C": 4.0})
    idx = pd.MultiIndex.from_tuples([(0, s, 1) for s in ("A", "B", "C")],
                                    names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": [0.0, 2.0, 4.0]}, index=idx)

    frozen = ga.assingBoltzmannBias(data, ("total_score", 1))["Bias"].to_numpy()
    at_default = ga.assingBoltzmannBias(data, ("total_score", 1), KT=1.2)["Bias"].to_numpy()
    at_raised = ga.assingBoltzmannBias(data, ("total_score", 1), KT=2.2)["Bias"].to_numpy()

    assert np.allclose(frozen, at_default), "the call takes the KT=1.2 default"
    assert not np.allclose(frozen, at_raised), "a raised KT would give different weights"


def test_boltzmann_bias_is_normalised_to_a_maximum_of_one():
    ga, _ = make_ga({"A": 0.0, "B": 2.0})
    idx = pd.MultiIndex.from_tuples([(0, s, 1) for s in ("A", "B")],
                                    names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": [0.0, 2.0]}, index=idx)
    bias = ga.assingBoltzmannBias(data, ("total_score", 1))["Bias"]
    assert bias.max() == pytest.approx(1.0)
    assert bias.min() < 1.0


def test_boltzmann_bias_hardcodes_the_state_1_column_prefix():
    """`assingBoltzmannBias` builds the column name as '1_' + objective.

    So an objective on any other state raises KeyError even though getObjectivesData
    named the column after that state. Every in-tree caller passes state 1, so this is
    latent; it is recorded because it constrains max_energy_state-style reuse.
    """
    ga, _ = make_ga({"A": 0.0, "B": 2.0})
    idx = pd.MultiIndex.from_tuples([(0, s, 2) for s in ("A", "B")],
                                    names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": [0.0, 2.0]}, index=idx)
    with pytest.raises(KeyError):
        ga.assingBoltzmannBias(data, ("total_score", 2))


def test_quota_above_the_eligible_pool_fails_closed():
    """Reject a request for two distinct parents when only one sequence is eligible."""
    for bias in ("boltzmann", "max_energy", "crowding"):
        ga, _ = make_ga({"A": 0.0}, population_size=4)
        with bounded(5.0):
            with pytest.raises(ValueError, match="cannot select 2 distinct parents"):
                ga.selectParentsByNonDominatedRank(1, OBJ, percentage=50.0,
                                                   bias_type=bias)


def test_max_energy_never_counts_a_sequence_twice():
    """Three eligible sequences, quota 2: two DISTINCT parents, no repeats."""
    ga, seqs = make_ga({"A": 0.0, "B": 40.0, "C": 80.0}, population_size=4)
    ga.selectParentsByNonDominatedRank(1, OBJ, percentage=50.0, bias_type="max_energy")
    parents = sorted(k for k, v in seqs.items() if v.parent)
    assert len(parents) == 2 and len(set(parents)) == 2


def test_zero_quota_is_rejected():
    ga, _ = make_ga({"A": 0.0, "B": 1.0}, population_size=1)
    with pytest.raises(ValueError, match="quota is 0"):
        ga.selectParentsByNonDominatedRank(1, OBJ, percentage=1.0,
                                           bias_type="max_energy")


def test_absent_bias_state_is_rejected_by_name():
    """max_energy_state must exist in the data."""
    ga, _ = make_ga({"A": 0.0, "B": 1.0, "C": 2.0, "D": 3.0}, population_size=4)
    with pytest.raises(ValueError, match="which has no rows in this iteration"):
        ga.selectParentsByNonDominatedRank(1, OBJ, percentage=50.0,
                                           bias_type="max_energy", max_energy_state=7)


def test_nonfinite_scores_are_rejected():
    """A NaN or infinite total_score makes selection undefined, so it fails closed.

    Two guards can catch this: the objective-data validation inside
    assignNonDominatedRanks, which runs first, and the bias-state check that follows.
    Either is acceptable - what matters is that it is rejected and the message says the
    value is not finite - so the assertion accepts both wordings rather than pinning
    which guard happens to fire.
    """
    for bad in (float("nan"), float("inf")):
        ga, _ = make_ga({"A": 0.0, "B": bad, "C": 2.0, "D": 3.0}, population_size=4)
        with pytest.raises(ValueError, match="(?i)not finite|non-finite"):
            ga.selectParentsByNonDominatedRank(1, OBJ, percentage=50.0,
                                               bias_type="max_energy")


def test_feasible_selection_is_unchanged():
    """Select the two lowest-scoring eligible sequences within the first window."""
    ga, seqs = make_ga({"A": 0.0, "B": 1.0, "C": 50.0, "D": 60.0}, population_size=4)
    ga.selectParentsByNonDominatedRank(1, OBJ, percentage=50.0, bias_type="max_energy")
    assert sorted(k for k, v in seqs.items() if v.parent) == ["A", "B"]


def test_per_rank_window_semantics_are_preserved():
    """The window is still per rank against that rank's own minimum, not the global best.

    A=0 and B=40 give two fronts; B qualifies inside its own front. This behaviour is
    deliberately unchanged by the fix.
    """
    # population_size 2 so the quota is 2, matching the two eligible sequences; asking
    # for 4 from 2 is now correctly rejected, which an earlier draft of this test did.
    ga, seqs = make_ga({"A": 0.0, "B": 40.0}, population_size=2)
    ga.selectParentsByNonDominatedRank(1, OBJ, percentage=100.0, bias_type="max_energy")
    assert sorted(k for k, v in seqs.items() if v.parent) == ["A", "B"]
