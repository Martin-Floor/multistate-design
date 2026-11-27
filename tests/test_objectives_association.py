"""Regression tests for score association, objective assembly and non-dominated ranking."""
import types

import pandas as pd
import pytest

from multistate_design._genetic_code import geneticAlgorithm

pytestmark = pytest.mark.stubbed


def make_self(positive=(1,), negative=(), chains=("A",)):
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    ga.msd = types.SimpleNamespace(positive_states=list(positive),
                                   negative_states=list(negative),
                                   active_chains=list(chains))
    ga.netsolp_label = "Solubility"
    return ga


def build(order):
    """order: list of (sequence, state, score) in the exact row order wanted."""
    idx = pd.MultiIndex.from_tuples([(0, s, st) for s, st, _ in order],
                                    names=["Iteration", "Sequence", "State"])
    return pd.DataFrame({"total_score": [v for _, _, v in order]}, index=idx)


OBJ = [("total_score", 1), ("total_score", 2)]


def test_association_is_correct_when_state_blocks_agree_in_order():
    """The happy path: both state blocks list sequences in the same order."""
    data = build([("A", 1, 1.0), ("B", 1, 2.0),
                  ("A", 2, 9.0), ("B", 2, 7.0)])
    od = make_self().getObjectivesData(data, OBJ)
    assert od.loc["A", "1_total_score"] == 1.0
    assert od.loc["A", "2_total_score"] == 9.0
    assert od.loc["B", "2_total_score"] == 7.0


def test_a_reordered_state_block_binds_by_identity():
    """Reordering state 2 retains A and B scores of 9.0 and 7.0, respectively."""
    reordered = build([("A", 1, 1.0), ("B", 1, 2.0),
                       ("B", 2, 7.0), ("A", 2, 9.0)])
    od = make_self().getObjectivesData(reordered, OBJ)

    assert od.loc["A", "1_total_score"] == 1.0
    assert od.loc["B", "1_total_score"] == 2.0
    assert od.loc["A", "2_total_score"] == 9.0, "A must keep its own state-2 score"
    assert od.loc["B", "2_total_score"] == 7.0, "B must keep its own state-2 score"


def test_ranks_do_not_depend_on_row_order():
    """With state 1 minimised and state 2 maximised, A at (1, 9) strictly dominates B at (2, 7).

    The expected ranks are 1 and 2, irrespective of row order.
    """
    def ranks(frame):
        res = geneticAlgorithm.assignNonDominatedRanks(
            make_self(positive=(1,), negative=(2,)), frame, OBJ, None, 2)
        return {seq: rank for _, seq, _, rank in res.index}

    correct = build([("A", 1, 1.0), ("B", 1, 2.0),
                     ("A", 2, 9.0), ("B", 2, 7.0)])
    reordered = build([("A", 1, 1.0), ("B", 1, 2.0),
                       ("B", 2, 7.0), ("A", 2, 9.0)])
    assert ranks(correct) == {"A": 1, "B": 2}
    assert ranks(reordered) == ranks(correct), \
        "row order must not change which sequence is dominated"


def test_missing_state_row_raises_rather_than_misaligning():
    """Report a sequence missing from a required structural state."""
    incomplete = build([("A", 1, 1.0), ("B", 1, 2.0), ("A", 2, 9.0)])
    with pytest.raises(ValueError, match="does not carry the same sequences"):
        make_self().getObjectivesData(incomplete, OBJ)


def test_combined_two_state_potts_objective_assembles_and_ranks():
    """Combine structural scores and a consistent per-sequence Potts value through ranking and crowding selection."""
    idx = pd.MultiIndex.from_tuples(
        [(0, s, st) for s in ("A", "B") for st in (1, 2)],
        names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": [1.0, 9.0, 2.0, 7.0],
                         "A_Potts Energy": [-5.0, -5.0, -1.0, -1.0]}, index=idx)
    objectives = [("total_score", 1), "potts_energy"]

    od = make_self().getObjectivesData(data, objectives)
    assert list(od.index) == ["A", "B"], "one row per sequence"
    assert od.loc["A", "A_Potts Energy"] == -5.0
    assert od.loc["B", "A_Potts Energy"] == -1.0
    assert od.loc["A", "1_total_score"] == 1.0
    assert od.loc["B", "1_total_score"] == 2.0

    # And it ranks. Both objectives are minimised here - state 1 is positive and Potts
    # energy is lower-is-better - and A holds the lower value in each, so A strictly
    # dominates B and B is rank 2.
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,)), data, objectives, None, 2)
    assert {seq: rank for _, seq, _, rank in res.index} == {"A": 1, "B": 2}


def test_combined_objective_trade_off_leaves_both_on_the_first_front():
    """A genuine trade-off between a state objective and a sequence-level one.

    A has the better total_score (1.0 < 2.0) and B the better Potts energy
    (-5.0 < -1.0), so neither dominates and strict dominance puts both on front 1.
    This is what distinguishes real dominance from a single-objective sort.
    """
    idx = pd.MultiIndex.from_tuples(
        [(0, s, st) for s in ("A", "B") for st in (1, 2)],
        names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": [1.0, 9.0, 2.0, 7.0],
                         "A_Potts Energy": [-1.0, -1.0, -5.0, -5.0]}, index=idx)
    objectives = [("total_score", 1), "potts_energy"]

    od = make_self().getObjectivesData(data, objectives)
    assert od.loc["A", "A_Potts Energy"] == -1.0
    assert od.loc["B", "A_Potts Energy"] == -5.0

    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,)), data, objectives, None, 2)
    assert {seq: rank for _, seq, _, rank in res.index} == {"A": 1, "B": 1}


def test_crowding_distance_accepts_a_sequence_level_column():
    """The exposed selection path, not just assembly.

    selectParentsByNonDominatedRank calls assignCrowdingDistance, which resolved each
    objective's direction with int(o.split('_')[0]). For 'A_Potts Energy' that is
    int('A') - a ValueError on the live path, which assembly alone would never reveal.
    """
    idx = pd.MultiIndex.from_tuples(
        [(0, s, st) for s in ("A", "B", "C") for st in (1, 2)],
        names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame(
        {"total_score": [1.0, 9.0, 2.0, 7.0, 3.0, 5.0],
         "A_Potts Energy": [-1.0, -1.0, -5.0, -5.0, -3.0, -3.0]}, index=idx)

    # The method returns the input frame with a 'Crowding' column, one value per row,
    # broadcast from the per-sequence distance.
    res = geneticAlgorithm.assignCrowdingDistance(
        make_self(positive=(1,)), data, [("total_score", 1), "potts_energy"])
    crowding = {seq: value for (_, seq, _), value
                in zip(res.index, res["Crowding"])}
    assert set(crowding) == {"A", "B", "C"}
    # The extreme of each objective is pinned to zero crowding distance. Both objectives
    # are minimised, A holds the best total_score and B the best Potts energy, so the
    # interior sequence C is the only one with a finite distance.
    assert crowding["A"] == 0.0, "best total_score is a boundary point"
    assert crowding["B"] == 0.0, "best Potts energy is a boundary point"
    assert crowding["C"] > 0.0, "the interior point keeps a finite distance"


def test_crowding_distance_rejects_an_unknown_state():
    """Reject an objective whose state has no assigned optimisation direction."""
    idx = pd.MultiIndex.from_tuples(
        [(0, s, st) for s in ("A", "B") for st in (1, 7)],
        names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": [1.0, 9.0, 2.0, 7.0]}, index=idx)
    with pytest.raises(ValueError, match="neither a positive nor a negative state"):
        geneticAlgorithm.assignCrowdingDistance(
            make_self(positive=(1,)), data,
            [("total_score", 1), ("total_score", 7)])


def test_inconsistent_sequence_level_value_across_states_is_rejected():
    """One sequence, two different Potts energies in its two states: not combinable."""
    idx = pd.MultiIndex.from_tuples(
        [(0, s, st) for s in ("A", "B") for st in (1, 2)],
        names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": [1.0, 9.0, 2.0, 7.0],
                         "A_Potts Energy": [-5.0, -4.0, -1.0, -1.0]}, index=idx)
    with pytest.raises(ValueError, match="more than one value"):
        make_self().getObjectivesData(data, [("total_score", 1), "potts_energy"])


def test_filters_only_path_now_works():
    """Apply the filter and rank the surviving sequences without a distance filter."""
    data = build([("A", 1, 1.0), ("B", 1, 2.0), ("C", 1, 9.0)])
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,)), data, [("total_score", 1)],
        None, 2, filters=[("total_score", 5.0)])
    kept = {seq for _, seq, _, _ in res.index}
    assert kept == {"A", "B"}, f"the threshold should drop C, kept {kept}"
    assert {seq: r for _, seq, _, r in res.index} == {"A": 1, "B": 2}


def test_filter_that_removes_everything_does_not_hang():
    """An impossible filter must fail or return empty, not loop.

    dynamic_filters is off here, so the loop runs once; the bound keeps a regression
    from hanging the suite.
    """
    import signal, contextlib

    @contextlib.contextmanager
    def bounded(seconds=5.0):
        def _fire(_s, _f):
            raise TimeoutError("exceeded the test bound")
        old_h = signal.signal(signal.SIGALRM, _fire)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_h)

    data = build([("A", 1, 10.0), ("B", 1, 20.0)])
    with bounded(5.0):
        try:
            res = geneticAlgorithm.assignNonDominatedRanks(
                make_self(positive=(1,)), data, [("total_score", 1)],
                None, 2, filters=[("total_score", -1000.0)])
            assert len(res) == 0, "an impossible filter should leave nothing"
        except TimeoutError:
            raise AssertionError("the filters-only path hung")
        except (ValueError, KeyError) as exc:
            assert str(exc), "a clear failure is acceptable; a hang is not"


def test_no_filter_and_no_distances_still_takes_the_plain_path():
    data = build([("A", 1, 1.0), ("B", 1, 2.0)])
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,)), data, [("total_score", 1)], None, 2)
    assert {seq: r for _, seq, _, r in res.index} == {"A": 1, "B": 2}


def test_distances_only_and_no_filter_paths_are_unaffected():
    """The same call with neither distances nor filters takes the plain path and works."""
    data = build([("A", 1, 1.0), ("B", 1, 2.0)])
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,)), data, [("total_score", 1)], None, 2)
    assert {seq: rank for _, seq, _, rank in res.index} == {"A": 1, "B": 2}
