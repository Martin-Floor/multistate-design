"""Regression tests for strict non-dominated ranking.

Expected fronts are derived from the score directions and the requirement that
dominance entails a strictly more favourable score in every objective.
"""
import types

import pandas as pd
import pytest

from multistate_design._genetic_code import geneticAlgorithm

pytestmark = pytest.mark.stubbed


def make_self(positive=(1,), negative=(), chains=("A",), netsolp_label="Solubility"):
    """A real geneticAlgorithm instance with only the attributes ranking needs.

    `__new__` without `__init__` avoids the constructor's PyRosetta initialisation and
    filesystem setup, while keeping every method of the real class bound - so
    assignNonDominatedRanks calls the package's own getObjectivesData, not a double.
    """
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    ga.msd = types.SimpleNamespace(positive_states=list(positive),
                                   negative_states=list(negative),
                                   active_chains=list(chains))
    ga.netsolp_label = netsolp_label
    return ga


def frame(rows, states=(1, 2)):
    """rows: {sequence: {state: {column: value}}} -> the package's expected layout."""
    recs, idx = [], []
    for seq, per_state in rows.items():
        for st in states:
            if st in per_state:
                idx.append((0, seq, st))
                recs.append(per_state[st])
    df = pd.DataFrame(recs, index=pd.MultiIndex.from_tuples(
        idx, names=["Iteration", "Sequence", "State"]))
    return df


def ranks_of(result):
    """Collapse the returned frame to {sequence: rank}."""
    out = {}
    for _, seq, _, rank in result.index:
        out[seq] = rank
    return out


def test_strict_dominance_ties_prevent_domination():
    """The contract's worked case: minimising (x, y) on one state.

    (1,2) and (1,3) tie on x, so neither dominates the other -> both rank 1.
    (2,4) is strictly worse than (1,2) in both -> rank 2.
    """
    data = frame({
        "A": {1: {"x": 1.0, "y": 2.0}},
        "B": {1: {"x": 1.0, "y": 3.0}},
        "C": {1: {"x": 2.0, "y": 4.0}},
    }, states=(1,))
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,)), data, [("x", 1), ("y", 1)], None, 3)
    assert ranks_of(res) == {"A": 1, "B": 1, "C": 2}


def test_pure_trade_off_is_one_front():
    """A trade-off pair plus a point dominated by both."""
    data = frame({
        "A": {1: {"x": 1.0, "y": 9.0}},
        "B": {1: {"x": 9.0, "y": 1.0}},
        "C": {1: {"x": 10.0, "y": 10.0}},
    }, states=(1,))
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,)), data, [("x", 1), ("y", 1)], None, 3)
    r = ranks_of(res)
    assert r["A"] == 1 and r["B"] == 1
    assert r["C"] == 2


def test_repeated_front_identical_rows_share_rank_one():
    """Identical objective vectors tie in every objective, so none dominates another."""
    data = frame({k: {1: {"x": 5.0, "y": 5.0}} for k in "ABCD"}, states=(1,))
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,)), data, [("x", 1), ("y", 1)], None, 4)
    assert set(ranks_of(res).values()) == {1}


def test_three_successive_fronts():
    """Fronts are removed successively, so a chain of dominations gives ranks 1,2,3."""
    data = frame({
        "A": {1: {"x": 1.0, "y": 1.0}},
        "B": {1: {"x": 2.0, "y": 2.0}},
        "C": {1: {"x": 3.0, "y": 3.0}},
    }, states=(1,))
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,)), data, [("x", 1), ("y", 1)], None, 3)
    assert ranks_of(res) == {"A": 1, "B": 2, "C": 3}


def test_negative_state_objective_is_maximised():
    """State 2 is a negative state, so a HIGHER score there is better.

    Positive state 1: lower is better. Negative state 2: higher is better.
    A (1, 10) is strictly better than B (2, 5) in both senses -> B is dominated.
    """
    data = frame({
        "A": {1: {"total_score": 1.0}, 2: {"total_score": 10.0}},
        "B": {1: {"total_score": 2.0}, 2: {"total_score": 5.0}},
    })
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,), negative=(2,)), data,
        [("total_score", 1), ("total_score", 2)], None, 2)
    assert ranks_of(res) == {"A": 1, "B": 2}


def test_sign_matters_same_numbers_opposite_direction():
    """The same numbers with state 2 positive instead of negative flip the outcome.

    With both states minimised, A (1, 10) and B (2, 5) trade off -> both rank 1.
    Compare with the test above, where state 2 was maximised and B was dominated.
    """
    data = frame({
        "A": {1: {"total_score": 1.0}, 2: {"total_score": 10.0}},
        "B": {1: {"total_score": 2.0}, 2: {"total_score": 5.0}},
    })
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1, 2), negative=()), data,
        [("total_score", 1), ("total_score", 2)], None, 2)
    assert ranks_of(res) == {"A": 1, "B": 1}


def test_potts_energy_is_minimised():
    """A Potts-energy objective is minimised, like a positive state."""
    data = frame({
        "A": {1: {"total_score": 1.0, "A_Potts Energy": -5.0}},
        "B": {1: {"total_score": 2.0, "A_Potts Energy": -1.0}},
    }, states=(1,))
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,)), data, [("total_score", 1), "potts_energy"], None, 2)
    assert ranks_of(res) == {"A": 1, "B": 2}


def test_netsolp_objective_is_maximised():
    """A NetSolP objective is maximised, unlike the structural scores."""
    data = frame({
        "A": {1: {"total_score": 1.0, "A_Solubility": 0.9}},
        "B": {1: {"total_score": 2.0, "A_Solubility": 0.2}},
    }, states=(1,))
    res = geneticAlgorithm.assignNonDominatedRanks(
        make_self(positive=(1,)), data, [("total_score", 1), "netsolp"], None, 2)
    assert ranks_of(res) == {"A": 1, "B": 2}


def test_missing_objective_raises_with_a_clear_message():
    data = frame({"A": {1: {"x": 1.0}}}, states=(1,))
    with pytest.raises(ValueError, match="was not found in the computed objectives"):
        geneticAlgorithm.assignNonDominatedRanks(
            make_self(positive=(1,)), data, [("not_a_column", 1)], None, 1)
