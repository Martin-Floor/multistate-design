"""Regression tests for score alignment and ranking across structural states.

Fixtures cover reordered and mismatched identities, mixed objective types, invalid
scores and selection. Where possible the fixtures use the on-disk score reader.
"""
import os
import shutil
import tempfile
import types

import pandas as pd
import pytest

from multistate_design._genetic_code import geneticAlgorithm

pytestmark = pytest.mark.stubbed

CHAIN = "A"


class Job:
    """A temporary job folder in the reader's native shape, two states available."""

    def __init__(self, states=(1, 2), potts=False, netsolp=False):
        self.tmp = tempfile.mkdtemp()
        self.out = os.path.join(self.tmp, "001", "output_files")
        self.pot = os.path.join(self.tmp, "001", "potts")
        self.net = os.path.join(self.tmp, "001", "netsolp", "output_files")
        for d in (self.out, self.pot, self.net):
            os.makedirs(d, exist_ok=True)
        self.ga = geneticAlgorithm.__new__(geneticAlgorithm)
        self.ga.msd = types.SimpleNamespace(
            positive_states=[1], negative_states=[2], active_chains=[CHAIN],
            states={s: None for s in states})
        self.ga.netsolp_label = "Solubility"
        self.ga.netsolp = netsolp
        self.ga.potts_energy = potts
        self.ga.sitemap = False
        self.ga.folders = {1: {"output": self.out, "potts": self.pot,
                               "netsolp": os.path.dirname(self.net)}}

    def scores(self, state, rows):
        """rows: list of (sequence_label, total_score), written in that exact order."""
        with open(os.path.join(self.out, f"{state:02d}_population.out"), "w") as fh:
            fh.write("SCORE: total_score description\n")
            for label, value in rows:
                fh.write(f"SCORE: {value:.3f} {label}_0001\n")

    def potts(self, rows):
        pd.DataFrame(rows).to_csv(os.path.join(self.pot, f"{CHAIN}_energies.csv"),
                                  index=False)

    def netsolp(self, rows):
        pd.DataFrame(rows).to_csv(os.path.join(self.net, f"{CHAIN}_prediction.csv"),
                                  index=False)

    def read(self):
        return self.ga.readIterationScores([1])

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def tag(i):
    return f"sequence_{i:05d}"


def potts_rows(energy_by_index):
    return [{"Index": f"{i:05d}", "Chain": CHAIN, "Potts Energy": e,
             "Fields Energy": e / 2, "Couplings Energy": e / 2}
            for i, e in sorted(energy_by_index.items())]


def ranks_of(ga, frame, objectives, to_keep=2):
    res = geneticAlgorithm.assignNonDominatedRanks(ga, frame, objectives, None, to_keep)
    return {seq: rank for _, seq, _, rank in res.index}


# --- (i) equal-length but different sequence sets, from real on-disk state files -----

def test_i_equal_length_different_sequence_sets_on_disk_is_rejected():
    """State 1 scores sequences 1 and 2; state 2 scores 1 and 3. Same row count.

    This is the case row-position alignment cannot detect and the reader's sorting
    cannot repair: both states have two rows, so nothing about the shape is wrong.
    """
    job = Job()
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        job.scores(2, [(tag(1), 9.0), (tag(3), 8.0)])
        frame = job.read()
        with pytest.raises(ValueError, match="does not carry the same sequences"):
            job.ga.getObjectivesData(
                frame, [("total_score", 1), ("total_score", 2)])
    finally:
        job.close()


def test_i_a_sequence_missing_from_one_state_on_disk_is_rejected():
    job = Job()
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        job.scores(2, [(tag(1), 9.0)])
        frame = job.read()
        with pytest.raises(ValueError, match="does not carry the same sequences"):
            job.ga.getObjectivesData(
                frame, [("total_score", 1), ("total_score", 2)])
    finally:
        job.close()


# --- (ii) independent permutation of identical keys ---------------------------------

def test_ii_permuted_state_files_give_identical_values_and_ranks_through_the_reader():
    """The same data written in two different row orders must rank identically."""
    forward = [(tag(1), 1.0), (tag(2), 2.0), (tag(3), 3.0)]
    state2 = {tag(1): 9.0, tag(2): 7.0, tag(3): 5.0}
    objectives = [("total_score", 1), ("total_score", 2)]

    results = []
    for order in ([tag(1), tag(2), tag(3)], [tag(3), tag(1), tag(2)]):
        job = Job()
        try:
            job.scores(1, forward)
            job.scores(2, [(s, state2[s]) for s in order])
            frame = job.read()
            od = job.ga.getObjectivesData(frame, objectives)
            values = {s: (od.loc[s, "1_total_score"], od.loc[s, "2_total_score"])
                      for s in od.index}
            results.append((values, ranks_of(job.ga, frame, objectives, to_keep=3)))
        finally:
            job.close()

    expected = {tag(1): (1.0, 9.0), tag(2): (2.0, 7.0), tag(3): (3.0, 5.0)}
    assert results[0][0] == expected
    assert results[1][0] == expected, "a permuted state file must not move any value"
    assert results[0][1] == results[1][1], "ranks must not depend on row order"


def test_ii_permuted_direct_frame_gives_identical_values_and_ranks():
    """The same property for a frame handed in directly, bypassing the reader."""
    def build(rows):
        idx = pd.MultiIndex.from_tuples([(0, s, st) for s, st, _ in rows],
                                        names=["Iteration", "Sequence", "State"])
        return pd.DataFrame({"total_score": [v for _, _, v in rows]}, index=idx)

    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    ga.msd = types.SimpleNamespace(positive_states=[1], negative_states=[2],
                                   active_chains=[CHAIN], states={1: None, 2: None})
    ga.netsolp_label = "Solubility"
    objectives = [("total_score", 1), ("total_score", 2)]

    ordered = build([("A", 1, 1.0), ("B", 1, 2.0), ("A", 2, 9.0), ("B", 2, 7.0)])
    permuted = build([("B", 2, 7.0), ("A", 1, 1.0), ("B", 1, 2.0), ("A", 2, 9.0)])

    od_a = ga.getObjectivesData(ordered, objectives)
    od_b = ga.getObjectivesData(permuted, objectives)
    assert od_a.sort_index().equals(od_b.sort_index())
    assert ranks_of(ga, ordered, objectives) == ranks_of(ga, permuted, objectives)


# --- (iii) combined state and sequence-level objectives ------------------------------

def test_iii_combined_potts_objective_through_the_reader_assembles_and_ranks():
    """Two states plus a Potts objective, end to end from disk."""
    job = Job(potts=True)
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        job.scores(2, [(tag(1), 9.0), (tag(2), 7.0)])
        job.potts(potts_rows({1: -5.0, 2: -1.0}))
        frame = job.read()
        objectives = [("total_score", 1), ("total_score", 2), "potts_energy"]

        od = job.ga.getObjectivesData(frame, objectives)
        assert list(od.index) == [tag(1), tag(2)], "one row per sequence"
        assert od.loc[tag(1), "A_Potts Energy"] == -5.0
        assert od.loc[tag(2), "A_Potts Energy"] == -1.0
        # state 1 minimised (1.0 < 2.0), state 2 maximised (9.0 > 7.0), Potts minimised
        # (-5.0 < -1.0): sequence 1 is better on all three, so it strictly dominates.
        assert ranks_of(job.ga, frame, objectives) == {tag(1): 1, tag(2): 2}
    finally:
        job.close()


def test_iii_combined_potts_trade_off_leaves_both_on_the_first_front():
    """The same shape with a genuine trade-off, so dominance is actually tested."""
    job = Job(potts=True)
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        job.scores(2, [(tag(1), 9.0), (tag(2), 7.0)])
        job.potts(potts_rows({1: -1.0, 2: -5.0}))
        frame = job.read()
        objectives = [("total_score", 1), ("total_score", 2), "potts_energy"]
        # sequence 1 wins state 1 and state 2; sequence 2 wins Potts energy.
        assert ranks_of(job.ga, frame, objectives) == {tag(1): 1, tag(2): 1}
    finally:
        job.close()


def test_iii_combined_netsolp_objective_through_the_reader_assembles_and_ranks():
    job = Job(netsolp=True)
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        job.scores(2, [(tag(1), 9.0), (tag(2), 7.0)])
        job.netsolp([{"Chain": CHAIN, "Index": "00001", "Solubility": 0.9},
                     {"Chain": CHAIN, "Index": "00002", "Solubility": 0.2}])
        frame = job.read()
        objectives = [("total_score", 1), "netsolp"]

        od = job.ga.getObjectivesData(frame, objectives)
        assert list(od.index) == [tag(1), tag(2)]
        assert od.loc[tag(1), "A_Solubility"] == 0.9
        assert od.loc[tag(2), "A_Solubility"] == 0.2
        # state 1 minimised, solubility maximised: sequence 1 wins both, so it dominates.
        assert ranks_of(job.ga, frame, objectives) == {tag(1): 1, tag(2): 2}
    finally:
        job.close()


def test_iii_a_missing_potts_row_is_rejected():
    job = Job(potts=True)
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        job.potts(potts_rows({1: -5.0}))
        with pytest.raises(ValueError, match="no entry for sequence"):
            job.read()
    finally:
        job.close()


def test_iii_an_extra_potts_row_is_rejected():
    """A key the iteration did not score: a stale row or an unscored model."""
    job = Job(potts=True)
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        job.potts(potts_rows({1: -5.0, 2: -1.0, 77: -9.0}))
        with pytest.raises(ValueError, match="did not score"):
            job.read()
    finally:
        job.close()


def test_iii_a_nonfinite_potts_row_is_rejected_even_if_never_bound():
    """Validated before eligibility, not only when read."""
    job = Job(potts=True)
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        job.potts(potts_rows({1: -5.0, 2: float("nan")}))
        with pytest.raises(ValueError, match="not finite"):
            job.read()
    finally:
        job.close()


def test_iii_a_non_numeric_potts_value_is_rejected():
    job = Job(potts=True)
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        rows = potts_rows({1: -5.0, 2: -1.0})
        rows[1]["Potts Energy"] = "not-a-number"
        job.potts(rows)
        with pytest.raises(ValueError, match="not numeric"):
            job.read()
    finally:
        job.close()


def test_iii_numeric_looking_strings_do_not_reach_dominance():
    """A column of '10' and '2' converts to float happily but compares as text.

    Dominance reads the stored column, where '10' < '2' holds lexicographically, so the
    fronts would come out wrong. The objective must be real numbers.
    """
    idx = pd.MultiIndex.from_tuples(
        [(0, s, 1) for s in ("A", "B")], names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": ["10", "2"]}, index=idx)
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    ga.msd = types.SimpleNamespace(positive_states=[1], negative_states=[],
                                   active_chains=[CHAIN], states={1: None})
    ga.netsolp_label = "Solubility"
    with pytest.raises(ValueError, match="not numeric"):
        ga.getObjectivesData(data, [("total_score", 1)])


# --- (iv) several iterations, duplicates, chain schema ------------------------------

def test_iv_several_iterations_with_distinct_labels_are_keyed_per_iteration():
    """Two iterations, distinct sequence labels: aligned on (Iteration, Sequence)."""
    idx = pd.MultiIndex.from_tuples(
        [(0, "A", 1), (0, "B", 1), (1, "C", 1), (1, "D", 1),
         (0, "A", 2), (0, "B", 2), (1, "C", 2), (1, "D", 2)],
        names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": [1.0, 2.0, 3.0, 4.0,
                                         9.0, 8.0, 7.0, 6.0]}, index=idx)
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    ga.msd = types.SimpleNamespace(positive_states=[1], negative_states=[2],
                                   active_chains=[CHAIN], states={1: None, 2: None})
    ga.netsolp_label = "Solubility"

    od = ga.getObjectivesData(data, [("total_score", 1), ("total_score", 2)])
    assert set(od.index) == {"A", "B", "C", "D"}
    assert od.loc["C", "1_total_score"] == 3.0
    assert od.loc["C", "2_total_score"] == 7.0


def test_iv_the_same_label_in_two_iterations_fails_clearly():
    """Downstream selection treats a label as one identity, so this is not guessable."""
    idx = pd.MultiIndex.from_tuples(
        [(0, "A", 1), (1, "A", 1), (0, "A", 2), (1, "A", 2)],
        names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": [1.0, 3.0, 9.0, 7.0]}, index=idx)
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    ga.msd = types.SimpleNamespace(positive_states=[1], negative_states=[2],
                                   active_chains=[CHAIN], states={1: None, 2: None})
    ga.netsolp_label = "Solubility"
    with pytest.raises(ValueError, match="more than one iteration"):
        ga.getObjectivesData(data, [("total_score", 1), ("total_score", 2)])


def test_iv_a_repeated_state_key_in_a_direct_frame_is_rejected():
    """Sequence-level objectives alone: no cross-state comparison would notice."""
    idx = pd.MultiIndex.from_tuples(
        [(0, "A", 1), (0, "A", 1)], names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"A_Potts Energy": [-1.0, -1.0]}, index=idx)
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    ga.msd = types.SimpleNamespace(positive_states=[1], negative_states=[],
                                   active_chains=[CHAIN], states={1: None})
    ga.netsolp_label = "Solubility"
    with pytest.raises(ValueError, match="repeated"):
        ga.getObjectivesData(data, ["potts_energy"])


def test_iv_a_foreign_chain_row_is_rejected():
    job = Job(potts=True)
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        rows = potts_rows({1: -5.0, 2: -1.0})
        rows[1]["Chain"] = "Z"
        job.potts(rows)
        with pytest.raises(ValueError, match="also contains rows for chain"):
            job.read()
    finally:
        job.close()


def test_iv_the_netsolp_raw_predictor_schema_is_rejected_not_guessed():
    """`sid` is the raw predictor column; readResults rewrites it to Chain/Index."""
    job = Job(netsolp=True)
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        job.netsolp([{"sid": "00001", "Solubility": 0.9},
                     {"sid": "00002", "Solubility": 0.2}])
        with pytest.raises(ValueError, match="has no 'Chain' column"):
            job.read()
    finally:
        job.close()


# --- (iv cont.) a state present in the data but configured in neither direction ------

def _two_state_ga(states=(1, 7)):
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    ga.msd = types.SimpleNamespace(positive_states=[1], negative_states=[],
                                   active_chains=[CHAIN],
                                   states={s: None for s in states})
    ga.netsolp_label = "Solubility"
    return ga


def test_iv_a_present_but_unconfigured_state_is_rejected_before_ranking():
    """State 7 appears in the data but is neither positive nor negative.

    assignNonDominatedRanks applies no filter for such an objective, so it is dropped
    from the comparison without a word: with equal state-1 scores and differing state-7
    scores, both sequences came back rank 1 as though state 7 did not exist.
    """
    idx = pd.MultiIndex.from_tuples(
        [(0, "A", 1), (0, "B", 1), (0, "A", 7), (0, "B", 7)],
        names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": [1.0, 1.0, 9.0, 7.0]}, index=idx)
    objectives = [("total_score", 1), ("total_score", 7)]

    # Assembly itself is well defined - the values are simply read and keyed - so it is
    # still allowed, and callers that only want the table keep working.
    od = _two_state_ga().getObjectivesData(data, objectives)
    assert od.loc["A", "7_total_score"] == 9.0

    # Ranking is where the direction is needed, so that is where it is refused.
    with pytest.raises(ValueError, match="neither a positive nor a negative state"):
        geneticAlgorithm.assignNonDominatedRanks(
            _two_state_ga(), data, objectives, None, 2)


def test_iv_an_unconfigured_state_alone_is_rejected_rather_than_looping():
    """With every objective unconfigured, nothing is ever ranked and the loop stalls.

    `assignNonDominatedRanks` peels fronts by removing the sequences it assigned. If no
    objective filters, no sequence is ever assigned, the candidate set never shrinks and
    the while loop does not terminate. This is checked with a hard alarm so a regression
    fails rather than hangs the suite.
    """
    import signal

    idx = pd.MultiIndex.from_tuples(
        [(0, "A", 7), (0, "B", 7)], names=["Iteration", "Sequence", "State"])
    data = pd.DataFrame({"total_score": [9.0, 7.0]}, index=idx)

    def bail(signum, frame):
        raise AssertionError("assignNonDominatedRanks did not terminate")

    previous = signal.signal(signal.SIGALRM, bail)
    signal.alarm(10)
    try:
        with pytest.raises(ValueError, match="neither a positive nor a negative state"):
            geneticAlgorithm.assignNonDominatedRanks(
                _two_state_ga(), data, [("total_score", 7)], None, 2)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


# --- (iv cont.) auxiliary .out files must not backfill a bound score -----------------

def _write_extra_out(job, name, rows):
    with open(os.path.join(job.out, name), "w") as fh:
        fh.write("SCORE: total_score description\n")
        for label, value in rows:
            fh.write(f"SCORE: {value:.3f} {label}_0001\n")


def test_iv_a_valid_bound_and_apo_pair_is_accepted_with_the_bound_values():
    """The normal apo-enabled folder, which the package produces by default.

    `calculate_apo_energy` defaults to True, so an iteration writes
    `<NN>_apo_scores.out` next to `<NN>_population.out`. That pair is not ambiguous:
    the apo energies are a separate quantity, never a source of bound scores, so the
    apo file is set aside by name and the bound values are used.
    """
    job = Job(states=(1,))
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        _write_extra_out(job, "01_apo_scores.out",
                         [(tag(1), 123.0), (tag(2), 456.0)])
        frame = job.read()
        got = {s: float(v) for (_, s, _), v in zip(frame.index, frame["total_score"])}
        assert got == {tag(1): 1.0, tag(2): 2.0}, \
            "the bound scores must be used, not the apo energies"
    finally:
        job.close()


def test_iv_an_apo_file_without_a_bound_file_is_rejected():
    """Apo energies must not be read AS the bound scores when the bound file is absent."""
    job = Job(states=(1,))
    try:
        _write_extra_out(job, "01_apo_scores.out",
                         [(tag(1), 123.0), (tag(2), 456.0)])
        with pytest.raises(ValueError, match="no bound score file"):
            job.read()
    finally:
        job.close()


def test_iv_another_second_out_file_for_one_state_is_reported():
    """Any other collision on one state still fails clearly.

    The state comes from the filename prefix, so `01_zz_other_scores.out` also reads as
    state 1 and - sorting after `01_population.out` - silently replaced the real scores
    with 123.0 and 456.0. There is no basis to prefer either file, so it is reported.
    """
    job = Job(states=(1,))
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        _write_extra_out(job, "01_zz_other_scores.out",
                         [(tag(1), 123.0), (tag(2), 456.0)])
        with pytest.raises(ValueError, match="more than one bound score file"):
            job.read()
    finally:
        job.close()


def test_iv_two_labels_reducing_to_one_index_are_rejected():
    """'sequence_00001' and 'sequence_1' both reduce to index 1 at the CSV boundary.

    They would then share a single Potts value, which this layer cannot decide.
    """
    job = Job(states=(1,), potts=True)
    try:
        with open(os.path.join(job.out, "01_population.out"), "w") as fh:
            fh.write("SCORE: total_score description\n")
            fh.write("SCORE: 1.000 sequence_00001_0001\n")
            fh.write("SCORE: 2.000 sequence_1_0001\n")
        job.potts(potts_rows({1: -5.0}))
        with pytest.raises(ValueError, match="both reduce to"):
            job.read()
    finally:
        job.close()


def test_iv_a_boolean_potts_value_is_rejected_not_read_as_one():
    """float(True) is 1.0, so a stray boolean would pass a plain conversion silently."""
    job = Job(states=(1,), potts=True)
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        rows = potts_rows({1: -5.0, 2: -1.0})
        rows[1]["Potts Energy"] = True
        job.potts(rows)
        with pytest.raises(ValueError, match="boolean|not numeric"):
            job.read()
    finally:
        job.close()


def test_iv_one_score_file_per_state_is_read_exactly_as_before():
    """The guard must not change a normal folder: one file per state, two states."""
    job = Job(states=(1, 2))
    try:
        job.scores(1, [(tag(1), 1.0), (tag(2), 2.0)])
        job.scores(2, [(tag(1), 9.0), (tag(2), 7.0)])
        frame = job.read()
        got = {(s, st): float(v) for (_, s, st), v
               in zip(frame.index, frame["total_score"])}
        assert got == {(tag(1), 1): 1.0, (tag(2), 1): 2.0,
                       (tag(1), 2): 9.0, (tag(2), 2): 7.0}
    finally:
        job.close()
