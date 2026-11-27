"""Regression tests for sequence-level score association through the on-disk reader.

Fixtures use the Potts CSV fields Index, Chain, Potts Energy, Fields Energy and
Couplings Energy, and NetSolP CSV fields Chain, Index and Solubility or Usability.
Sequence labels contain the corresponding numeric sequence index. The reader
must associate values by identity and reject ambiguous or inconsistent inputs.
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

# Distinct score values make sequence associations easy to inspect in these fixtures.
# Duplicate-score cases are covered by test_score_file_duplicate_rows.py.


def write_scores(path, rows, terms=("total_score",)):
    with open(path, "w") as fh:
        fh.write("SCORE: " + " ".join(terms) + " description\n")
        for tag, vals in rows:
            fh.write("SCORE: " + " ".join(f"{vals[t]:.3f}" for t in terms)
                     + f" {tag}\n")


class Layout:
    """A temporary job folder in the reader's native shape."""

    def __init__(self, states=(1,), netsolp=False, potts=False, netsolp_label="Solubility"):
        self.tmp = tempfile.mkdtemp()
        self.out = os.path.join(self.tmp, "001", "output_files")
        self.pot = os.path.join(self.tmp, "001", "potts")
        self.net = os.path.join(self.tmp, "001", "netsolp", "output_files")
        for d in (self.out, self.pot, self.net):
            os.makedirs(d, exist_ok=True)
        self.states = list(states)
        self.ga = geneticAlgorithm.__new__(geneticAlgorithm)
        self.ga.msd = types.SimpleNamespace(
            positive_states=[1], negative_states=[2], active_chains=[CHAIN],
            states={s: None for s in self.states})
        self.ga.netsolp_label = netsolp_label
        self.ga.netsolp = netsolp
        self.ga.potts_energy = potts
        self.ga.sitemap = False
        self.ga.folders = {1: {"output": self.out, "potts": self.pot,
                               "netsolp": os.path.dirname(self.net)}}

    def scores(self, state, seq_order, values):
        write_scores(os.path.join(self.out, f"{state:02d}_population.out"),
                     [(f"{s}_0001", {"total_score": values[s]}) for s in seq_order])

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


def seqs(n, start=1):
    return [f"sequence_{i:05d}" for i in range(start, start + n)]


def potts_rows(sequence_labels, energy_of):
    return [{"Index": s.split("_")[-1], "Chain": CHAIN,
             "Potts Energy": energy_of[s], "Fields Energy": energy_of[s] / 2,
             "Couplings Energy": energy_of[s] / 2} for s in sequence_labels]


# --- the valid case must be unchanged ---------------------------------------------

def test_complete_ordered_data_binds_every_value_correctly():
    names = seqs(5)
    truth = {s: -100.0 - i for i, s in enumerate(names)}
    lay = Layout(potts=True)
    try:
        lay.scores(1, names, {s: 10.0 + i for i, s in enumerate(names)})
        lay.potts(potts_rows(names, truth))
        frame = lay.read()
        got = {s: v for (_, s, _), v in zip(frame.index, frame["A_Potts Energy"])}
        assert got == truth
    finally:
        lay.close()


def test_a_permuted_potts_csv_still_binds_by_identity():
    """Associate Potts scores by sequence identity when the CSV is in reverse order."""
    names = seqs(5)
    truth = {s: -100.0 - i for i, s in enumerate(names)}
    lay = Layout(potts=True)
    try:
        lay.scores(1, names, {s: 10.0 + i for i, s in enumerate(names)})
        lay.potts(potts_rows(list(reversed(names)), truth))
        frame = lay.read()
        got = {s: v for (_, s, _), v in zip(frame.index, frame["A_Potts Energy"])}
        assert got == truth, "values must follow identity, not row order"
    finally:
        lay.close()


def test_a_shuffled_score_file_order_does_not_matter_either():
    names = seqs(6)
    truth = {s: -200.0 - i for i, s in enumerate(names)}
    lay = Layout(potts=True)
    try:
        lay.scores(1, list(reversed(names)), {s: 10.0 + i for i, s in enumerate(names)})
        lay.potts(potts_rows(names, truth))
        frame = lay.read()
        got = {s: v for (_, s, _), v in zip(frame.index, frame["A_Potts Energy"])}
        assert got == truth
    finally:
        lay.close()


def test_two_states_now_work_and_broadcast_per_sequence():
    """Associate each sequence-level score consistently with both structural states."""
    names = seqs(4)
    truth = {s: -300.0 - i for i, s in enumerate(names)}
    lay = Layout(states=(1, 2), potts=True)
    try:
        lay.scores(1, names, {s: 10.0 + i for i, s in enumerate(names)})
        lay.scores(2, list(reversed(names)), {s: 50.0 - i for i, s in enumerate(names)})
        lay.potts(potts_rows(names, truth))
        frame = lay.read()
        assert len(frame) == 8, "four sequences in two states"
        for (_, s, _), v in zip(frame.index, frame["A_Potts Energy"]):
            assert v == truth[s], f"{s} carries the wrong Potts value in one of its states"
    finally:
        lay.close()


def test_strict_front_results_are_identical_on_valid_data():
    """The fix must not change ranking where the data was already unambiguous."""
    names = seqs(3)
    lay = Layout(states=(1, 2), potts=True)
    try:
        lay.scores(1, names, {names[0]: 1.0, names[1]: 2.0, names[2]: 3.0})
        lay.scores(2, names, {names[0]: 9.0, names[1]: 8.0, names[2]: 7.0})
        lay.potts(potts_rows(names, {names[0]: -5.0, names[1]: -4.0, names[2]: -3.0}))
        frame = lay.read()
        res = lay.ga.assignNonDominatedRanks(
            frame, [("total_score", 1), ("total_score", 2)], None, 3)
        # State 1 is positive (minimised), state 2 negative (maximised). Sequence 1 is
        # strictly better in both, so it dominates, and the fronts are 1, 2, 3. An
        # earlier draft of this test expected one shared front, which was simply wrong.
        assert {s: r for _, s, _, r in res.index} == {names[0]: 1, names[1]: 2,
                                                      names[2]: 3}
    finally:
        lay.close()


def test_key_and_value_columns_are_kept_apart():
    """Chain and Index are the key, so they must not be carried as score columns."""
    names = seqs(3)
    lay = Layout(potts=True)
    try:
        lay.scores(1, names, {s: 1.0 + i for i, s in enumerate(names)})
        lay.potts(potts_rows(names, {s: -1.0 for s in names}))
        frame = lay.read()
        assert "A_Chain" not in frame.columns and "A_Index" not in frame.columns
        for term in ("A_Potts Energy", "A_Fields Energy", "A_Couplings Energy"):
            assert term in frame.columns
    finally:
        lay.close()


# --- fail-closed cases -------------------------------------------------------------

def test_a_sequence_missing_from_the_potts_csv_raises_and_does_not_become_nan():
    names = seqs(4)
    lay = Layout(potts=True)
    try:
        lay.scores(1, names, {s: 1.0 + i for i, s in enumerate(names)})
        lay.potts(potts_rows(names[:-1], {s: -1.0 for s in names}))
        with pytest.raises(ValueError, match="has no entry for sequence"):
            lay.read()
    finally:
        lay.close()


def test_a_duplicated_index_in_the_potts_csv_raises():
    names = seqs(3)
    rows = potts_rows(names, {s: -1.0 - i for i, s in enumerate(names)})
    rows.append(dict(rows[0], **{"Potts Energy": -999.0}))
    lay = Layout(potts=True)
    try:
        lay.scores(1, names, {s: 1.0 + i for i, s in enumerate(names)})
        lay.potts(rows)
        with pytest.raises(ValueError, match="more than once"):
            lay.read()
    finally:
        lay.close()


def test_a_nonfinite_sequence_level_value_raises():
    names = seqs(3)
    truth = {s: -1.0 for s in names}
    truth[names[1]] = float("nan")
    lay = Layout(potts=True)
    try:
        lay.scores(1, names, {s: 1.0 + i for i, s in enumerate(names)})
        lay.potts(potts_rows(names, truth))
        with pytest.raises(ValueError, match="not\\s+finite"):
            lay.read()
    finally:
        lay.close()


def test_rows_for_the_wrong_chain_raise():
    """Reject a per-chain score file containing a different chain identifier."""
    names = seqs(3)
    rows = potts_rows(names, {s: -1.0 for s in names})
    for r in rows:
        r["Chain"] = "Z"
    lay = Layout(potts=True)
    try:
        lay.scores(1, names, {s: 1.0 + i for i, s in enumerate(names)})
        lay.potts(rows)
        with pytest.raises(ValueError, match="also contains rows for chain"):
            lay.read()
    finally:
        lay.close()


def test_a_missing_index_column_raises_rather_than_binding_by_position():
    names = seqs(3)
    lay = Layout(potts=True)
    try:
        lay.scores(1, names, {s: 1.0 + i for i, s in enumerate(names)})
        lay.potts([{"Chain": CHAIN, "Potts Energy": -1.0 - i}
                   for i, _ in enumerate(names)])
        with pytest.raises(ValueError, match="no 'Index' column"):
            lay.read()
    finally:
        lay.close()


def test_a_non_numeric_index_raises():
    names = seqs(2)
    rows = potts_rows(names, {s: -1.0 for s in names})
    rows[0]["Index"] = "not_a_number"
    lay = Layout(potts=True)
    try:
        lay.scores(1, names, {s: 1.0 + i for i, s in enumerate(names)})
        lay.potts(rows)
        with pytest.raises(ValueError, match="non-numeric Index"):
            lay.read()
    finally:
        lay.close()


# --- the NetSolP path, same schema -------------------------------------------------

def test_netsolp_values_bind_by_identity_too():
    names = seqs(4)
    truth = {s: 0.1 * (i + 1) for i, s in enumerate(names)}
    lay = Layout(netsolp=True)
    try:
        lay.scores(1, names, {s: 1.0 + i for i, s in enumerate(names)})
        lay.netsolp([{"Chain": CHAIN, "Index": s.split("_")[-1],
                      "Solubility": truth[s]} for s in reversed(names)])
        frame = lay.read()
        got = {s: v for (_, s, _), v in zip(frame.index, frame["A_Solubility"])}
        assert got == pytest.approx(truth)
    finally:
        lay.close()


def test_netsolp_missing_entry_raises():
    names = seqs(3)
    lay = Layout(netsolp=True)
    try:
        lay.scores(1, names, {s: 1.0 + i for i, s in enumerate(names)})
        lay.netsolp([{"Chain": CHAIN, "Index": s.split("_")[-1], "Solubility": 0.5}
                     for s in names[:-1]])
        with pytest.raises(ValueError, match="has no entry for sequence"):
            lay.read()
    finally:
        lay.close()
