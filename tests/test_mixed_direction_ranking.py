"""Mixed-direction genetic-algorithm ranking over saved score records.

The tests exercise geneticAlgorithm.assignNonDominatedRanks, which minimises
positive-state scores and maximises negative-state scores. Two synthetic
generations contain distinct scalar values; the expected ranks are derived
independently. The fixture discriminates mixed-direction ranking from
minimisation of every objective.
"""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import multistate_design._genetic_code as gc

pytestmark = pytest.mark.stubbed

# state 1 is POSITIVE (minimised), state 2 is NEGATIVE (maximised)
GEN1 = {
    "sequence_00001": {1: 10.0, 2: 50.0},
    "sequence_00002": {1: 12.0, 2: 40.0},
    "sequence_00003": {1: 14.0, 2: 45.0},
    "sequence_00004": {1: 16.0, 2: 30.0},
}
GEN2 = {
    "sequence_00005": {1: 9.0, 2: 55.0},
    "sequence_00006": {1: 11.0, 2: 35.0},
    "sequence_00007": {1: 13.0, 2: 52.0},
    "sequence_00008": {1: 18.0, 2: 25.0},
}

# Derived by hand. X is dominated by Y when positive_Y < positive_X AND negative_Y > negative_X.
#   gen 1: 00001 (10,50) is best on both -> front 1.
#          00002 (12,40): dominated by 00001. 00003 (14,45): dominated by 00001.
#          00004 (16,30): dominated by 00001.
#          remove 00001 -> 00002 has the lowest positive, nothing dominates it -> front 2.
#                          00003 needs positive<14 and negative>45: 00002 has 40, so no -> front 2.
#                          00004 is dominated by 00002 (12<16 and 40>30) -> front 3.
EXPECTED_GEN1 = {"sequence_00001": 1, "sequence_00002": 2,
                 "sequence_00003": 2, "sequence_00004": 3}
#   gen 2: 00005 (9,55) best on both -> front 1.
#          00006 (11,35): dominated by 00005. 00007 (13,52): dominated by 00005.
#          00008 (18,25): dominated by 00005.
#          remove 00005 -> 00006 lowest positive -> front 2.
#                          00007 needs positive<13 and negative>52: 00006 has 35 -> no -> front 2.
#                          00008 dominated by 00006 (11<18 and 35>25) -> front 3.
EXPECTED_GEN2 = {"sequence_00005": 1, "sequence_00006": 2,
                 "sequence_00007": 2, "sequence_00008": 3}

# Under PURE MINIMISATION of both columns the answer differs, which is the point:
# 00004 (16,30) would be on front 1 because nothing beats it on the second column.
PURE_MIN_WOULD_RANK_00004_FIRST = True


def _frame(generations):
    rows = []
    for iteration, records in generations:
        for seq, per_state in sorted(records.items()):
            for state, score in sorted(per_state.items()):
                rows.append({"Iteration": iteration, "Sequence": seq,
                             "State": state, "total_score": score})
    return pd.DataFrame(rows).set_index(["Iteration", "Sequence", "State"])


def _ga():
    ga = gc.geneticAlgorithm.__new__(gc.geneticAlgorithm)
    ga.msd = SimpleNamespace(positive_states=[1], negative_states=[2],
                             states={1: object(), 2: object()}, active_chains=["A"])
    ga.netsolp_label = "Usability"
    ga.netsolp = ga.potts_energy = ga.sitemap = False
    ga.objectives = [("total_score", 1), ("total_score", 2)]
    return ga


def _ranks(ga, frame):
    out = ga.assignNonDominatedRanks(frame, ga.objectives, distances=None, to_keep=0)
    got = {}
    for (_it, seq, _state, rank) in out.index:
        got.setdefault(seq, rank)
    return got


def test_the_real_mixed_direction_path_matches_hand_derived_ranks():
    ga = _ga()
    assert _ranks(ga, _frame([(1, GEN1)])) == EXPECTED_GEN1
    assert _ranks(ga, _frame([(2, GEN2)])) == EXPECTED_GEN2


def test_the_fixture_would_rank_differently_under_pure_minimisation():
    """Guards the guard: if this ever matches, the fixture stopped discriminating."""
    from multistate_design._analysis import assignNonDominatedRanks as pure_min
    frame = _frame([(1, GEN1)])
    wide = frame.unstack("State")
    wide.columns = [f"{s}_total_score" for _, s in wide.columns]
    wide["Folder"] = "fixture"
    wide = wide.set_index("Folder", append=True)
    pure = pure_min(wide, ["1_total_score", "2_total_score"], max_rank=3,
                    by_index_column="Folder", cpus=1)
    pure_ranks = {idx[1]: r for idx, r in zip(pure.index, pure["ND Ranks"])}
    assert pure_ranks != EXPECTED_GEN1, (
        "pure minimisation gives the same answer as the mixed-direction path, so this "
        "fixture no longer detects a direction error")
    assert pure_ranks["sequence_00004"] == 1, (
        "the discriminating case changed: 00004 should be front 1 under pure "
        f"minimisation, got {pure_ranks['sequence_00004']}")
    assert EXPECTED_GEN1["sequence_00004"] == 3


class _Seq:
    """Sequence record that remembers the state energies the library assigns to it."""

    def __init__(self, label):
        self.label = label
        self.state_energies = {}

    def addStateEnergy(self, state, energy):
        self.state_energies.setdefault(state, []).append(energy)


def _persist(ga, iteration, records):
    """Write a finished generation as real SCORE fixture files, both states."""
    from tests.test_runtime_completion import write_scores
    ga.setIterationFolders(iteration)
    inputs, outputs = Path(ga.folders[iteration]["input"]), Path(ga.folders[iteration]["output"])
    tags = sorted(records)
    for state in (1, 2):
        prefix = f"{state:02d}"
        write_scores(inputs / f"{prefix}_population.out", tags)
        write_scores(outputs / f"{prefix}_population.out",
                     [tag + "_0001" for tag in tags],
                     [records[tag][state] for tag in tags])


def _resumable(job, monkeypatch, iterations=2):
    """A GA wired to walk real on-disk history and record assigned energies."""
    import logging
    from tests.test_runtime_completion import TagReader
    monkeypatch.setattr(gc, "silent", TagReader)
    monkeypatch.setattr(gc, "logger", logging.getLogger("mixed_direction"), raising=False)
    ga = _ga()
    Path(job).mkdir(parents=True, exist_ok=True)
    ga.folders = {"job": str(job)}
    ga.apo_energy = False
    ga.current_iteration = 1
    ga.iterations = iterations
    ga.setIterationData = lambda iteration: None
    ga.addIterationDataToMSD = lambda *a, **k: None
    ga.bias_type = "max_energy"
    ga.KT_min = 1.2
    ga.KT_update = False
    ga.filter_distances = None
    ga.filter_distances_thresholds = None
    ga.filters = None
    ga.dynamic_filters = False
    records = {}
    ga.msd.sequences = {"A": records}
    ga.msd.getSequenceByLabel = lambda label, chain: records.setdefault(label, _Seq(label))
    ga.assigned = records
    ga.selection_calls = []
    ga.selectParentsByNonDominatedRank = lambda *a, **k: ga.selection_calls.append(a[:1])
    return ga


def _digests(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(root).rglob("*") if p.is_file()}


def _ranks_per_generation(ga, scores):
    out = {}
    for iteration in sorted(set(scores.index.get_level_values("Iteration"))):
        subset = scores[scores.index.get_level_values("Iteration") == iteration]
        out.update(_ranks(_ga(), subset[["total_score"]]))
    return out


def test_control_and_restart_rank_the_actually_resumed_records(tmp_path, monkeypatch):
    """Both objects walk the real history and read scores through the library."""
    job = tmp_path / "GA"
    control = _resumable(job, monkeypatch)
    _persist(control, 1, GEN1)
    _persist(control, 2, GEN2)
    before = _digests(job)

    control.checkPreviousIterations()
    control_scores = control.readIterationScores([1, 2])
    control_ranks = _ranks_per_generation(control, control_scores)

    restart = _resumable(job, monkeypatch)          # distinct object, same disk
    restart.checkPreviousIterations()
    restart_scores = restart.readIterationScores([1, 2])
    restart_ranks = _ranks_per_generation(restart, restart_scores)

    expected = dict(EXPECTED_GEN1)
    expected.update(EXPECTED_GEN2)
    assert control_ranks == expected, "resumed records do not rank as hand-derived"
    assert restart_ranks == control_ranks, "restart and control disagree on ranks"
    assert control_scores.equals(restart_scores), "the two reads differ"

    # Exact energies the library assigned, by sequence and state.
    for records in (control.assigned, restart.assigned):
        assert set(records) == set(GEN1) | set(GEN2), sorted(records)
        for label, record in records.items():
            source = GEN1.get(label) or GEN2[label]
            for state in (1, 2):
                assert record.state_energies[state] == [source[state]], (
                    f"{label} state {state}: assigned {record.state_energies[state]}, "
                    f"saved {source[state]}")

    assert _digests(job) == before, "resuming must not alter the saved generations"


def test_missing_next_generation_ranks_the_actual_reloaded_scores(tmp_path, monkeypatch):
    """One finished generation, no next one: reload, rank what was read, observe the hand-over."""
    job = tmp_path / "GA"
    ga = _resumable(job, monkeypatch, iterations=5)
    _persist(ga, 1, GEN1)
    assert not (job / "002").exists()
    before = _digests(job)

    ga.checkPreviousIterations()
    assert ga.current_iteration == 2
    assert ga.selection_calls == [(1,)], (
        "the resume must hand over to selection once, for generation 1; "
        f"got {ga.selection_calls}")

    scores = ga.readIterationScores(1)
    assert _ranks_per_generation(ga, scores) == EXPECTED_GEN1, \
        "ranking the ACTUAL reloaded scores does not match the hand-derived fronts"

    for label, record in ga.assigned.items():
        for state in (1, 2):
            assert record.state_energies[state] == [GEN1[label][state]], (
                f"{label} state {state}: {record.state_energies[state]} != {GEN1[label][state]}")

    assert _digests(job) == before, "the saved generation must be unchanged"
