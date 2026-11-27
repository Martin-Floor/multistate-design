"""Regression tests for score records with identical values.

The genetic-algorithm reader retains distinct sequence identities even when their
score vectors are identical. Multiple records for one sequence and state are
rejected as ambiguous. Direct calls to readScoreFile retain their existing
duplicate-row removal default unless keep_duplicate_rows=True is supplied.
"""
import os
import shutil
import tempfile
import types

import pytest

from multistate_design._genetic_code import geneticAlgorithm

pytestmark = [pytest.mark.stubbed, pytest.mark.legacy]


def layout(rows):
    tmp = tempfile.mkdtemp()
    out = os.path.join(tmp, "001", "output_files")
    os.makedirs(out)
    with open(os.path.join(out, "01_population.out"), "w") as fh:
        fh.write("SCORE: total_score description\n")
        for tag, value in rows:
            fh.write(f"SCORE: {value:.3f} {tag}\n")
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    ga.msd = types.SimpleNamespace(positive_states=[1], negative_states=[],
                                   active_chains=["A"], states={1: None})
    ga.netsolp_label = "Solubility"
    ga.netsolp = False
    ga.potts_energy = False
    ga.sitemap = False
    ga.folders = {1: {"output": out, "potts": out, "netsolp": out}}
    return ga, tmp


def test_distinct_sequences_with_identical_scores_are_all_kept():
    """Retain all three distinct sequence identities sharing the same score vector."""
    ga, tmp = layout([("sequence_00001_0001", 1.0),
                      ("sequence_00002_0001", 1.0),
                      ("sequence_00003_0001", 1.0)])
    try:
        frame = ga.readIterationScores([1])
        assert len(frame) == 3, f"all three sequences must survive, got {len(frame)}"
        assert [s for _, s, _ in frame.index] == [
            "sequence_00001", "sequence_00002", "sequence_00003"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_legacy_default_still_drops_duplicates_for_other_callers():
    """The opt-in must not change behaviour for anything but the GA reader."""
    import os as _os, tempfile as _tf, shutil as _sh
    from multistate_design._analysis import readScoreFile
    tmp = _tf.mkdtemp()
    try:
        p = _os.path.join(tmp, "01_population.out")
        with open(p, "w") as fh:
            fh.write("SCORE: total_score description\n")
            for i in (1, 2, 3):
                fh.write(f"SCORE: 1.000 sequence_{i:05d}_0001\n")
        assert len(readScoreFile(p)) == 1, "the historical default must be unchanged"
        assert len(readScoreFile(p, keep_duplicate_rows=True)) == 3


    finally:
        _sh.rmtree(tmp, ignore_errors=True)


def test_two_models_of_one_sequence_now_fail_closed():
    """The other failure direction: a duplicated sequence key is rejected, not resolved.

    Two models of the same sequence with differing scores both survive the reader, and
    after the model suffix is stripped they claim the same (Iteration, Sequence, State).
    That ambiguity now raises.
    """
    ga, tmp = layout([("sequence_00001_0001", 1.0),
                      ("sequence_00001_0002", 2.0)])
    try:
        with pytest.raises(ValueError, match="repeated"):
            ga.readIterationScores([1])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_distinct_scores_are_all_kept():
    """The ordinary case is unaffected: distinct score vectors all survive."""
    ga, tmp = layout([("sequence_00001_0001", 1.0),
                      ("sequence_00002_0001", 2.0),
                      ("sequence_00003_0001", 3.0)])
    try:
        frame = ga.readIterationScores([1])
        assert len(frame) == 3
        assert [s for _, s, _ in frame.index] == [
            "sequence_00001", "sequence_00002", "sequence_00003"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_population_is_no_longer_silently_reduced():
    """Retain four sequence identities with identical scores for a parent quota of two."""
    ga, tmp = layout([(f"sequence_{i:05d}_0001", 5.0) for i in range(1, 5)])
    try:
        frame = ga.readIterationScores([1])
        assert len(frame) == 4
        assert len({s for _, s, _ in frame.index}) == 4
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
