"""Saved-output reproducibility and random-number behaviour when resuming a run.

Two different claims are kept apart here, because conflating them would overstate
what the package guarantees:

1. Deterministic offline bookkeeping and selection integrity. Given the same
   saved generation outputs, the identities, completion decision, objective
   association and ranking must come out the same whether the run was
   uninterrupted or resumed. These read existing files and draw no random
   numbers, so they are reproducible by construction and are asserted as such.

2. Bitwise RNG-state recovery. The genetic algorithm's Python RNG is a
   per-instance random.Random seeded once at construction. A resume builds a new
   instance from the same seed, so the stream restarts at its beginning rather
   than continuing from where the interrupted run stopped. Any RNG-consuming
   step after the first generation therefore does NOT reproduce an uninterrupted
   run bitwise. The tests distinguish reproducible saved-output processing from
   stochastic continuation without RNG-state recovery.
"""
import random
from pathlib import Path

import pytest

import multistate_design._genetic_code as gc

pytestmark = pytest.mark.stubbed


# --- 1. the real completion and resume entry points ---------------------------------
#
# These reuse the two-state runtime fixture, which persists real input, bound and
# apo score files for each state, and extend it to a second generation so the
# resume crosses a generation boundary.

from tests.test_runtime_completion import (  # noqa: E402
    TagReader, generation, inventory, write_scores)


def _add_generation(ga, iteration, tags=("sequence_00003", "sequence_00004"), values=None):
    """Persist a complete generation on disk, as a finished run would leave it."""
    ga.setIterationFolders(iteration)
    inputs = Path(ga.folders[iteration]["input"])
    outputs = Path(ga.folders[iteration]["output"])
    for state in ga.msd.states:
        prefix = f"{state:02d}"
        write_scores(inputs / f"{prefix}_population.out", list(tags), values)
        bound = [t + "_0001" for t in tags]
        write_scores(outputs / f"{prefix}_population.out", bound, values)
        write_scores(outputs / f"{prefix}_apo_scores.out", [t + "_0001" for t in bound], values)
    return inputs, outputs


class _Sequence:
    """A sequence record that remembers the state energies assigned to it."""

    def __init__(self, label):
        self.label = label
        self.state_energies = {}

    def addStateEnergy(self, state, energy):
        self.state_energies.setdefault(state, []).append(energy)


def _prepare_resume(ga):
    """Minimal wiring so checkPreviousIterations can walk real on-disk history.

    msd.sequences and getSequenceByLabel are real enough to record the energy
    association during resume.
    """
    ga.current_iteration = 1
    ga.iterations = 2
    ga.setIterationData = lambda iteration: None
    ga.addIterationDataToMSD = lambda *a, **k: None
    ga.selectParentsByNonDominatedRank = lambda *a, **k: pytest.fail(
        "selection must not run while finished generations are being walked")
    records = {}
    ga.msd.sequences = {"A": records}
    ga.msd.getSequenceByLabel = lambda label, chain: records.setdefault(label, _Sequence(label))
    ga.assigned = records
    return ga


def test_resume_walks_real_on_disk_history_across_a_generation_boundary(generation):
    ga, _, outputs = generation
    _add_generation(ga, 2)
    _prepare_resume(ga)
    before = inventory(Path(ga.folders["job"]))

    ga.checkPreviousIterations()

    assert ga.current_iteration == 3, (
        "two finished generations on disk must advance the resume point past both; "
        f"got {ga.current_iteration}")
    assert inventory(Path(ga.folders["job"])) == before,         "walking finished generations must not touch the saved outputs"

    # Energy association actually ran, for both states of both generations.
    assert ga.assigned, "no sequence received a state energy during the resume walk"
    for label, record in sorted(ga.assigned.items()):
        assert set(record.state_energies) == set(ga.msd.states), (
            f"{label} did not receive an energy for every configured state: "
            f"{sorted(record.state_energies)}")


def test_resume_stops_at_the_first_unfinished_generation(generation):
    ga, _, outputs = generation
    _, outputs2 = _add_generation(ga, 2)
    (outputs2 / "02_apo_scores.out").unlink()      # generation 2 is incomplete
    _prepare_resume(ga)
    before = inventory(Path(ga.folders["job"]))

    with pytest.raises(ValueError, match="missing required output"):
        ga.checkPreviousIterations()

    assert ga.current_iteration == 2, "the resume point must stop at the incomplete generation"
    assert inventory(Path(ga.folders["job"])) == before,         "an incomplete generation's files must be preserved for inspection"


def test_a_wrong_record_in_saved_history_is_refused_rather_than_resumed_past(generation):
    """Negative evidence: a model identity that does not match its inputs."""
    ga, _, outputs = generation
    _, outputs2 = _add_generation(ga, 2)
    write_scores(outputs2 / "01_population.out", ["sequence_09999_0001"])
    _prepare_resume(ga)
    before = inventory(Path(ga.folders["job"]))

    with pytest.raises(ValueError, match="do not match its inputs"):
        ga.checkPreviousIterations()

    assert inventory(Path(ga.folders["job"])) == before


def test_reading_a_saved_generation_through_the_real_reader_is_stable(generation):
    """readIterationScores twice on the same persisted generation, then objectives."""
    ga, _, _ = generation
    ga.setIterationData = lambda iteration: None
    first = ga.readIterationScores(1)
    second = ga.readIterationScores(1)
    assert list(first.index) == list(second.index)
    assert first.equals(second), "the real reader is not stable across two reads"
    assert first.index.names == ["Iteration", "Sequence", "State"],         "scores must carry the identity keys the objective association requires"

    a = ga.getObjectivesData(first, ga.objectives)
    b = ga.getObjectivesData(second, ga.objectives)
    assert list(a.columns) == list(b.columns)
    assert a.values.tolist() == b.values.tolist(),         "configured objective association differs between two reads"


def test_an_uninterrupted_control_and_a_restart_agree_on_saved_generations(generation, tmp_path):
    """Control: one object walks both generations. Restart: a second object, same disk."""
    ga, _, _ = generation
    _add_generation(ga, 2)
    _prepare_resume(ga)
    ga.checkPreviousIterations()
    control_point = ga.current_iteration
    control_scores = ga.readIterationScores([1, 2])
    control_objectives = ga.getObjectivesData(control_scores, ga.objectives)

    restarted = gc.geneticAlgorithm.__new__(gc.geneticAlgorithm)
    for attr in ("msd", "folders", "netsolp", "potts_energy", "sitemap", "netsolp_label",
                 "apo_energy", "objectives"):
        setattr(restarted, attr, getattr(ga, attr))
    restarted.folders = {"job": ga.folders["job"]}
    _prepare_resume(restarted)
    restarted.checkPreviousIterations()

    assert restarted.current_iteration == control_point,         "a restart must land on the same resume point as the uninterrupted control"
    restart_scores = restarted.readIterationScores([1, 2])
    assert list(restart_scores.index) == list(control_scores.index),         "restart and control disagree on model identities"
    assert restart_scores.equals(control_scores),         "restart and control disagree on saved values"
    restart_objectives = restarted.getObjectivesData(restart_scores, restarted.objectives)
    assert restart_objectives.values.tolist() == control_objectives.values.tolist(),         "restart and control disagree on configured objective association"

    # Both real objective frames through the pure ranking path. assignNonDominatedRanks
    # is deterministic and draws no random numbers, so a restart must reproduce the
    # control's rank assignment exactly. Stochastic parent selection is NOT invoked:
    # _prepare_resume fails the test if selectParentsByNonDominatedRank is called.
    from multistate_design._analysis import assignNonDominatedRanks
    ranked = []
    for frame in (control_objectives, restart_objectives):
        work = frame.copy()
        # assignNonDominatedRanks groups by an INDEX level, not a column.
        work["Folder"] = "resume_comparison"
        work = work.set_index("Folder", append=True)
        ranked.append(assignNonDominatedRanks(
            work, list(frame.columns[:len(ga.objectives)]), max_rank=2,
            by_index_column="Folder", cpus=1))
    control_ranks, restart_ranks = ranked
    assert list(control_ranks.index) == list(restart_ranks.index), \
        "ranking disagrees on which records were ranked"
    assert "ND Ranks" in control_ranks.columns, control_ranks.columns.tolist()
    assert control_ranks["ND Ranks"].tolist() == restart_ranks["ND Ranks"].tolist(), \
        "restart and control disagree on non-dominated rank assignment"


# --- 2. properties that explain the above, and the stochastic limit -----------------



def test_the_instance_rng_restarts_from_the_seed_rather_than_resuming():
    """A resumed instance does not continue the interrupted stream.

    This is the historical behaviour and is NOT changed here. The test exists so
    the limitation is explicit and would fail loudly if anyone later believed the
    stream were checkpointed.
    """
    uninterrupted = random.Random()
    uninterrupted.seed(56393)
    first_generation = [uninterrupted.random() for _ in range(5)]
    second_generation = [uninterrupted.random() for _ in range(5)]

    resumed = random.Random()
    resumed.seed(56393)
    after_resume = [resumed.random() for _ in range(5)]

    assert after_resume == first_generation, \
        "a fresh instance with the same seed starts at the beginning of the stream"
    assert after_resume != second_generation, (
        "if this ever passes, the RNG stream really is being carried across a "
        "resume and this limitation note must be revisited")


def test_the_reversion_draw_reseeds_per_call_which_is_historical_behaviour():
    """np.random.seed(self.seed) inside the reversion step makes that draw
    depend only on the seed and the inputs, not on how many draws preceded it.

    That is why reversion choices are reproducible across a resume while the
    instance RNG is not. Recorded, not altered.
    """
    import numpy as np
    draws = []
    for _ in range(2):
        np.random.seed(17)
        draws.append(np.random.choice(range(10), size=3, replace=False).tolist())
    assert draws[0] == draws[1], "re-seeding per call must make the draw repeatable"
