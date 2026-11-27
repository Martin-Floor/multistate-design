"""Regression tests for random seed validation and generated Rosetta flags.

A recorder captures the options passed to the PyRosetta initialisation function.
The tests cover seed handling and the Python random-number generator, not
structural-engine determinism.
"""
import random
import types

import pytest

from multistate_design import _genetic_code as gc
from multistate_design._genetic_code import geneticAlgorithm
from multistate_design._sequence import msdSequence

pytestmark = pytest.mark.stubbed


@pytest.fixture
def recorded_init(monkeypatch):
    """Capture the options string the constructor passes to PyRosetta's init()."""
    calls = []

    def fake_init(options=None, **kw):
        calls.append(options)
        raise _StopConstruction()

    monkeypatch.setattr(gc, "init", fake_init)
    return calls


class _StopConstruction(Exception):
    """Raised by the recorder to stop the constructor right after init()."""


def minimal_msd():
    return types.SimpleNamespace(
        n_states=1, states={}, sequences={"A": {}},
        mutatable_positions={"A": {3: ["C"]}},
        native_sequence={"A": "AAA"},
        positive_states=[1], negative_states=[], active_chains=["A"])


def test_omitting_rosetta_seed_is_rejected_by_name():
    """Require the Rosetta seed and identify the missing argument before engine initialisation."""
    with pytest.raises(ValueError, match="rosetta_seed is required"):
        geneticAlgorithm(minimal_msd(), job_folder="unused_gc_test")


def test_omitting_only_the_ga_seed_is_rejected_by_name():
    """Supplying rosetta_seed but not seed is rejected just as clearly."""
    with pytest.raises(ValueError, match="seed is required"):
        geneticAlgorithm(minimal_msd(), job_folder="unused_gc_test", rosetta_seed=7)


def test_omitting_both_seeds_names_the_first_missing_one():
    with pytest.raises(ValueError, match="rosetta_seed is required"):
        geneticAlgorithm(minimal_msd(), job_folder="unused_gc_test",
                         seed=None, rosetta_seed=None)


def test_a_non_numeric_seed_is_still_rejected():
    """Validation must not swallow a genuinely invalid value."""
    with pytest.raises((ValueError, TypeError)):
        geneticAlgorithm(minimal_msd(), job_folder="unused_gc_test",
                         seed=1, rosetta_seed="not_a_number")


def test_valid_integer_seeds_are_unchanged_by_the_validation(recorded_init):
    """The fix must not alter behaviour for valid input.

    Integers pass straight through to the same int() conversion as before and produce the
    same engine flag, so no RNG sequence changes.
    """
    with pytest.raises(_StopConstruction):
        geneticAlgorithm(minimal_msd(), job_folder="unused_gc_test",
                         seed=1234, rosetta_seed=5678)
    assert "-constant_seed true" in recorded_init[0]
    assert "-jran 5678" in recorded_init[0]


def test_both_seeds_supplied_reaches_pyrosetta_init(recorded_init):
    """With both seeds given, construction proceeds to engine initialisation."""
    with pytest.raises(_StopConstruction):
        geneticAlgorithm(minimal_msd(), job_folder="unused_gc_test",
                         seed=123, rosetta_seed=456)
    assert len(recorded_init) == 1


def test_rosetta_seed_is_passed_as_constant_seed_and_jran(recorded_init):
    """The package builds `-constant_seed true -jran <rosetta_seed>`.

    This is the flag text the engine would receive. Asserting it is what lets the
    documentation state how the Rosetta seed is set without running the engine.
    """
    with pytest.raises(_StopConstruction):
        geneticAlgorithm(minimal_msd(), job_folder="unused_gc_test",
                         seed=1, rosetta_seed=98765)
    options = recorded_init[0]
    assert "-constant_seed true" in options
    assert "-jran 98765" in options


def test_the_two_seeds_are_independent(recorded_init):
    """The GA seed must not leak into the Rosetta flag."""
    with pytest.raises(_StopConstruction):
        geneticAlgorithm(minimal_msd(), job_folder="unused_gc_test",
                         seed=11111, rosetta_seed=22222)
    assert "-jran 22222" in recorded_init[0]
    assert "11111" not in recorded_init[0]


def test_string_seeds_are_accepted_because_of_the_int_conversion(recorded_init):
    """`int(...)` means a numeric string works; a non-numeric one does not.

    Recorded so the documented argument type is accurate rather than assumed.
    """
    with pytest.raises(_StopConstruction):
        geneticAlgorithm(minimal_msd(), job_folder="unused_gc_test",
                         seed="5", rosetta_seed="6")
    assert "-jran 6" in recorded_init[0]

    with pytest.raises(ValueError):
        geneticAlgorithm(minimal_msd(), job_folder="unused_gc_test",
                         seed=1, rosetta_seed="not_a_number")


def test_pure_python_rng_is_reproducible_for_a_fixed_seed():
    """The GA seed drives `random.Random`, so the Python-side draws repeat exactly.

    This covers only the pure-Python RNG. It says nothing about PyRosetta or Rosetta
    determinism, which depend on the engine and are not tested here.
    """
    native = "AAAAAAAAAA"

    def mutate_with(seed):
        ga = geneticAlgorithm.__new__(geneticAlgorithm)
        ga.msd = types.SimpleNamespace(
            mutatable_positions={"A": {3: ["C", "D"], 7: ["E", "F"]}},
            native_sequence={"A": native})
        ga.mutation_rate = {"A": 1.0}
        ga.max_mutations = {"A": 10}
        ga.countrng = 0
        ga.rng = random.Random(seed)
        s = msdSequence(native, "A", 0, native_sequence=native)
        s.getMutations()
        return ga.mutateSequence(s).sequence

    assert mutate_with(42) == mutate_with(42)
    assert any(mutate_with(42) != mutate_with(n) for n in range(43, 55)), \
        "different seeds should not all give the same draw"
