"""Regression tests for mutation, recombination and reversion with controlled random seeds."""
import random
import types

import pytest

from multistate_design._genetic_code import geneticAlgorithm
from multistate_design._sequence import msdSequence

pytestmark = pytest.mark.stubbed

NATIVE = "AAAAAAAAAA"          # ten residues
MUTABLE = {3: ["C", "D"],      # 1-based positions -> allowed residues at that position
           7: ["E", "F", "A"]}  # position 7 allows the incumbent A as well


def make_ga(seed=0, mutation_rate=1.0, max_mutations=10):
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    ga.msd = types.SimpleNamespace(
        mutatable_positions={"A": MUTABLE},
        native_sequence={"A": NATIVE},
        getNewSequenceIndex=lambda chain: 99)
    ga.mutation_rate = {"A": mutation_rate}
    ga.max_mutations = {"A": max_mutations}
    ga.seed = seed
    ga.countrng = 0
    ga.rng = random.Random(seed)
    return ga


# msdSequence.__str__ returns a multi-line description block, not the residues, so every
# comparison below reads the `.sequence` attribute (iteration over the object also yields
# residues, and `len()`/`[]` are residue-wise).
def seq(s, index=0):
    o = msdSequence(s, "A", index, native_sequence=NATIVE)
    o.getMutations()
    return o


def test_immutable_positions_are_never_changed():
    """With mutation_rate 1.0 every mutable position is drawn, and only those."""
    ga = make_ga(seed=1, mutation_rate=1.0)
    out = ga.mutateSequence(seq(NATIVE)).sequence
    assert len(out) == len(NATIVE)
    for i, (a, b) in enumerate(zip(NATIVE, out), start=1):
        if i not in MUTABLE:
            assert a == b, f"position {i} is not mutable but changed"


def test_sampled_residues_come_from_the_allowed_alphabet():
    """Every drawn residue must be in that position's own allowed list."""
    for s in range(25):
        ga = make_ga(seed=s, mutation_rate=1.0)
        out = ga.mutateSequence(seq(NATIVE)).sequence
        for pos, allowed in MUTABLE.items():
            assert out[pos - 1] in allowed


def test_incumbent_is_retained_when_it_is_drawn():
    """Position 7 lists the incumbent A, so some seeds must leave it unchanged.

    This confirms the alphabet may include the incumbent and that drawing it is a no-op
    rather than an error.
    """
    seen = set()
    for s in range(60):
        ga = make_ga(seed=s, mutation_rate=1.0)
        seen.add(ga.mutateSequence(seq(NATIVE)).sequence[6])
    assert seen == set(MUTABLE[7]), f"expected all of {MUTABLE[7]}, saw {sorted(seen)}"


def test_mutation_is_deterministic_for_a_fixed_seed():
    a = make_ga(seed=7).mutateSequence(seq(NATIVE)).sequence
    b = make_ga(seed=7).mutateSequence(seq(NATIVE)).sequence
    assert a == b


def test_zero_mutation_rate_leaves_the_sequence_untouched():
    ga = make_ga(seed=3, mutation_rate=0.0)
    assert ga.mutateSequence(seq(NATIVE)).sequence == NATIVE


def test_recombination_always_inherits_common_parental_substitutions():
    """A substitution both parents share, and which differs from native, is copied in.

    Both parents carry C at position 3. The child must carry it regardless of the RNG,
    because that branch is unconditional.
    """
    p1 = seq("AACAAAEAAA")   # C at 3, E at 7
    p2 = seq("AACAAAFAAA")   # C at 3, F at 7
    for s in range(12):
        ga = make_ga(seed=s)
        child = ga.recombineSequences(p1, p2).sequence
        assert child[2] == "C", "shared substitution at position 3 must be inherited"
        assert child[6] in ("E", "F"), "position 7 takes one parent's residue"


def test_recombination_starts_from_native_at_untouched_positions():
    p1 = seq("AACAAAEAAA")
    p2 = seq("AACAAAFAAA")
    child = make_ga(seed=2).recombineSequences(p1, p2).sequence
    for i, (n, c) in enumerate(zip(NATIVE, child), start=1):
        if i not in MUTABLE:
            assert n == c


def test_recombination_respects_max_mutations():
    """With max_mutations=1 the child cannot carry both substitutions.

    Each recombination is applied only if the resulting count stays within the cap, so a
    cap of 1 admits at most one substitution.
    """
    p1 = seq("AACAAAEAAA")
    p2 = seq("AADAAAFAAA")   # parents differ at BOTH mutable positions
    for s in range(12):
        ga = make_ga(seed=s, max_mutations=1)
        child = ga.recombineSequences(p1, p2)
        child.getMutations()
        assert len(child.mutations) <= 1, f"cap exceeded with seed {s}: {child.sequence}"


def test_recombination_is_deterministic_for_a_fixed_seed():
    p1, p2 = seq("AACAAAEAAA"), seq("AADAAAFAAA")
    a = make_ga(seed=5).recombineSequences(p1, p2).sequence
    b = make_ga(seed=5).recombineSequences(p1, p2).sequence
    assert a == b


def test_recombination_rejects_parents_of_unequal_length():
    with pytest.raises(AssertionError):
        make_ga().recombineSequences(seq("AACAAAEAAA"), seq("AAC"))


def test_reversion_now_runs_and_respects_the_cap():
    """Restore the required number of native residues and satisfy the mutation-count limit."""
    ga = make_ga(max_mutations=1)
    over_cap = seq("AACAAAEAAA")
    over_cap.getMutations()
    assert len(over_cap.mutations) == 2, "fixture must start above the cap"
    reverted = ga.revertSequence(over_cap)
    reverted.getMutations()
    assert len(reverted.mutations) <= 1, "the cap must now be satisfied"
    assert len(reverted.sequence) == len(NATIVE)


def test_reverted_positions_go_back_to_the_native_residue():
    """Whatever is reverted must become the native residue, not an arbitrary one."""
    ga = make_ga(max_mutations=1)
    over_cap = seq("AACAAAEAAA")
    over_cap.getMutations()
    reverted = ga.revertSequence(over_cap).sequence
    for i, (n, r) in enumerate(zip(NATIVE, reverted), start=1):
        if r != over_cap.sequence[i - 1]:
            assert r == n, f"position {i} was changed to {r}, not to native {n}"


def test_no_reversion_needed_is_a_no_op():
    """Within the cap, nothing is reverted and the sequence is returned intact."""
    ga = make_ga(max_mutations=10)
    within = seq("AACAAAAAAA")
    within.getMutations()
    out = ga.revertSequence(within)
    assert out.sequence == within.sequence


def test_reversion_is_deterministic_for_a_fixed_seed():
    """Reversion reseeds NumPy with self.seed; verify repeatability for that seed."""
    a = make_ga(seed=11, max_mutations=1)
    b = make_ga(seed=11, max_mutations=1)
    s1 = seq("AACAAAEAAA"); s1.getMutations()
    s2 = seq("AACAAAEAAA"); s2.getMutations()
    assert a.revertSequence(s1).sequence == b.revertSequence(s2).sequence
