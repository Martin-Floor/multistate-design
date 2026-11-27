#!/usr/bin/env python3
"""Single-state design on a synthetic six-residue poly-alanine peptide.

The default configuration evaluates four candidate sequences, with two mutable
positions, in one generation. Both random seeds and the Rosetta command are explicit
arguments. Use --dry-run to inspect the configuration before importing the package.

See examples/README.md for the commands and docs/INSTALL.md for the tested launcher
configuration. The output is written under <output-folder>/GA; the driver checks
the generated score records before reporting success.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FIXTURE = os.path.join(HERE, "fixtures", "ala6.pdb")

# Two mutable positions on the fixture, with a small alphabet at each. Keys are PDB
# residue indexes; values are the single-letter residues allowed there.
MUTABLE_POSITIONS = {3: ["A", "S", "T"], 5: ["A", "D", "N"]}
CHAIN = "A"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Single-state design on a synthetic peptide.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--state", default=DEFAULT_FIXTURE,
                   help="PDB file to use as the single design state")
    p.add_argument("--output-folder", default=os.path.join("examples", "output", "minimal"),
                   help="where to write prepared inputs and generation output")
    p.add_argument("--seed", type=int, required=True,
                   help="genetic-algorithm random seed")
    p.add_argument("--rosetta-seed", type=int, required=True,
                   help="Rosetta seed, passed with -constant_seed true -jran")
    p.add_argument("--executable", required=True,
                   help="RosettaScripts command for the chosen execution environment")
    p.add_argument("--parallelization", choices=("mpirun", "slurm", "serial"), default="mpirun",
                   help="execution launcher")
    p.add_argument("--cpus", type=int, default=1, help="processes for the launcher")
    p.add_argument("--population-size", type=int, default=4)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--relax-cycles", type=int, default=1,
                   help="number of FastRelax repeats")
    p.add_argument("--mutation-rate", type=float, default=0.3,
                   help="probability of sampling a residue at each mutable position; "
                        "the default is chosen for the synthetic example")
    p.add_argument("--params-file", action="append", default=[],
                   help="optional Rosetta params file for a ligand; repeatable")
    p.add_argument("--dry-run", action="store_true",
                   help="validate inputs and report the planned configuration, then "
                        "stop before importing or invoking the engine")
    return p.parse_args(argv)


def validate_inputs(args):
    """Check input paths, population size, process count and output permissions."""
    problems = []
    if not os.path.isfile(args.state):
        problems.append(f"state PDB not found: {args.state}")
    for pf in args.params_file:
        if not os.path.isfile(pf):
            problems.append(f"params file not found: {pf}")
    if args.cpus < 1:
        problems.append(f"--cpus must be at least 1, got {args.cpus}")
    elif args.parallelization == "serial" and args.cpus != 1:
        problems.append("--parallelization serial requires --cpus 1")
    if not args.executable.strip():
        problems.append("--executable must be a non-empty command")
    if args.population_size < 2:
        problems.append(f"--population-size must be at least 2, got {args.population_size}")
    # The output folder is created on demand, including intermediate directories, so
    # only the nearest EXISTING ancestor has to be a writable directory.
    ancestor = os.path.abspath(args.output_folder)
    while not os.path.exists(ancestor):
        parent = os.path.dirname(ancestor)
        if parent == ancestor:
            break
        ancestor = parent
    if not os.path.isdir(ancestor):
        problems.append(f"--output-folder is not under a directory: {ancestor}")
    elif not os.access(ancestor, os.W_OK):
        problems.append(f"no write permission under: {ancestor}")
    return problems


def describe(args):
    print("multistate_design minimal smoke test")
    print("  NOTE: synthetic fixture, illustration-only parameters. Not a scientific run.")
    print(f"  state               : {args.state}")
    print(f"  chain               : {CHAIN}")
    print(f"  mutable positions   : "
          + ", ".join(f"{p}->{''.join(a)}" for p, a in sorted(MUTABLE_POSITIONS.items())))
    print(f"  population / iters  : {args.population_size} / {args.iterations}")
    print(f"  mutation rate       : {args.mutation_rate}  (ILLUSTRATION ONLY)")
    print(f"  GA seed             : {args.seed}")
    print(f"  Rosetta seed        : {args.rosetta_seed}  "
          f"-> -constant_seed true -jran {args.rosetta_seed}")
    print(f"  launcher            : {args.parallelization} with {args.cpus} cpu(s)")
    print(f"  Rosetta executable  : {args.executable}")
    print(f"  relax cycles        : {args.relax_cycles}")
    print(f"  xml protocol        : relaxAroundResidues over the mutable positions, "
          f"apo energy disabled")
    print(f"  output folder       : {args.output_folder}")


def import_package():
    """Import the installed package or fall back to the repository checkout.

    Distinguish a missing package from a missing PyRosetta dependency so that the
    reported error identifies the required installation step.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        import multistate_design as msd
        return msd
    except ImportError as first:
        if "pyrosetta" in str(first).lower():
            print(f"\nerror: {first}", file=sys.stderr)
            print("PyRosetta is imported at package import time and is licensed "
                  "software; see docs/INSTALL.md.", file=sys.stderr)
            return None
        if os.path.isdir(os.path.join(root, "multistate_design")):
            sys.path.insert(0, root)
            try:
                import multistate_design as msd
                return msd
            except ImportError as second:
                if "pyrosetta" in str(second).lower():
                    print(f"\nerror: {second}", file=sys.stderr)
                    print("PyRosetta is imported at package import time and is licensed "
                          "software; see docs/INSTALL.md.", file=sys.stderr)
                else:
                    print(f"\nerror: could not import multistate_design from {root}: "
                          f"{second}", file=sys.stderr)
                return None
        print(f"\nerror: could not import multistate_design: {first}", file=sys.stderr)
        print(f"No package directory at {os.path.join(root, 'multistate_design')} "
              f"either. Install it, or run from a checkout.", file=sys.stderr)
        return None


def verify_outputs(job_folder, expected_rows=None):
    """Check that a completed generation left the artefacts it should have.

    Returns problems in the first generation's fixture files. The library checks
    generation completion; this additional example check verifies prepared inputs
    and first-generation score output. `expected_rows`, when given, is the population
    size each state's score file should carry.
    """
    problems = []
    states = os.path.join(job_folder, "input_states")
    if not os.path.isdir(states):
        problems.append(f"no prepared states directory at {states}")
    elif not [f for f in os.listdir(states) if f.endswith(".pdb")]:
        problems.append(f"no prepared state PDB in {states}")

    gen = os.path.join(job_folder, "001")
    if not os.path.isdir(gen):
        problems.append(f"no generation directory at {gen}")
        return problems

    inputs = os.path.join(gen, "input_files")
    if not os.path.isdir(inputs):
        problems.append(f"no input_files directory at {inputs}")
    else:
        # The exact names the library emits: `protocol.xml`, and one flags file per
        # state called `state_<NN>_flags` (plus `<NN>_apo_flags` when the apo energy is
        # enabled). An earlier version of this check looked for `*.flags`, which the
        # library never writes, so it would have failed every real run.
        xml = os.path.join(inputs, "protocol.xml")
        if not os.path.isfile(xml) or os.path.getsize(xml) == 0:
            problems.append(f"missing or empty protocol XML at {xml}")
        flags = [f for f in os.listdir(inputs)
                 if f.startswith("state_") and f.endswith("_flags")]
        if not flags:
            problems.append(
                f"no state flags file (state_NN_flags) in {inputs}; found "
                f"{sorted(os.listdir(inputs))}")
        for name in flags:
            if os.path.getsize(os.path.join(inputs, name)) == 0:
                problems.append(f"flags file is empty: {os.path.join(inputs, name)}")

    outputs = os.path.join(gen, "output_files")
    if not os.path.isdir(outputs):
        problems.append(f"no output_files directory at {outputs}")
        return problems
    # One `<NN>_population.out` per state is what the library writes.
    scored = [f for f in os.listdir(outputs) if f.endswith("_population.out")]
    if not scored:
        problems.append(
            f"no population score output (NN_population.out) in {outputs}; found "
            f"{sorted(os.listdir(outputs))}")
    for name in scored:
        path = os.path.join(outputs, name)
        if os.path.getsize(path) == 0:
            problems.append(f"score output is empty: {path}")
            continue
        header, rows, nonfinite = None, 0, 0
        with open(path, errors="replace") as fh:
            for line in fh:
                if not line.startswith("SCORE"):
                    continue
                fields = line.split()
                if header is None:
                    header = fields
                    continue
                rows += 1
                for value in fields[1:]:
                    try:
                        number = float(value)
                    except ValueError:
                        continue       # the description tag and any text column
                    if number != number or number in (float("inf"), float("-inf")):
                        nonfinite += 1
        if header is None:
            problems.append(f"score output carries no SCORE header: {path}")
            continue
        if rows == 0:
            problems.append(f"score output carries a header but no score rows: {path}")
        if expected_rows is not None and rows != expected_rows:
            problems.append(
                f"score output holds {rows} row(s), expected {expected_rows}: {path}")
        if nonfinite:
            problems.append(
                f"score output holds {nonfinite} non-finite value(s): {path}")
    return problems


def main(argv=None):
    args = parse_args(argv)
    problems = validate_inputs(args)
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 2

    describe(args)
    if args.dry_run:
        print("\ndry run: inputs validated, engine not invoked.")
        return 0

    msd = import_package()
    if msd is None:
        return 3

    os.makedirs(args.output_folder, exist_ok=True)

    design = msd.msd()
    # Declare the active chain when loading the state.
    design.addStateFromPDB(args.state, label="fixture",
                           params_files=args.params_file or None,
                           chains=[CHAIN])
    design.setNativeSequence(state_index=1)
    design.setMutatablePositions(MUTABLE_POSITIONS, CHAIN)
    # Seed the population with one single-substitution variant per mutable position.
    design.addSequencesFromMutations(
        [[(pos, alphabet[1])] for pos, alphabet in sorted(MUTABLE_POSITIONS.items())],
        CHAIN)

    # Relax the region around the mutable residues; apo-state scoring is disabled.
    protocol = msd.xmlProtocols.relaxAroundResidues(
        sorted(MUTABLE_POSITIONS),
        [CHAIN],
        relax_cycles=args.relax_cycles,
        calculate_apo_energy=False,
    )

    ga = msd.geneticAlgorithm(
        design,
        objectives=[("total_score", 1)],
        job_folder=os.path.join(args.output_folder, "GA"),
        population_size=args.population_size,
        mutation_rate=args.mutation_rate,
        iterations=args.iterations,
        bias_type="max_energy",
        xml_protocol=protocol,
        calculate_apo_energy=False,
        seed=args.seed,
        rosetta_seed=args.rosetta_seed,
    )
    ga.runGeneticAlgorithm(parallelization=args.parallelization, cpus=args.cpus,
                           executable=args.executable)

    # Verify the expected score output before reporting completion.
    problems = verify_outputs(os.path.join(args.output_folder, "GA"),
                              expected_rows=args.population_size)
    if problems:
        print("\nthe run returned, but its outputs are missing or empty:",
              file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        print("NOT reporting success.", file=sys.stderr)
        return 4

    print(f"\nfinished; first-generation fixture outputs verified under {args.output_folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
