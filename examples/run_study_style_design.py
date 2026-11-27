#!/usr/bin/env python3
"""Configure a generic two-state design from user-supplied structures and settings.

The driver uses one positive and one negative structural state, with optional
ligand parameter files and a position-specific mutation library. Choose relaxation
around a ligand chain or around named residues. The configuration can be inspected
with --dry-run before importing the package.

See examples/README.md for example commands. The study-associated historical script
is retained separately; this driver requires its own scientific inputs and is not
a replay of a published design campaign.
"""
import argparse
import json
import os
import sys


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Configure a two-state protein sequence design.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--positive-state", required=True,
                   help="PDB structure for the positive state (minimise scores)")
    p.add_argument("--negative-state", required=True,
                   help="PDB structure for the negative state (maximise scores)")
    p.add_argument("--positive-label", default="positive")
    p.add_argument("--negative-label", default="negative")
    p.add_argument("--job-folder", required=True, help="relative job directory with an existing parent directory")
    p.add_argument("--seed", type=int, required=True,
                   help="genetic-algorithm RNG seed (required)")
    p.add_argument("--rosetta-seed", type=int, required=True,
                   help="Rosetta seed, passed as -constant_seed true -jran (required)")
    p.add_argument("--executable", required=True,
                   help="Rosetta scripts command on this machine")
    p.add_argument("--params-folder", default=None,
                   help="directory containing Rosetta .params files")
    p.add_argument("--mutable-positions", default=None,
                   help="JSON file mapping PDB residue numbers to allowed amino acids; "
                        "required for a structural calculation")
    p.add_argument("--chain", default="A",
                   help="active design chain; use A for genetic-algorithm parent selection")
    p.add_argument("--objectives", default="total_score",
                   help="comma-separated structural score terms; applied to both states")
    p.add_argument("--population-size", type=int, default=100)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--mutation-rate", type=float, default=0.005)
    p.add_argument("--max-mutations", type=int, default=None)
    p.add_argument("--bias-type", default="max_energy",
                   choices=("max_energy", "boltzmann", "crowding"))
    p.add_argument("--protocol", choices=("relax-around-ligand", "relax-around-residues"),
                   default="relax-around-ligand",
                   help="structural relaxation protocol")
    p.add_argument("--ligand-chain", default=None,
                   help="chain of the ligand; required by --protocol "
                        "relax-around-ligand")
    p.add_argument("--target-residues", default=None,
                   help="comma-separated PDB residue indexes to relax around; "
                        "required by --protocol relax-around-residues")
    p.add_argument("--relax-cycles", type=int, default=5)
    p.add_argument("--neighbour-distance", type=float, default=12.0,
                   help="relax-around-ligand only: shell around the ligand")
    p.add_argument("--no-apo-energy", action="store_true",
                   help="disable the apo-state energy calculation; when it is enabled "
                        "the protocol must also provide an 'apo' script")
    p.add_argument("--parallelization", choices=("slurm", "mpirun", "serial"), default="mpirun",
                   help="execution launcher")
    p.add_argument("--cpus", type=int, default=1)
    p.add_argument("--dry-run", action="store_true",
                   help="check arguments and input paths and report the configuration without loading structures")
    return p.parse_args(argv)


def collect_params(folder):
    """Collect Rosetta parameter files from the specified directory."""
    if folder is None:
        return None
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"params folder not found: {folder}")
    found = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                   if f.endswith(".params"))
    if not found:
        raise FileNotFoundError(f"no .params files in: {folder}")
    return found


# The twenty canonical amino acids. `str.isalpha()` is not a sufficient check: it
# accepts B, J, O, U, X and Z, which are not residues a mutation library can request.
CANONICAL_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def load_mutable_positions(path):
    if path is None:
        return None
    with open(path) as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: expected a non-empty object of position -> residues")
    out = {}
    for key, residues in raw.items():
        try:
            pos = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"{path}: position key {key!r} is not an integer")
        if pos < 1:
            raise ValueError(f"{path}: position {pos} is not a positive PDB index")
        if not isinstance(residues, list) or not residues:
            raise ValueError(f"{path}: position {pos} has no list of allowed residues")
        bad = [r for r in residues
               if not isinstance(r, str) or len(r) != 1
               or r.upper() not in CANONICAL_AMINO_ACIDS]
        if bad:
            raise ValueError(
                f"{path}: position {pos} lists {bad}, which are not canonical "
                f"single-letter amino acids")
        upper = [r.upper() for r in residues]
        if len(set(upper)) != len(upper):
            raise ValueError(f"{path}: position {pos} repeats a residue: {upper}")
        out[pos] = upper
    return out


def validate(args):
    problems = []
    for label, path in (("--positive-state", args.positive_state),
                        ("--negative-state", args.negative_state)):
        if not os.path.isfile(path):
            problems.append(f"{label} not found: {path}")
    if args.mutable_positions and not os.path.isfile(args.mutable_positions):
        problems.append(f"--mutable-positions not found: {args.mutable_positions}")
    if args.cpus < 1:
        problems.append(f"--cpus must be at least 1, got {args.cpus}")
    elif args.parallelization == "serial" and args.cpus != 1:
        problems.append("--parallelization serial requires --cpus 1")
    if not args.executable.strip():
        problems.append("--executable must be a non-empty command")
    if args.population_size < 2:
        problems.append(f"--population-size must be at least 2, got {args.population_size}")
    if args.max_mutations is not None and args.max_mutations < 1:
        problems.append(f"--max-mutations must be positive, got {args.max_mutations}")
    if not 0.0 <= args.mutation_rate <= 1.0:
        problems.append(f"--mutation-rate must be in [0, 1], got {args.mutation_rate}")
    if args.relax_cycles < 1:
        problems.append(f"--relax-cycles must be at least 1, got {args.relax_cycles}")
    if args.iterations < 1:
        problems.append(f"--iterations must be at least 1, got {args.iterations}")
    if not args.objectives.strip():
        problems.append("--objectives is empty")
    parent = os.path.dirname(os.path.abspath(args.job_folder)) or "."
    probe = os.path.abspath(args.job_folder)
    while not os.path.exists(probe):
        nxt = os.path.dirname(probe)
        if nxt == probe:
            break
        probe = nxt
    if not os.path.isdir(probe):
        problems.append(f"--job-folder is not under a directory: {probe}")
    elif not os.access(probe, os.W_OK):
        problems.append(f"no write permission under: {probe}")
    if args.protocol == "relax-around-ligand" and not args.ligand_chain:
        problems.append("--ligand-chain is required with "
                        "--protocol relax-around-ligand")
    if args.protocol == "relax-around-residues":
        if not args.target_residues:
            problems.append("--target-residues is required with "
                            "--protocol relax-around-residues")
        else:
            bad = [t for t in args.target_residues.split(",") if not t.strip().isdigit()]
            if bad:
                problems.append(f"--target-residues must be integers, got {bad}")
    return problems


def main(argv=None):
    args = parse_args(argv)
    problems = validate(args)
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 2
    try:
        params = collect_params(args.params_folder)
        mutable = load_mutable_positions(args.mutable_positions)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    objectives = [(o.strip(), state) for state in (1, 2)
                  for o in args.objectives.split(",") if o.strip()]

    print("multistate_design two-state design")
    print(f"  positive state (minimised) : {args.positive_state} [{args.positive_label}]")
    print(f"  negative state (maximised) : {args.negative_state} [{args.negative_label}]")
    print(f"  params files               : {params if params else 'none'}")
    print(f"  mutable positions          : "
          f"{len(mutable) if mutable else 'not supplied (required for execution)'}")
    print(f"  objectives                 : {objectives}")
    print(f"  population / iterations    : {args.population_size} / {args.iterations}")
    print(f"  mutation rate              : {args.mutation_rate}")
    print(f"  max mutations              : {args.max_mutations}")
    print(f"  bias type                  : {args.bias_type}")
    print(f"  GA seed / Rosetta seed     : {args.seed} / {args.rosetta_seed}")
    print(f"  launcher                   : {args.parallelization}, {args.cpus} cpu(s)")
    print(f"  executable                 : {args.executable}")
    print(f"  protocol                   : {args.protocol}, "
          f"{args.relax_cycles} relax cycle(s)")
    print(f"  apo energy                 : "
          f"{'disabled' if args.no_apo_energy else 'enabled (needs an apo script)'}")
    print(f"  job folder                 : {args.job_folder}")
    print("  NOTE: this is not a reproduction of any published campaign.")

    if args.dry_run:
        print("\ndry run: inputs validated, engine not invoked.")
        return 0

    # Support both an installed package and a checkout.
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        import multistate_design as msd
    except ImportError as exc:
        if "pyrosetta" not in str(exc).lower() and os.path.isdir(
                os.path.join(_root, "multistate_design")):
            sys.path.insert(0, _root)
            try:
                import multistate_design as msd
            except ImportError as exc2:
                print(f"\nerror: could not import multistate_design: {exc2}",
                      file=sys.stderr)
                if "pyrosetta" in str(exc2).lower():
                    print("PyRosetta is imported at package import time and is licensed "
                          "software; see docs/INSTALL.md.", file=sys.stderr)
                return 3
        else:
            print(f"\nerror: could not import multistate_design: {exc}", file=sys.stderr)
            if "pyrosetta" in str(exc).lower():
                print("PyRosetta is imported at package import time and is licensed "
                      "software; see docs/INSTALL.md.", file=sys.stderr)
            return 3

    design = msd.msd()
    # Use the same active chain in both structural states.
    design.addStateFromPDB(args.positive_state, params_files=params,
                           label=args.positive_label, chains=[args.chain])
    design.addStateFromPDB(args.negative_state, params_files=params,
                           label=args.negative_label, negative_state=True,
                           chains=[args.chain])
    design.addStateSequence(1)
    if mutable:
        design.setMutatablePositions(mutable, args.chain)

    # Configure the structural protocol, including apo-state scoring if requested.
    apo = not args.no_apo_energy
    if args.protocol == "relax-around-ligand":
        protocol = msd.xmlProtocols.relaxAroundLigand(
            args.ligand_chain, [args.chain], relax_cycles=args.relax_cycles,
            neighbour_distance=args.neighbour_distance, calculate_apo_energy=apo)
    else:
        protocol = msd.xmlProtocols.relaxAroundResidues(
            [int(t) for t in args.target_residues.split(",")], [args.chain],
            relax_cycles=args.relax_cycles, calculate_apo_energy=apo)

    ga = msd.geneticAlgorithm(
        design,
        objectives=objectives,
        job_folder=args.job_folder,
        population_size=args.population_size,
        mutation_rate=args.mutation_rate,
        iterations=args.iterations,
        bias_type=args.bias_type,
        max_mutations=args.max_mutations,
        xml_protocol=protocol,
        calculate_apo_energy=apo,
        seed=args.seed,
        rosetta_seed=args.rosetta_seed,
    )
    ga.runGeneticAlgorithm(parallelization=args.parallelization, cpus=args.cpus,
                           executable=args.executable)
    print(f"\nfinished; output under {args.job_folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
