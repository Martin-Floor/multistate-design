# Installation

## Requirements

Use a Python environment compatible with your PyRosetta installation. The genetic-algorithm workflow requires:

| Component | Purpose |
|---|---|
| NumPy, pandas, SciPy and Biopython | Sequence, structure and numerical data processing |
| PyRosetta | Structure preparation and modelling interfaces; required for any structural calculation. **Not** required to import the package or to read saved scores |
| Rosetta | Structural calculations launched by the genetic algorithm |
| Slurm or MPI | Only for the `slurm` and `mpirun` launchers. The `serial` launcher needs neither |

Rosetta and PyRosetta are distributed separately. Obtain the builds and licences appropriate for your intended use from their official sources: [PyRosetta](https://www.pyrosetta.org/downloads) and [RosettaCommons](https://www.rosettacommons.org/software/license-and-download). The Rosetta database, executable and any licensed components are supplied by your own installation.

Additional tools are used by particular workflows:

| Tool | Workflow |
|---|---|
| MAFFT | Sequence alignment helpers |
| NetSolP | Sequence-level `netsolp` objective; install NetSolP and its model separately |
| Matplotlib | Enables the package's analysis interface |
| Schrödinger | `multistate_design/scripts/prepareForSiteMap.py` |

## Python environment

For structural calculations, install PyRosetta in the chosen environment. To install the package for either structural calculations or saved-score reading, run:

```bash
python -m pip install .
python -c "import multistate_design; print('multistate_design imported')"
```

The file [`constraints-tested.txt`](../constraints-tested.txt) records the package versions present in the environment used for the engine demonstration. To request those Python dependency versions during installation, use:

```bash
python -m pip install -c constraints-tested.txt .
```

These constraints record the dependencies of the tested environment; they are not a verified clean-install lockfile. The Python versions demonstrated for software tests and structural scoring are listed below; the metadata's declared Python range has not been validated in full.

## Reading saved scores without the engine

The package imports without PyRosetta, and the saved-score reader is available immediately:

```python
from multistate_design import readScoreFile

scores = readScoreFile("GA/001/output_files/01_population.out",
                       keep_duplicate_rows=True, normalise_total_score=True)
```

`keep_duplicate_rows=True` preserves distinct records whose score vectors are equal.
`normalise_total_score=True` accepts a score file whose total column is named `score` rather
than `total_score`; an explicit `total_score` always takes precedence. Existing callers with PyRosetta installed can also import the same function from `multistate_design._analysis`.

Structural calculations require PyRosetta. Accessing the structural API without PyRosetta raises `ModuleNotFoundError` naming the dependency, chained to the original import error.

## Resuming an interrupted run

The library inspects existing generation directories and resumes after the last finished
generation. The reproducibility scope is:

- **Reproduced**: the identities, completion decisions, state-energy association, objective
  association and non-dominated ranking of the generations already on disk. These read saved
  files and draw no random numbers.
- **Not reproduced**: the random draws an uninterrupted run would have made in generations
  *after* the interruption. The genetic algorithm's RNG is seeded once when the object is
  built, so a resumed process restarts that stream rather than continuing it. A resumed run is
  therefore a valid continuation, but it is not bitwise identical to the uninterrupted run it
  replaces.

## Structural calculations

Pass `executable` explicitly to `runGeneticAlgorithm`, using the Rosetta command appropriate for the environment. The specified command is used for both bound-state and apo-state calculations.

`serial` requires an explicit executable. The `slurm` and `mpirun` launchers retain the following MareNostrum-specific fallback for calls that omit the executable:

```
bsc_singularity exec rosetta-v3.14.sif rosetta_scripts.mpi.linuxgccrelease
```

Specify the executable command appropriate for your host rather than relying on this cluster-specific fallback.

The `parallelization` argument selects the launcher:

| Mode | Command prefix |
|---|---|
| `slurm` | `srun` |
| `mpirun` | `mpirun -np <cpus> --host localhost:<cpus>` |
| `serial` | none; the executable is run directly |

Direct `serial` execution requires `cpus=1` and does not require Slurm or MPI.

These are the commands the library constructs. They are covered by tests that use fixture executables, which establish the argument construction, exit-status handling and path quoting. Launcher tests establish software behaviour using fixture executables; operation with a particular Slurm or MPI installation depends on the target host. Match the Rosetta build to the MPI implementation and the launcher available on the host. Run from the repository root with a new relative job directory; create its parent directory first. For a continuation, the library inspects existing generation directories.

For a single-task Slurm allocation with the non-MPI Rosetta 3.14 container, set `SLURM_MPI_TYPE=none`. Adapt the path to your installation:

```bash
export SLURM_MPI_TYPE=none
python examples/run_minimal_design.py \
    --executable "singularity exec /path/to/rosetta-v3.14.sif rosetta_scripts.linuxgccrelease" \
    --parallelization slurm --cpus 1 \
    --seed 1234 --rosetta-seed 5678 \
    --population-size 4 --iterations 1 --relax-cycles 1 \
    --output-folder examples/output/minimal
```

The single-task Slurm configuration above completed on MareNostrum 5. For an MPI build, verify compatibility with your host launcher before starting a design.

## Validation and tested environments

The following environments have been used for automated software tests and a structural scoring demonstration.

| Check | Environment and scope |
|---|---|
| Automated tests | CPython 3.10.22 on Linux, with stand-ins for PyRosetta and `pkg_resources` in the test environment. Ranking, selection, mutation, recombination, score association and example configuration were exercised. |
| Structural calculation | CPython 3.12.3, NumPy 2.1.0, pandas 2.2.3, SciPy 1.14.1, Biopython 1.84, setuptools 75.1.0, PyRosetta 2025.24 and Rosetta 3.14 on MareNostrum 5, using Slurm and the non-MPI executable. |

The structural demonstration evaluated four sequences of the synthetic six-residue peptide with two mutable positions in a single state and generation, producing prepared structures, protocol XML, flags and finite model scores. Its source revision was `74e44fda56e42ad43da68c6dd7869343711e02d7`. Parent selection, multistate score association and subsequent ranking changes were assessed in software tests; the structural-engine evidence is limited to that single-state scoring run. The two-state example has been checked in dry-run mode.

Completion, resume and saved-run analysis checks were also tested under CPython 3.12.14 with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and Biopython 1.88, using controlled launcher failures and shuffled or tied score records. The offline test suite exercises the algorithm and file handling with test stand-ins; the current package also passed isolated wheel and source-distribution installations under CPython 3.10, with PyRosetta absent and no stand-ins, verifying engine-free import and score reading. The earlier structural-engine demonstration described above used a separate source revision.

To run the software tests, install the test dependencies:

```bash
python -m pip install -e ".[tests]"
python -m pytest tests/ -v
```

Run the minimal example separately to check structural scoring in your licensed environment.
