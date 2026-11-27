# multistate_design

Protein engineering often requires improving one property while preserving another, or favouring a functional structural configuration over an alternative. `multistate_design` is a Python library for exploring these trade-offs through multi-objective sequence optimisation with a genetic algorithm.

A design combines structural models, a library of allowed amino-acid substitutions and scoring objectives. A structural state represents a protein conformation, complex or ligand arrangement. To favour a desired configuration over an alternative, the algorithm minimises the scores of positive states and maximises those of negative states. Single-state designs can also combine structural scores with sequence-derived criteria, such as Potts-model energy. The algorithm ranks candidates across the objectives and selects parents for recombination and mutation.

The library was used in *Multi-objective Engineering of Trimethylamine Monooxygenase for Improved Thermostability and Cofactor Use*. The first design campaign used Rosetta scores to favour the nicotinamide-facing NADH orientation over the alternative adenine-facing orientation. Subsequent campaigns sought to improve thermal resistance while preserving cofactor compatibility, first through Rosetta optimisation with a conservation-restricted mutation library, then through joint Rosetta and evolutionary Potts-model optimisation with a broader library. Protein language model (ESM-2) scores informed candidate selection after the third optimisation campaign.

## Getting started

Install the library from a checkout:

```bash
python -m pip install .
```

Saved Rosetta scores can be read without PyRosetta using `from multistate_design import readScoreFile`. Structural calculations require PyRosetta and a compatible Rosetta executable, run directly or through Slurm or MPI. See the [installation guide](docs/INSTALL.md) for dependencies, licences and execution settings.

The minimal example uses a synthetic six-residue peptide with two mutable positions. Run the following command from the repository root to inspect the design configuration:

```bash
python examples/run_minimal_design.py --dry-run \
    --executable rosetta_scripts.linuxgccrelease \
    --parallelization slurm --cpus 1 \
    --seed 1234 --rosetta-seed 5678
```

For an engine run, follow the [minimal single-state example](examples/README.md#minimal-single-state-design).

## Designing a protein

The documented genetic-algorithm workflows use chain A as the single active design chain. For multiple states, configure structural objectives; for a single state, Potts-model energies or NetSolP solubility or usability predictions can also be included. Start with compatible structural models and define the allowed substitutions before selecting a modelling protocol and the optimisation objectives.

The documented examples and validation define the supported workflows for this version. Auxiliary alignment and XML-building utilities are outside that support scope. The internal module `multistate_design/_biases.py` is not exposed by the package API; direct import raises `NameError`.

- [Optimisation method](docs/METHOD.md): input requirements, score definitions, sequence generation, ranking and parent selection.
- [Example workflows](examples/README.md): single-state and two-state command-line designs, a Python API example and output files.
- [Validation and tested environments](docs/INSTALL.md#validation-and-tested-environments): software tests and a structural scoring demonstration.
- [Changes to the software](CHANGELOG.md): implementation changes and source provenance.

## Python API example

This example prepares a positive and a negative state, specifies the mutation library and relaxes the regions around the mutable residues. Use models of the same protein with alanine at position 36 and aspartate at position 201 in chain A; follow the [residue-numbering requirements](docs/METHOD.md#input-structures-and-numbering). The four-member, one-generation configuration illustrates structural scoring. Increase the number of generations to include parent selection.

```python
import multistate_design as msd

# Define the states and the reference sequence.
design = msd.msd()
design.addStateFromPDB("state_1.pdb", label="positive", chains=["A"])
design.addStateFromPDB("state_2.pdb", label="negative", negative_state=True, chains=["A"])
design.setNativeSequence(state_index=1)

# Define the mutation library and starting sequences.
design.setMutatablePositions({36: ["A", "S", "T"], 201: ["D", "E", "N"]}, "A")
design.addStateSequence(1)
design.addSequencesFromMutations([[(36, "S")], [(201, "E")]], "A")

# Define the structural relaxation protocol.
protocol = msd.xmlProtocols.relaxAroundResidues(
    [36, 201], ["A"], relax_cycles=1, calculate_apo_energy=False
)

# Configure the genetic algorithm and both random seeds.
ga = msd.geneticAlgorithm(
    design,
    objectives=[("total_score", 1), ("total_score", 2)],
    job_folder="GA",
    population_size=4,
    mutation_rate=0.3,
    iterations=1,
    bias_type="max_energy",
    xml_protocol=protocol,
    calculate_apo_energy=False,
    seed=1234,
    rosetta_seed=5678,
)

# Within a suitable Slurm allocation, use the Rosetta command for your environment.
ga.runGeneticAlgorithm(
    parallelization="slurm",
    cpus=1,
    executable="rosetta_scripts.linuxgccrelease",
)
```

For structures containing ligands that require residue parameters, supply `params_files` to `addStateFromPDB`. Adapt the mutation library, relaxation protocol and score terms to the design. Use a Rosetta command compatible with your [launcher](docs/INSTALL.md#structural-calculations).

## Licence and citation

This software is licensed under the GNU General Public License v3.0 only (`GPL-3.0-only`); the full text is in [LICENSE](LICENSE). External software, including Rosetta and PyRosetta, is obtained separately and remains subject to its own licence terms.

Copyright © 2026 Martin Floor

When citing the software, identify the version used and refer to [CITATION.cff](CITATION.cff).
