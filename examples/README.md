# Example workflows

The examples illustrate how to configure a design, specify a mutation library and select a structural relaxation protocol. Run the commands from the repository root. Both drivers offer `--dry-run` to check arguments and input paths and report the configuration before loading structures or executing Rosetta.

## Minimal single-state design

`run_minimal_design.py` uses a synthetic six-residue poly-alanine peptide, with mutable residues at positions 3 and 5 of chain A. The default population contains four sequences and is evaluated for one generation. The mutation rate of 0.3 is chosen for this small illustration.

```bash
python examples/run_minimal_design.py --dry-run \
    --executable rosetta_scripts.linuxgccrelease \
    --parallelization slurm --cpus 1 \
    --seed 1234 --rosetta-seed 5678
```

To execute the calculation, follow the [installation and launcher instructions](../docs/INSTALL.md#structural-calculations), supply your Rosetta command and omit `--dry-run`. The library checks each generation's required outputs. The driver additionally checks the prepared input and first-generation fixture score files before reporting completion.

For the default output folder, the principal files are:

| File or directory | Contents |
|---|---|
| `examples/output/minimal/GA/input_states/` | Prepared structural state |
| `examples/output/minimal/GA/001/input_files/` | Protocol XML, Rosetta flags and population input |
| `examples/output/minimal/GA/001/output_files/` | Scored structural output |
| `examples/output/minimal/GA/001/iteration_data.csv` | Sequence and generation records |

## Two-state design

`run_study_style_design.py` configures one positive and one negative state. Its `--objectives` argument accepts comma-separated structural score terms applied to both states, minimised in the positive state and maximised in the negative state. Supply compatible models of the same protein and an explicit mutation library for chain A, following the [residue-numbering requirements](../docs/METHOD.md#input-structures-and-numbering).

The following configuration example creates a small mutation library for the synthetic peptide and uses the same structure in both roles. It illustrates argument setup only.

```bash
mkdir -p examples/output
cat > examples/output/ala6_mutations.json <<'JSON'
{"3": ["A", "S", "T"], "5": ["A", "D", "N"]}
JSON

python examples/run_study_style_design.py --dry-run \
    --positive-state examples/fixtures/ala6.pdb \
    --negative-state examples/fixtures/ala6.pdb \
    --chain A --mutable-positions examples/output/ala6_mutations.json \
    --executable rosetta_scripts.linuxgccrelease \
    --parallelization slurm --cpus 1 \
    --seed 1234 --rosetta-seed 5678 \
    --population-size 4 --iterations 1 --mutation-rate 0.3 --relax-cycles 1 \
    --job-folder examples/output/study \
    --protocol relax-around-residues --target-residues 3,5 --no-apo-energy
```

For an actual design, replace the structures and adapt the mutation library, relaxation targets, structural score terms and computational settings. Use a new relative job directory with an existing parent directory. Follow the [launcher instructions](../docs/INSTALL.md#structural-calculations) for execution; the [tested environments](../docs/INSTALL.md#validation-and-tested-environments) describe the scope of the examples tested with the engine.

For a ligand-based design, use `--protocol relax-around-ligand --ligand-chain <chain>` with structures containing the relevant ligand. Supply a directory of Rosetta parameter files using `--params-folder` when required. With apo-state scoring enabled, the protocol must provide an apo script.

`--mutable-positions` accepts a path to a JSON file mapping PDB residue numbers to allowed amino acids, for example:

```json
{"65": ["S", "A", "G", "C"], "67": ["Y", "I"]}
```

## Python API example
See the [Python API example in the repository README](../README.md#python-api-example).

## Run records

Each run writes its prepared structures to `input_states/` under the job folder. Numbered generation directories contain the inputs, Rosetta output and population records. Preserve the initial structures, mutation library, protocol, settings, software versions, both seeds and the mapping between sequence labels and amino-acid sequences with the run outputs.

The study-associated script [`runMSD_example.py`](../multistate_design/scripts/runMSD_example.py) provides a reference configuration for the trimethylamine monooxygenase study. It requires the original study inputs and adaptation to the current API. The examples above illustrate new designs.

## Synthetic structure

[`fixtures/ala6.pdb`](fixtures/ala6.pdb) is an extended poly-alanine peptide generated from ideal bond lengths and angles by [`fixtures/make_fixture.py`](fixtures/make_fixture.py). Regenerate it with:

```bash
python examples/fixtures/make_fixture.py
```

The generator produces the same PDB file, as checked by the example regression tests.
