# Changes to the research software

## Implementation and usability

- Structural and Potts/NetSolP scores are associated by recorded sequence identifiers, independent of row order. Generation completion checks, resumed energy loading and saved-run analysis retain distinct sequences with identical scores. Saved-run analysis associates amino-acid sequences and sequence-level scores by identifier. Rosetta output carrying `score` rather than `total_score` is supported in these workflows.
- Structural commands stop on failure. Completion checks validate the required state and apo records; partial or inconsistent outputs are preserved and reported for inspection.
- Parent selection counts distinct sequence labels and reports infeasible quotas or stalled selection. Score filters can be used without a distance filter, and dynamic filtering has a termination check.
- Both random seeds are validated before engine initialisation. Mutation-count reversion uses NumPy's random-choice function.
- The full-relaxation protocol accepts an optional move-map factory. Parent flags are assigned independently of output verbosity.
- Saved Rosetta scores can be read without PyRosetta. Packaged helper scripts use Python's standard-library resource interface. Structural commands support direct serial execution in addition to Slurm and MPI.
- The library includes configurable examples, installation instructions and regression tests.
- Source distributions include the documentation, examples, synthetic fixture and complete test suite.

The strict-dominance definition and fixed Boltzmann `KT=1.2` are retained.

## Source provenance

The changes above are relative to source revision `9a4f99090d621c09d64fd1a5bd03debf65f2beaa`. The [source integrity checks](tests/baseline/README.md) retain reference digests from that revision; the public repository starts with the version 0.1.0 release. See [tested environments](docs/INSTALL.md#validation-and-tested-environments) for the scope of the structural demonstration and software tests.
