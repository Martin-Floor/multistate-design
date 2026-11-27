# Optimisation method

## Design problem and objectives

A design comprises one or more structural models of a protein, a reference sequence, a mutation library and a set of objectives. A positive structural state represents a desired configuration and a negative state an alternative to disfavour. Specify a structural objective as a score term and state index, for example `("total_score", 1)`. Positive-state scores are minimised and negative-state scores maximised. These are computational design criteria; experimental stability, binding and activity are assessed separately.

Configure structural objectives for multistate genetic-algorithm runs. Single-state runs can also include sequence-derived objectives. For a multistate comparison that includes sequence-level scores, use the lower-level score-table ranking routines; the genetic-algorithm constructor does not support that combination.

## Input structures and numbering

Use chain A as the sole active design chain; parent selection uses this chain. Place it first in each Rosetta pose and number its residues consecutively from 1, with corresponding residues across the input models. `setMutatablePositions` maps PDB residue numbers in the first state to Rosetta pose indices; mutation and `addSequencesFromMutations` use one-based positions in the chain sequence. The three numbering schemes must therefore agree at the mutable positions. Supply starting sequences of the reference length that respect the mutation library.

## Sequence-derived objectives

For a single-state design, a configuration such as `objectives=[("total_score", 1), "potts_energy"]` combines a structural score with a Potts-model energy. Supply the inferred fields and couplings as NumPy files (`potts_fields`, `potts_couplings`) and the aligned reference sequence as the string `potts_alignment`, including gaps. The ungapped reference must match sequence index 1 in the active chain's sequence pool.

For an alignment of length N, fields have shape `(21, N)` and couplings `(N, N, 21, 21)`. The amino-acid axes use `-ACDEFGHIKLMNPQRSTVWY`, with the gap at index zero. For amino-acid indices `a_i` at aligned positions `i`, the energy is minus the sum of `H[a_i, i]` over all positions, minus the sum of `E[i, j, a_i, a_j]` over all pairs `i < j`. Lower scores are preferred. Use parameters inferred and converted to these axis and sign conventions.

For NetSolP, include `"netsolp"` in the objectives, supply `netsolp_path` to the installation and choose `netsolp_prediction="S"` (solubility) or `"U"` (usability). These prediction scores are maximised.

## Design cycle

The algorithm starts from input sequences and generates a population by recombination and mutation. For each generation, Rosetta evaluates the candidates in the specified structural states using the chosen modelling protocol. Configured sequence-derived scores are calculated separately and associated with their candidate sequences. The objective scores and selection strategy determine the parents used to generate the following population. See [Sequence generation](#sequence-generation), [Ranking](#ranking) and [Parent selection](#parent-selection). The last generation is evaluated without selecting parents for a further generation.

## Sequence generation

- **Mutation library.** `setMutatablePositions` defines mutable residue positions and their permitted amino acids. A list of positions permits all 20 canonical amino acids at each position; a dictionary specifies a position-dependent alphabet. With the default `not_native_aa=False`, the native amino acid is added to a dictionary entry if absent.
- **Recombination.** A child is initialised from the reference sequence and inherits substitutions shared by both parents. At mutable positions where the parents differ, one parental residue is selected at random. These operations are shuffled and applied while respecting the mutation-count limit.
- **Mutation.** Each mutable position is sampled independently using `mutation_rate`. The new residue is selected from that position's alphabet, which may include the current residue. A mutation attempt therefore need not change the sequence.
- **Mutation-count limit.** `max_mutations` limits the number of substitutions relative to the reference sequence. If mutation produces more substitutions than allowed, the reversion step selects the required number of mutated positions and restores their native residues. This reversion step uses native residues independently of the mutation alphabet.

The generator checks candidates against the sequence pool to avoid repeated sequences. Choose a population size compatible with the accessible mutation library: generating new candidates can stall when too few distinct sequences are available. The initial population can exceed the requested size if more input sequences are supplied.

## Ranking

`assignNonDominatedRanks` partitions candidates into successive fronts using strict dominance. A candidate dominates another only if it is strictly more favourable in every objective, with the direction defined above. The undominated candidates form rank 1; removing that front and repeating the procedure gives the subsequent ranks.

For two minimised objectives, consider candidates with scores `(1, 2)`, `(1, 3)` and `(2, 4)`. The first two belong to rank 1 because they tie in one objective. The third belongs to rank 2 because both other candidates are strictly better in both objectives. This differs from the usual Pareto definition, which permits equality in some objectives provided at least one is strictly better. No weighted sum is used to define the fronts.

## Parent selection

`selectParentsByNonDominatedRank` ranks eligible sequences and selects a quota of distinct parents. The quota is the integer part of the requested percentage of the population size (50% by default). After the first iteration, selection reads the current and preceding generations' score records. Optional score and distance filters act on individual score records before ranking, retaining values strictly below their configured thresholds. Filters must preserve matching sequence identifiers in the structural states being compared (see [Score association](#score-association)).

Three selection strategies are available:

| Strategy | Selection rule |
|---|---|
| `max_energy` (default) | Within each front, select candidates in increasing `total_score` order inside an energy window above that front's minimum score for `max_energy_state` (state 1 by default). Start at a window of 10 Rosetta energy units by default. If more parents are required, widen the window by 1 unit after a productive pass through the fronts; when a pass adds no candidate, advance to the next eligible score boundary. |
| `boltzmann` | Use a score-derived acceptance weight `exp(-(E - Emin)/1.2)` within each front, using `total_score` from state 1. The best score in each front has weight 1. Acceptance is attempted on score rows; in a multistate table an unselected sequence may receive more than one attempt in a pass. The temperature parameter used in this calculation is fixed at `KT=1.2`; the selection procedure does not apply an annealing schedule. |
| `crowding` | Select fronts in rank order and favour candidates with smaller crowding values within a front when only part of it is needed. The value is the sum of reciprocal non-zero Euclidean distances to other candidates in unscaled objective space. For each objective, the first candidate in the favourably sorted order is assigned zero crowding; tied best values do not all automatically receive zero. |

All three strategies count distinct parent labels. Selection reports infeasible quotas, missing bias states, invalid scores and failure to reach the target within its iteration bounds.

### Optional filtering in the ranking API

The lower-level ranking function also offers `dynamic_filters=True`: it can increase the most restrictive threshold in steps of `filter_incr` (default 0.5) until the number of retained rows exceeds the requested parent count, subject to its termination checks. The regular generation-selection call in `runGeneticAlgorithm` uses static thresholds. Use dynamic filtering through the lower-level ranking function.

## Score association

Rosetta score tables use `total_score` for the total structural score; when an output file contains only the alternative `score` column, the GA and saved-run analysis read that value as `total_score`. If both columns are present, the explicit `total_score` is retained. The standalone score reader offers this behaviour through `normalise_total_score=True`; its defaults remain unchanged.

Ranking uses one score record per `(Iteration, Sequence, State)` combination. The structural states selected for comparison must contain the same `(Iteration, Sequence)` identities. Their scores are aligned by these identities regardless of row order. Repeated or mismatched keys and non-numeric or non-finite objective values are rejected. Sequence labels must be unique across the iterations included in a ranking operation.

Sequence-level values are associated by the `Chain` and `Index` columns of each Potts or NetSolP CSV; `Index` is the numeric suffix of the structural sequence label (for example, `sequence_00042` corresponds to index 42). A per-chain CSV must contain each expected identifier exactly once and no additional identifiers. The identifiers, rather than amino-acid strings, establish record correspondence; preserve the identifier-to-sequence mapping with the scores. Sequence-level scores are checked for consistency across structural states and reduced to a single value for each sequence and chain before ranking.

Distinct sequences with identical score vectors are retained by `geneticAlgorithm.readIterationScores`, generation completion checks, resumed energy loading and `analyseGeneticAlgorithm.readScores`. Saved-run analysis also associates amino-acid sequences and sequence-level CSV values by recorded identifiers. The lower-level `readScoreFile` function retains its default duplicate-row removal; use `keep_duplicate_rows=True` to preserve all score rows when calling it directly. Protocols producing several models for the same sequence and state require an explicit choice of the record to use before ranking.

Saved-run identity checks apply when rebuilding a table with a new output path or `overwrite=True`; an existing cached CSV is loaded as stored. Identity inconsistencies raise an error even when `omit_failed=True`.

## Completion and continuation

Each structural command must succeed before the run continues. Generation completion checks require matching model identities for every configured state and, when requested, matching apo records. Existing incomplete or inconsistent output files are preserved and reported with an error. Inspect and explicitly recover the affected generation before continuing; the completion check does not delete questionable output or silently restart it.

## Random seeds

`seed` initialises the Python random-number generator used in recombination, mutation and stochastic selection. The separate mutation-count reversion step uses NumPy and reseeds it with the same `seed` before choosing the positions to revert. `rosetta_seed` is supplied to Rosetta through `-constant_seed true -jran <seed>`. Both seeds must be specified; record them alongside the input data and protocol. Structural results may depend on the Rosetta build, platform and execution environment even when the same seeds are used.
