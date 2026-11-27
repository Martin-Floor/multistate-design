import datetime

from ._silentfile import silent
from ._sequence import msdSequence
from . import rosettaScripts as rs
from ._objectives import compute
from pyrosetta import *
import random
import shutil
import os
import pandas as pd
import numpy as np
from math import floor
from ._analysis import readScoreFile
import subprocess

from ._launcher import (launcher_prefix as _launcher_prefix, quote_path as _quote_path,
                        resolve_executable as _resolve_executable,
                        validate_output_directory as _validate_output_directory)
import logging

class geneticAlgorithm():

    """Explore protein sequence space with a multi-objective genetic algorithm.

    Evaluate candidate sequences in the configured structural states, rank them
    using the requested objectives, and select parents for recombination and
    mutation. Use chain A as the active design chain. See docs/METHOD.md for
    objective conventions, input requirements and the supported workflows.
    """

    def __init__(self, msd, objectives='total_score', job_folder='GA', population_size=100, mutation_rate=0.005,
                 xml_protocol=None, iterations=100, bias_type='max_energy', elites_fraction=0.00, max_mutations=None,
                 KT_min=0.5, KT_update=10, seed=None, debug=False, distances=None, distances_thresholds=None,
                 rosetta_seed=None, calculate_apo_energy=True, netsolp_path=None, netsolp_model='ESM1b',
                 netsolp_prediction='U', sugars=False, silent_input=True, cst_files=None, filters=None,
                 sitemap_residues=None, sitemap_states=None, dynamic_filters=False, potts_fields=None,
                 potts_couplings=None, potts_alignment=None, stability_metrics=False):
        """Configure the genetic algorithm for an msd design.

        msd supplies structural states, their optimisation directions, the
        reference sequence, starting population and mutation library. Structural
        objectives may be supplied as score names (expanded over states) or
        (score term, state index) pairs. Use sequence-level objective names
        such as potts_energy and netsolp in single-state GA configurations.

        The population size, mutation rate, mutation-count limit and number of
        generations control sequence exploration. Both seed and rosetta_seed
        are required. Filters are (score column, upper threshold) pairs.
        Supply the Rosetta protocol and any inputs required by the objectives;
        see docs/METHOD.md and examples/README.md for configuration details.
        """
        # The two-state minimum is disabled to permit single-state designs.
        """
        # Check that at least two states are defined
        if msd.n_states < 2:
            error_message = 'The number of defined states must be equal or higher '
            error_message += 'to 2. Please check that you have set up your MSD class'
            error_message += 'correctly before passing it to the geneticAlgorithm() class'
            raise ValueError(error_message)
        """

        # Define class attributes
        self.msd = msd
        self.folders = {}
        self.folders['job'] = job_folder
        self.folders['input'] = job_folder+'/input_states'
        if cst_files != None:
            self.folders['cst_files'] = job_folder+'/cst_files'
        self.iteration_data = {}
        self.mutated_iteration = {}
        self.iteration_data_file = {}
        self.current_iteration = 1  # Start at first iteration
        self.elites_fraction = elites_fraction
        self.population_size = population_size
        self.iterations = iterations
        self.bias_type = bias_type
        self.KT_min = KT_min
        self.KT_update = KT_update
        self.objectives = []
        self.filter_distances = distances
        self.filter_distances_thresholds = distances_thresholds
        self.filters = filters
        if rosetta_seed is None:
            raise ValueError("rosetta_seed is required: pass an integer. It is "
                             "forwarded to Rosetta as '-constant_seed true "
                             "-jran <rosetta_seed>'.")
        self.rosetta_seed = int(rosetta_seed)
        self.countrng = 0
        self.apo_energy = calculate_apo_energy
        self.xml_protocol = {}
        self.sugars = sugars
        self.debug = debug
        self.silent_input = silent_input
        self.dynamic_filters = dynamic_filters
        self.stability = stability_metrics
        # if sugars:
            # self.silent_input = False

        if seed is None:
            raise ValueError("seed is required: pass an integer. It seeds the "
                             "genetic algorithm's Python RNG.")
        self.seed = int(seed)
        self.rng = random.Random()
        self.rng.seed(seed)

        init(options=f"-constant_seed true -jran {self.rosetta_seed}")

        # if isinstance(distances, list):
        #     for dist in distances:
        #         if len(dist) == 3:
        #             self.filter_distances[
        #                 f"distance_{dist[0][0]}_{dist[0][1]}_{dist[0][2]}-{dist[1][0]}_{dist[1][1]}_{dist[1][2]}"] = \
        #                 dist[2]

        if self.filters:
            if isinstance(self.filters, tuple):
                self.filters = [self.filters]

            if not isinstance(self.filters, list):
                raise ValueError('Filters must be given as lists of tuples, e.g., (label, threshold)')

            for filter in self.filters:
                if not isinstance(filter, tuple):
                    raise ValueError('Each filter must be a tuple, e.g., (label, threshold) ')

        if isinstance(objectives, str):
            objectives = [objectives]

        if isinstance(objectives, tuple):
            objectives = [objectives]

        if not isinstance(objectives, list):
            raise ValueError('Objectives must be given as a list of 2-element tuples.')

        for objective in objectives:
            if isinstance(objective, str):
                for state in msd.states:

                    # Add sequence calculations as individual not-state-dependent objective
                    if objective in ['netsolp', 'potts_energy'] and objective not in self.objectives:
                        self.objectives.append(objective)
                    else:
                        self.objectives.append((objective, state))

            elif isinstance(objective, tuple):
                if len(objective) != 2 or not isinstance(objective[0], str) or not isinstance(objective[1], int):
                    raise ValueError('The objectives tuples must be given as a (string, int) for (objective, state).')
                else:
                    self.objectives.append(objective)

        ### Define NetSolP variables
        self.netsolp_path = netsolp_path
        self.netsolp_model = netsolp_model
        self.netsolp_prediction = netsolp_prediction
        if self.netsolp_prediction == 'U':
            self.netsolp_label = 'Usability'
        if self.netsolp_prediction == 'S':
            self.netsolp_label = 'Solubility'

        if self.netsolp_path:
            self.netsolp = True
        else:
            self.netsolp = False

        if self.netsolp and netsolp_path == None:
            raise ValueError('You must need to give the path to the netsolp program if it was given as an objective.')

        ### Define Potts model variables
        self.potts_fields = potts_fields
        self.potts_couplings = potts_couplings
        self.potts_alignment = potts_alignment

        if 'potts_energy' in objectives and (not potts_fields or not potts_couplings or not potts_alignment):
            raise ValueError('If "potts_energy" in objectives, you must give the files containing the Potts fields and couplings.')

        if potts_fields and not potts_couplings or potts_couplings and not potts_fields and not potts_alignment:
            raise ValueError('You must give the files containing the Potts fields, couplings, and the reference alignment.')

        if 'potts_energy' in objectives or potts_fields:
            self.potts_energy = True
        else:
            self.potts_energy = False

        if self.potts_energy:
            if len(self.msd.active_chains) > 1:
                raise ValueError('Potts energies have only been implemented for one active chain.')

            self.potts_fields = np.load(self.potts_fields)
            self.potts_couplings = np.load(self.potts_couplings)

            N = len(self.potts_alignment)
            if self.potts_fields.shape != (21, N):
                m =  f'Sequence length: {N}\n'
                m += f'Fields shape: {self.potts_fields.shape}\n'
                m += 'Potts fields shape should match (%s, %s)' % (21, N)
                raise ValueError(m)
            if self.potts_couplings.shape != (N, N, 21, 21):
                m =  f'Sequence length: {N}\n'
                m += f'Fields shape: {self.potts_couplings.shape}\n'
                m += 'Potts couplings shape should match (%s, %s, %s, %s)' % (N, N, 21, 21)
                raise ValueError(m)

            self.potts_indexes = {}
            for chain in self.msd.active_chains:

                # Check the potts-alignment sequence and the msd sequence is the same
                potts_seq = self.potts_alignment.replace('-', '')
                if self.msd.sequences[chain][1].sequence != potts_seq:
                    message = 'The given aligned-potts sequence do not match the target sequence:\n'
                    message += f'Target chain {chain} sequence:\n'
                    message += f'\t{self.msd.sequences[chain][1].sequence}\n'
                    message += 'Given Potts alignment sequence:\n'
                    message += f'\t{potts_seq}\n'
                    raise ValueError(message)

                # Define the potts indexes
                i = 0
                self.potts_indexes[chain] = []
                for j in range(len(self.potts_alignment)):
                    if self.potts_alignment[j] != '-':
                        assert self.potts_alignment[j] == self.msd.sequences[chain][1].sequence[i]
                        self.potts_indexes[chain].append(i)
                        i += 1
                    else:
                        self.potts_indexes[chain].append('-')

        ### Define Sitemap variables
        self.sitemap_residues = sitemap_residues
        self.sitemap_states = sitemap_states
        self.sitemap_scores = ['Dscore', 'volume', 'exposure', 'enclosure', 'contact',
                               'phobic', 'philic', 'balance', 'don/acc']

        # Define sitemap states according to the given objectives if any.
        if not self.sitemap_states:
            for o in self.objectives:
                if isinstance(o, tuple) and len(o) == 2:
                    if o[0] in self.sitemap_scores:
                        self.sitemap_states.append(o[1])

        # Define sitemap flag and check input inconsistencies
        if self.sitemap_residues:
            self.sitemap = True
            if not self.sitemap_states:
                self.sitemap_states = self.msd.states
        else:
            if self.sitemap_states:
                raise ValueError('You have given sitemap objectives, but not defined the sitemap residues!')
            self.sitemap = False

        # Set mutation rate if not given
        self.mutation_rate = {}
        self.max_mutations = {}
        for chain in self.msd.active_chains:
            if mutation_rate is None:
                self.mutation_rate[chain] = 1 / len(self.msd.mutatable_positions[chain])
            else:
                self.mutation_rate[chain] = mutation_rate

            # If not given, set max mutation constraints to the length of mutable positions
            # This is equivalent to use the code without the max_mutations constraint.
            if max_mutations is None:
                self.max_mutations[chain] = len(self.msd.mutatable_positions[chain])
            elif isinstance(max_mutations, int):
                self.max_mutations[chain] = max_mutations

        # Define the size of the child generation populations
        self.n_elites = round_half_up(self.population_size * self.elites_fraction)

        # Create GA job folder
        if not os.path.exists(self.folders['job']):
            os.mkdir(self.folders['job'])

        # Create input states folder
        if not os.path.exists(self.folders['input']):
            os.mkdir(self.folders['input'])

        # Create cst files folder if cst files are given
        if cst_files != None:
            if not os.path.exists(self.folders['cst_files']):
                os.mkdir(self.folders['cst_files'])

            if isinstance(cst_files, str):
                cst_files = [cst_files]

            # Copy cst files
            for cst_file in cst_files:
                shutil.copyfile(cst_file,
                self.folders['cst_files']+'/'+cst_file.split('/')[-1])

        # Store state poses into input state folder
        self.msd.storeStatesAsPDBs(self.folders['input'])

        # Check information from previous iteration folders for restarting.
        self.checkPreviousIterations()

        if xml_protocol is not None:
            self.setXMLProtocol(xml_protocol)
            logging.basicConfig(filename=f"msd_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.log",
                            format='%(asctime)s %(message)s',
                            filemode='w')

        if self.debug:
            logger.setLevel(logging.DEBUG)
        else:
            logger.setLevel(logging.INFO)
        msg = f"Folders: {self.folders['job']}\n"
        msg += f"Population size: {self.population_size}\n"
        msg += f"Iterations: {self.iterations}\n"
        msg += f"Bias type: {self.bias_type}\n"
        msg += f"Max mutations: {self.max_mutations}\n"
        msg += f"Mutation rate: {self.mutation_rate}\n"
        msg += f"Seed: {self.seed}\n"
        msg += f"Rosetta seed: {self.rosetta_seed}\n"
        logger.info(msg)

    @staticmethod
    def _bindSequenceLevelValues(label, chain, frame, sequences, value_columns):
        """Align sequence-level score values with the sequence labels of an iteration.

        The Potts and NetSolP tables identify each sequence by Chain and Index.
        Index corresponds to the numeric suffix of the sequence label used in
        structural score records. Each per-chain table must contain exactly one
        entry for each expected sequence and no unexpected entries.

        The returned dictionary contains one list for each requested score column,
        in the order of sequences. A value is repeated for each structural-state
        record of its sequence. Ambiguous identities, missing or additional keys,
        and invalid score values raise ValueError.
        """
        import math

        for key in ('Chain', 'Index'):
            if key not in frame.columns:
                raise ValueError(
                    "%s data for chain %s has no '%s' column, so values cannot be "
                    "bound to sequences by identity. Columns found: %s"
                    % (label, chain, key, list(frame.columns)))

        # Each CSV is written for a single chain, so a row naming another chain means
        # the file was merged or mislabelled. Reject it rather than filter it away.
        present_chains = set(frame['Chain'].astype(str))
        unexpected_chains = sorted(present_chains - {str(chain)})
        if unexpected_chains:
            raise ValueError(
                '%s data for chain %s also contains rows for chain(s) %s. Each '
                'per-chain file must describe one chain only; mixing them makes the '
                'sequence identity ambiguous.'
                % (label, chain, unexpected_chains))

        # Restrict to this chain, then key on the numeric sequence index.
        rows = frame[frame['Chain'].astype(str) == str(chain)]
        if rows.empty:
            raise ValueError('%s data contains no rows for chain %s (chains present: '
                             '%s).' % (label, chain, sorted(set(frame['Chain'].astype(str)))))

        by_index = {}
        for _, row in rows.iterrows():
            try:
                idx = int(str(row['Index']).strip())
            except (TypeError, ValueError):
                raise ValueError("%s data for chain %s has a non-numeric Index %r; the "
                                 "sequence identity cannot be established."
                                 % (label, chain, row['Index']))
            if idx in by_index:
                raise ValueError('%s data for chain %s lists sequence index %s more '
                                 'than once; the correct value is ambiguous.'
                                 % (label, chain, idx))
            by_index[idx] = row

        def sequence_index(seq_label):
            tail = str(seq_label).split('_')[-1]
            try:
                return int(tail)
            except (TypeError, ValueError):
                raise ValueError("cannot read a sequence index from the label %r, so %s "
                                 "values cannot be bound by identity."
                                 % (seq_label, label))

        # Validate every row of this chain ONCE, before any of them is eligible - not only
        # the ones that happen to be bound, since a non-numeric or non-finite value is a
        # defect in the file whether or not this iteration reads that row. The validated
        # numbers are kept and reused, so nothing is converted a second time later.
        validated = {}
        for idx, row in sorted(by_index.items()):
            validated[idx] = {}
            for column in value_columns:
                if column not in row:
                    raise ValueError(
                        '%s data for chain %s has no %r column; columns found: %s.'
                        % (label, chain, column, list(rows.columns)))
                raw = row[column]
                # A bool is not a real objective value, and float(True) is 1.0, so a
                # stray boolean would pass a plain conversion silently. The policy here
                # matches the one enforced at the ranking boundary: real numbers only.
                if isinstance(raw, bool) or isinstance(raw, np.bool_):
                    raise ValueError(
                        '%s value for %r at sequence index %s in chain %s is the '
                        'boolean %r, not a real number.'
                        % (label, column, idx, chain, bool(raw)))
                try:
                    candidate = float(raw)
                except (TypeError, ValueError):
                    raise ValueError(
                        '%s value %r for sequence index %s in chain %s is not numeric, '
                        'so it cannot be compared.' % (label, column, idx, chain))
                if math.isnan(candidate) or math.isinf(candidate):
                    raise ValueError(
                        '%s value %r for sequence index %s in chain %s is not finite.'
                        % (label, column, idx, chain))
                validated[idx][column] = candidate

        # Full key coverage, both directions. See the contract in the docstring: the
        # expected universe is exactly the sequences this iteration scored.
        expected_indexes = {}
        for seq_label in sequences:
            idx = sequence_index(seq_label)
            seen = expected_indexes.setdefault(idx, seq_label)
            if seen != seq_label:
                # e.g. 'sequence_00001' and 'sequence_1' both reduce to index 1. They
                # would then share a single CSV value, which is not a decision this
                # layer can make.
                raise ValueError(
                    'sequence labels %r and %r both reduce to %s index %s, so they '
                    'would share one value. The sequence identity is ambiguous.'
                    % (seen, seq_label, label, idx))
        unexpected = sorted(set(by_index) - set(expected_indexes))
        if unexpected:
            raise ValueError(
                '%s data for chain %s carries %s sequence index/indices that this '
                'iteration did not score, for example %s. The file does not describe '
                'this iteration: a stale row from an earlier generation or an unscored '
                'model would both look like this. %s entries present, %s expected.'
                % (label, chain, len(unexpected), unexpected[:3],
                   len(by_index), len(expected_indexes)))

        out = {column: [] for column in value_columns}
        for seq_label in sequences:
            idx = sequence_index(seq_label)
            if idx not in by_index:
                raise ValueError('%s data for chain %s has no entry for sequence %s '
                                 '(index %s). %s entries present: %s.'
                                 % (label, chain, seq_label, idx, label, len(by_index)))
            for column in value_columns:
                # Already validated above, once, for every row of this chain.
                out[column].append(validated[idx][column])
        return out

    def readIterationScores(self, iterations):
        """Read iteration scores indexed by (Iteration, Sequence, State).

        Bound structural scores are read separately from apo scores. Optional
        Potts and NetSolP values are associated by recorded sequence identifiers.
        Ambiguous structural score files or repeated record keys raise ValueError.
        """

        if isinstance(iterations, int):
            iterations = [iterations]

        self.scores = {'Iteration': [], 'Sequence': [], 'State': []}

        data = {}

        if self.netsolp:
            netsolp_data = {}

        if self.potts_energy:
            potts_data = {}

        if self.sitemap:
            sitemap_data = {}

        for iteration in iterations:
            data[iteration] = {}
            if iteration not in self.folders:
                raise ValueError('Iteration folder %s not found!' % iteration)
            # The numeric filename prefix identifies the structural state.
            # Treat apo scores separately from bound population scores; each state
            # needs exactly one unambiguous bound score file.
            _bound = {}
            _apo = {}
            for f in sorted(os.listdir(self.folders[iteration]['output'])):
                if not f.endswith('.out'): # Skip ohter files
                    continue
                _state = int(f.split('_')[0])
                if f == str(_state).zfill(2) + '_apo_scores.out':
                    _apo.setdefault(_state, []).append(f)
                else:
                    _bound.setdefault(_state, []).append(f)

            _ambiguous = {st: names for st, names in _bound.items() if len(names) > 1}
            if _ambiguous:
                raise ValueError(
                    'iteration %s has more than one bound score file for state(s) %s: '
                    '%s. The state is read from the filename prefix, so these cannot be '
                    'told apart and one would silently replace the other. Leave only '
                    'the bound score file for each state in the output folder '
                    '(%s_apo_scores.out is recognised separately and is fine).'
                    % (iteration, sorted(_ambiguous),
                       {st: sorted(names) for st, names in sorted(_ambiguous.items())},
                       '<NN>'))

            _apo_only = sorted(set(_apo) - set(_bound))
            if _apo_only:
                raise ValueError(
                    'iteration %s has an apo score file but no bound score file for '
                    'state(s) %s: %s. The apo energies are a separate quantity and must '
                    'not be read as the bound scores.'
                    % (iteration, _apo_only,
                       {st: _apo[st] for st in _apo_only}))

            for state, names in sorted(_bound.items()):
                score_file = self.folders[iteration]['output'] + '/' + names[0]
                # keep_duplicate_rows=True so no model is silently dropped before
                # rows are matched to sequences by identity; the key check below then
                # fails closed on anything ambiguous.
                data[iteration][state] = readScoreFile(score_file,
                                                       keep_duplicate_rows=True,
                                                       normalise_total_score=True)

            if self.netsolp:
                netsolp_data[iteration] = {}
                # Check for netsolp scores
                for chain in self.msd.active_chains:
                    netsolp_file = self.folders[iteration]['netsolp']+'/output_files/'+chain+'_'+'prediction.csv'
                    if os.path.exists(netsolp_file):
                        netsolp_data[iteration][chain] = pd.read_csv(netsolp_file)

            if self.potts_energy:
                potts_data[iteration] = {}
                # Check for potts energies
                for chain in self.msd.active_chains:
                    potts_file = self.folders[iteration]['potts']+'/'+chain+'_'+'energies.csv'
                    if os.path.exists(potts_file):
                        potts_data[iteration][chain] = pd.read_csv(potts_file)

            if self.sitemap:
                sitemap_data[iteration] = {}
                # Check for sitemap scores
                for state in self.msd.states:
                    sitemap_file = self.folders[iteration]['sitemap']+'/sitemap_'+str(state).zfill(2)+'.csv'
                    if os.path.exists(sitemap_file):
                        sitemap_data[iteration][state] = pd.read_csv(sitemap_file)

        for iteration in data:
            # Sequence labels for the rows this iteration contributes, in the order they
            # are appended. Sequence-level values are bound against this, by identity.
            iteration_sequences = []
            for state in data[iteration]:
                # Get the sequence names from the data[folder] indexes
                sequences = ['_'.join(x.split('_')[:-1]) for x in data[iteration][state].index]
                population_size = len(sequences)
                self.scores['Iteration'] += [iteration] * population_size
                self.scores['Sequence'] += sequences
                self.scores['State'] += [state] * population_size
                iteration_sequences += sequences
                for term in data[iteration][state]:
                    self.scores.setdefault(term, [])
                    self.scores[term] += data[iteration][state][term].tolist()

                # Load sitemap scores if any
                if self.sitemap:
                    for score in sitemap_data[iteration][state]:
                        self.scores.setdefault(score, [])
                        self.scores[score] += sitemap_data[iteration][state][score].to_list()

            # Match NetSolP scores to the recorded sequence identifiers.
            if self.netsolp:
                for chain in netsolp_data[iteration]:
                    bound = self._bindSequenceLevelValues(
                        'NetSolP', chain, netsolp_data[iteration][chain],
                        iteration_sequences, [self.netsolp_label])
                    self.scores.setdefault(chain+'_'+self.netsolp_label, [])
                    self.scores[chain+'_'+self.netsolp_label] += bound[self.netsolp_label]

            # Match Potts energies to the recorded sequence identifiers.
            if self.potts_energy:
                for chain in potts_data[iteration]:
                    frame = potts_data[iteration][chain]
                    # 'Chain' and 'Index' are the key, not values to be carried as scores.
                    energy_terms = [et for et in list(frame.keys())
                                    if et not in ('Chain', 'Index')]
                    bound = self._bindSequenceLevelValues(
                        'Potts', chain, frame, iteration_sequences, energy_terms)
                    for et in energy_terms:
                        self.scores.setdefault(chain+'_'+et, [])
                        self.scores[chain+'_'+et] += bound[et]

        self.scores = pd.DataFrame(self.scores)
        self.scores.set_index(['Iteration', 'Sequence', 'State'], inplace=True)
        self.scores.sort_index(inplace=True)

        # Validate the keys before anything associates values with them. A repeated
        # (Iteration, Sequence, State) means two score rows claim the same sequence in
        # the same state - normally one model per sequence is written - and every
        # downstream association would be ambiguous. Fail closed rather than pick one.
        duplicated = self.scores.index[self.scores.index.duplicated()]
        if len(duplicated):
            raise ValueError(
                'score files for iteration(s) %s contain %s repeated '
                '(Iteration, Sequence, State) key(s), for example %s. Each sequence '
                'should appear once per state; more than one model per sequence makes '
                'the association ambiguous and is not resolved silently.'
                % (iterations, len(duplicated), list(duplicated[:3])))

        return self.scores

    def checkPreviousIterations(self):
        """
        Check iteration folders inside the defined job folder
        """
        
        while os.path.exists(self.folders['job'] + '/' + str(self.current_iteration).zfill(3)):
            print('Iteration %s data found.' % self.current_iteration)
            self.setIterationFolders(self.current_iteration)
            self.setIterationData(self.current_iteration)
            finished = self.checkIfIterationIsFinished(self.current_iteration)
            if finished:
                print('Iteration %s has finished.' % self.current_iteration)
                self.current_iteration += 1
            else:
                print('Iteration %s has not finished.' % self.current_iteration)
                break

        # Add sequence data from previous iterations folders
        for iteration in range(1, self.current_iteration + 1):
            # Check current iteration
            if iteration == self.current_iteration:
                # Check if current iteration folder exists
                if not os.path.exists(self.folders['job'] + '/' + str(self.current_iteration).zfill(3)):
                    # Add selection by fitness
                    if iteration > 1:
                        if iteration <= self.iterations:
                            self.selectParentsByNonDominatedRank(iteration - 1,
                                                                 self.objectives,
                                                                 bias_type=self.bias_type,
                                                                 KT_min=self.KT_min,
                                                                 KT_update=self.KT_update,
                                                                 distances=self.filter_distances,
                                                                 distances_thresholds=self.filter_distances_thresholds,
                                                                 filters=self.filters,
                                                                 dynamic_filters=self.dynamic_filters)
                            # self.selectParentsByFitness(iteration-1)
                        else:
                            message = 'Genetic algorithm has finished running. '
                            message += 'Increase the number of iterations to continue.'
                            print(message)
                else:
                    # Activate only sequences from current iteration only
                    self.addIterationDataToMSD(iteration, active=True, child=True, verbose=False)
            else:
                # Check if next iteration folder exists
                if not os.path.exists(self.folders['job'] + '/' + str(iteration + 1).zfill(3)):
                    # Activate sequences from previous iteration to current
                    self.addIterationDataToMSD(iteration, active=True, verbose=False)
                    for state in self.msd.states:
                        #score_file = self.folders[iteration]['output'] + '/' + str(state).zfill(2) + '_population.sc'
                        score_file = self.folders[iteration]['output'] + '/' + str(state).zfill(2) + '_population.out'
                        self.addStateEnergyToSequences(state, score_file)
                else:
                    # Deactivate all sequences from previous iterations.
                    self.addIterationDataToMSD(iteration, active=False, verbose=False)
                    for state in self.msd.states:
                        #score_file = self.folders[iteration]['output'] + '/' + str(state).zfill(2) + '_population.sc'
                        score_file = self.folders[iteration]['output'] + '/' + str(state).zfill(2) + '_population.out'
                        self.addStateEnergyToSequences(state, score_file)

    def checkIfIterationIsFinished(self, iteration):
        """Validate every configured state's completed generation by model identity.

        Return False when no expected structural output exists yet. Once any
        output exists, missing, malformed or mismatched records raise ValueError
        and all files are preserved for inspection. A completed generation has
        one bound model per input tag and, when requested, one apo score per
        bound model. Equal score vectors belonging to distinct tags are retained.
        The existing score-association and objective validators check the completed
        records, including final generations; self.scores caches that score table.
        """
        from collections import Counter

        output_folder = self.folders[iteration]['output']
        expected_outputs = [output_folder + '/' + str(state).zfill(2) + suffix
                            for state in self.msd.states
                            for suffix in ('_population.out', '_apo_scores.out')]
        if not any(os.path.exists(path) for path in expected_outputs):
            return False

        def invalid(reason):
            raise ValueError(
                'iteration %s is incomplete or inconsistent: %s. Existing files '
                'have been preserved; inspect them before explicitly rerunning '
                'or restoring the generation.' % (iteration, reason))

        def model_scores(path, expected_tags):
            if not os.path.isfile(path):
                invalid('missing required output %s' % path)
            try:
                scores = readScoreFile(path, keep_duplicate_rows=True,
                                       normalise_total_score=True)
            except (ValueError, TypeError, IndexError) as error:
                invalid('cannot parse %s (%s)' % (path, error))
            if scores is None or scores.empty:
                invalid('no model score records in %s' % path)
            tags = [str(tag) for tag in scores.index]
            # Rosetta appends one model index to each input tag. Apo scoring
            # takes the bound models as input, so it appends one more suffix.
            parts = [tag.rsplit('_', 1) for tag in tags]
            if any(len(part) != 2 or not part[1].isdigit() for part in parts):
                invalid('unrecognised model tag in %s' % path)
            inputs = [part[0] for part in parts]
            if len(set(tags)) != len(tags) or len(set(inputs)) != len(inputs):
                invalid('repeated model or input identity in %s' % path)
            if set(inputs) != set(expected_tags):
                invalid('model identities in %s do not match its inputs '
                        '(missing %s, unexpected %s)' %
                        (path, sorted(set(expected_tags) - set(inputs))[:3],
                         sorted(set(inputs) - set(expected_tags))[:3]))
            if 'total_score' not in scores:
                invalid('no total_score column in %s' % path)
            values = scores['total_score']
            if (not pd.api.types.is_numeric_dtype(values)
                    or pd.api.types.is_bool_dtype(values)
                    or pd.api.types.is_complex_dtype(values)
                    or not np.isfinite(values.to_numpy(dtype=float)).all()):
                invalid('invalid total_score value in %s' % path)
            return tags

        for state in self.msd.states:
            prefix = str(state).zfill(2)
            input_path = self.folders[iteration]['input'] + '/' + prefix + '_population.out'
            output_path = output_folder + '/' + prefix + '_population.out'
            if not os.path.isfile(input_path):
                invalid('missing population input %s' % input_path)
            if not os.path.isfile(output_path):
                invalid('missing required output %s' % output_path)
            try:
                input_tags = list(silent(input_path).tags)
                output_tags = list(silent(output_path).tags)
            except Exception as error:
                invalid('cannot read population models for state %s (%s)' % (state, error))
            if not input_tags or len(set(input_tags)) != len(input_tags):
                invalid('empty or repeated input model identities in %s' % input_path)
            score_tags = model_scores(output_path, input_tags)
            if Counter(output_tags) != Counter(score_tags):
                invalid('silent models and score records disagree in %s' % output_path)
            if self.apo_energy:
                model_scores(output_folder + '/' + prefix + '_apo_scores.out', score_tags)

        # Sequence-derived objectives also need their configured result files.
        for objective in self.objectives:
            if objective not in ('netsolp', 'potts_energy'):
                continue
            for chain in self.msd.active_chains:
                if objective == 'netsolp':
                    path = self.folders[iteration]['netsolp'] + '/output_files/' + chain + '_prediction.csv'
                else:
                    path = self.folders[iteration]['potts'] + '/' + chain + '_energies.csv'
                if not os.path.isfile(path) or os.path.getsize(path) == 0:
                    invalid('missing or empty %s result %s' % (objective, path))

        # Use the same identity and numeric boundary as selection, even when this
        # is the final generation and no parent selection will follow. This reads
        # existing scores only; it does not rank, rescore or draw random numbers.
        try:
            scores = self.readIterationScores(iteration)
            self.getObjectivesData(scores, self.objectives)
        except (ValueError, TypeError, KeyError, IndexError) as error:
            invalid('score association or configured objective validation failed (%s)' % error)
        return True

    def checkIfIterationIsMutated(self):
        """
        Check sequences for mutated attributes to check if population has already been
        mutated.
        """
        for chain in self.msd.sequences:
            for index in self.msd.sequences[chain]:
                sequence = self.msd.sequences[chain][index]
                if sequence.isChild() and sequence.isMutated():
                    return True

        return False

    def addIterationDataToMSD(self, iteration, active=True, parent=False, child=False,
                              verbose=True):
        """
        Add sequence data to MSD based on iteration data already stored.
        """

        if iteration not in self.iteration_data:
            if verbose:
                message = 'No iteration data found for iteration %s' % iteration
                print(message)
            return

        for index, row in self.iteration_data[iteration].iterrows():
            sequence = row['Sequence']
            chain = index[0]
            index = index[1]
            recombined = row['Recombined']
            mutated = row['Mutated']
            energy = {}

            # Check that sequences from fisrt iteration matches those of the given MSD.
            if iteration == 1:
                if index in self.msd.sequences[chain]:
                    msd_sequence = self.msd.sequences[chain][index]
                    if not active:
                        msd_sequence.active = False

            # Add sequences to MSD
            self.msd.addSequences(sequence, chain, sequence_index=index, verbose=False,
                                  active=active, recombined=recombined, mutated=mutated,
                                  parent=parent, child=child, replace=True)
            #logger.debug(f"Index:{index}/mutated:{True}/recombined:{recombined}"
            #        f"/reverted:{parent}/child:{child}/overwrite:{True}/active:{active}")

            # Add energy values to MSD sequence object.
            for state in energy:
                self.msd.sequences[chain][index].addStateEnergy(state, energy[state])

    def deactivateParents(self):
        """
        Deactivate active parents in the iteration. This is employ before begin
        the energy calculation when the child population has already been set up.
        """
        for chain in self.msd.sequences:
            for index in self.msd.sequences[chain]:
                sequence = self.msd.sequences[chain][index]
                if sequence.active and sequence.parent:
                    sequence.active = False

    def runGeneticAlgorithm(self, parallelization='mpirun', cpus=32, executable=None,
                            mutated_seq_pct=0.5, dev_null=True):
        """Run the configured design from the current generation.

        Supply a Rosetta executable and launcher appropriate to the environment.
        Without an explicit executable the cluster launchers fall back to the
        historic MareNostrum command, kept for compatibility; the serial launcher
        requires one, since no default suits an arbitrary host.
        Generate and evaluate each population, then select parents for the next
        generation. Parent selection is skipped in the final generation.
        """

        print("Seed was:", self.seed)
        print("this")
        if self.current_iteration == self.iterations + 1:
            message = 'Genetic algorithm has finished running. '
            message += 'Increase the number of iterations to continue.'
            print(message)
            return

        # Reject an unusable launcher, process count or missing serial executable
        # BEFORE the first generation's population is created. setUpIterationInputs
        # validates too, but by then a fresh generation has already been mutated and
        # the caller has to unpick it. The finished-run return above is unchanged and
        # still comes first.
        _launcher_prefix(parallelization, cpus)
        executable = _resolve_executable(executable, parallelization)

        # Start from previously finished iteration
        for iteration in range(self.current_iteration, self.iterations + 1):

            print('Running GA iteration %s of %s' % (iteration, self.iterations))
            logger.debug(f"-------Iteration {iteration} of {self.iterations}--------")

            self.current_iteration = iteration

            # First iteration population set up commands
            if iteration == 1:
                n_missing = {}
                for chain in self.msd.active_chains:
                    sequence_pool = self.msd.getSequencesPool(chain, active=True)
                    n_missing[chain] = self.population_size - len(sequence_pool)
                    if n_missing[chain] >= 0:
                        print('Missing %s sequences for chain %s' % (n_missing[chain], chain))
                        print("Creating the first parent population")
                        self._create_first_population(sequence_pool, chain, n_missing[chain], mutated_seq_pct)
                    else:
                        print('Warning: more sequences (%s) than the population size were found for chain %s' % (
                            -n_missing[chain], chain))
            print('Creating new population of children sequences by recombination.')
            #logger.debug("-----createPopulationByRecombination---")
            #logger.debug(
            #    f"Before createPopulationByRecombination total: {len(self.msd.getSequencesPool('A', active=True))}")
            #logger.debug(
            #    f"Before createPopulationByRecombination child: {len(self.msd.getSequencesPool('A', active=True, child=True))}")
            applied_mutations = self.createPopulationByRecombination()
            #logger.debug(
            #    f"After createPopulationByRecombination total: {len(self.msd.getSequencesPool('A', active=True))}")
            #logger.debug(
            #    f"After createPopulationByRecombination child: {len(self.msd.getSequencesPool('A', active=True, child=True))}")
            #logger.debug("-----createPopulationByRecombination---")
            if not applied_mutations:  # Check if mutations were applied during recombination for generating new variants
                print('Mutating new recombined children.')
                #logger.debug("-----mutatePopulation---")
                #logger.debug(
                #    f"Before mutatePopulation total: {len(self.msd.getSequencesPool('A', active=True))}")
                #logger.debug(
                #    f"Before mutatePopulation child: {len(self.msd.getSequencesPool('A', active=True, child=True))}")
                self.mutatePopulation()
                #logger.debug(
                #    f"After mutatePopulation total: {len(self.msd.getSequencesPool('A', active=True))}")
                #logger.debug(
                #    f"After mutatePopulation child: {len(self.msd.getSequencesPool('A', active=True, child=True))}")
                #logger.debug("-----mutatePopulation---")

            if iteration == 1:
                # Revert mutations in sequences according to max_mutations
                for chain in self.msd.sequences:

                    # Check whether the number of mutations is restricted
                    if self.max_mutations[chain] >= len(self.msd.mutatable_positions[chain]):
                        continue

                    message = 'Max number of mutations for chain %s is ' % chain
                    message += '%s. Checking input sequences:' % self.max_mutations[chain]
                    print(message)
                    for index in self.msd.sequences[chain]:
                        sequence = self.msd.sequences[chain][index]
                        n_reversions = max(0, len(sequence.mutations) - self.max_mutations[chain])
                        if n_reversions > 0:
                            exists = True
                            n_attempts = 0
                            while exists:
                                reverted_sequence = self.revertSequence(sequence)
                                exists = self.msd._checkIfSequenceExists(reverted_sequence, chain=chain)
                                n_attempts += 1
                                if n_attempts > 1000:
                                    break
                            if n_reversions == 1:
                                print('\t%s mutation was randomly reverted for sequence %s' % (n_reversions, index))
                            else:
                                print('\t%s mutations were randomly reverted for sequence %s' % (n_reversions, index))
                            self.msd.sequences[chain][index] = reverted_sequence
                            sequence = self.msd.sequences[chain][index]
                            sequence.getMutations()
            else:
                # Deactivate parent sequences
                self.deactivateParents()

            for chain in self.msd.active_chains:
                active_sequences = self.msd.getSequencesPool(chain, active=True)
                if iteration == 1:
                    if self.population_size < len(active_sequences):
                        print(
                            'First population contains more sequences (%s) for chain %s than the population size (%s).'
                            % (len(active_sequences), chain, self.population_size))
                        print('Population size will be restored at the next generation!')
                else:
                    logger.debug(f"Population size: {len(active_sequences)}/{self.population_size}")
                    logger.debug(f"Active sequences:")
                    [logger.debug(seq[1].debugPrint()) for seq in active_sequences.items()]
                    assert self.population_size == len(active_sequences)

            print('Evaluating sequences phenotypes in all MSD states.')

            ### Rosetta optimization
            commands = self.setUpIterationInputs(iteration, parallelization=parallelization,
                                                 cpus=cpus, executable=executable, dev_null=dev_null)
            # The generated string chains several shell commands, so a failing engine
            # invocation used to be discarded silently and the generation reported as
            # done. Surface it instead: a non-zero status means the structural
            # calculation did not run, and nothing downstream is trustworthy. A
            # successful run is unaffected.
            _completed = subprocess.run(commands, shell=True)
            if _completed.returncode != 0:
                raise RuntimeError(
                    'the structural calculation command returned %s for iteration %s. '
                    'The generation did not complete; its outputs must not be used. '
                    'Command:\n%s' % (_completed.returncode, iteration, commands))

            ### Run other calculations

            # Set up other objective calculations
            if self.netsolp:

                print('Running NetsolP calculation')

                for chain in self.msd.active_chains:  # Should be revisited for more than one chain

                    # Get input sequences
                    input_sequences = {}
                    active_sequences = self.msd.getSequencesPool(chain, active=True)
                    for index in active_sequences:
                        input_sequences[str(index).zfill(5)] = active_sequences[index].sequence

                    netsolp_calculation = compute.netsolp(self.folders[iteration]['base'], chain,
                                                          input_sequences, self.netsolp_path, model=self.netsolp_model,
                                                          prediction=self.netsolp_prediction)

                    netsolp_calculation.setUpIterationInputs()
                    netsolp_calculation.compute()
                    predictions = netsolp_calculation.readResults()

            if self.potts_energy:

                print('Running Potts energies calculation')

                for chain in self.msd.active_chains:  # Should be revisited for more than one chain

                    # Get input sequences
                    input_sequences = {}
                    active_sequences = self.msd.getSequencesPool(chain, active=True)
                    for index in active_sequences:
                        input_sequences[str(index).zfill(5)] = active_sequences[index].sequence

                    potts_calculation = compute.pottsEnergy(self.folders[iteration]['base'], chain,
                                                            input_sequences, self.potts_fields,
                                                            self.potts_couplings, self.potts_indexes[chain])
                    potts_calculation.setUpIterationInputs()
                    potts_calculation.compute()

            if self.sitemap:

                # Compute sitemap for each defined state
                for state in self.sitemap_states:
                    sitemap_calculation = compute.sitemap(self.folders[iteration]['base'], state,
                                                          self.sitemap_residues,
                                                          params=self.msd.params_files)

                    sitemap_calculation.setUpIterationInputs()
                    print('Running SiteMap calculation:')
                    print(f'\tRunning prepwizard on state {state}\'s models')
                    sitemap_calculation.computePrepwizard(cpus=cpus)
                    print(f'\tComputing pocket properties for state {state}\'s models')
                    sitemap_calculation.computeSitemap(cpus=cpus)
                    sitemap_calculation.readResults()

            finished = self.checkIfIterationIsFinished(iteration)
            if not finished:
                message = 'Fatal Error: iteration %s did not finish.' % iteration
                raise ValueError(message)

            if iteration != self.iterations:
                print('Evaluating Fitness and selecting sequences for the next iteration.')
                self.selectParentsByNonDominatedRank(iteration,
                                                     self.objectives,
                                                     bias_type=self.bias_type,
                                                     KT_min=self.KT_min,
                                                     KT_update=self.KT_update,
                                                     distances=self.filter_distances,
                                                     distances_thresholds=self.filter_distances_thresholds,
                                                     filters=self.filters)
                # self.selectParentsByFitness(iteration)

    def setIterationFolders(self, iteration):
        """
        Create folders to store GA iteration information.
        """

        self.folders[iteration] = {}
        self.folders[iteration]['base'] = self.folders['job'] + '/' + str(iteration).zfill(3)
        self.folders[iteration]['input'] = self.folders[iteration]['base'] + '/input_files'
        self.folders[iteration]['output'] = self.folders[iteration]['base'] + '/output_files'

        # Check for other objectives calculations
        if self.netsolp:
            self.folders[iteration]['netsolp'] = self.folders[iteration]['base']+'/netsolp'

        if self.potts_energy:
            self.folders[iteration]['potts'] = self.folders[iteration]['base']+'/potts'

        if self.sitemap:
            self.folders[iteration]['sitemap'] = self.folders[iteration]['base']+'/sitemap'

        if not os.path.exists(self.folders[iteration]['base']):
            os.mkdir(self.folders[iteration]['base'])

        if not os.path.exists(self.folders[iteration]['input']):
            os.mkdir(self.folders[iteration]['input'])

        if not os.path.exists(self.folders[iteration]['output']):
            os.mkdir(self.folders[iteration]['output'])

    def setIterationData(self, iteration, overwrite=False):
        """
        Store a CSV file containing the iteration input data.

        Parameters
        ==========
        iteration : int
            Iteration index.
        overwrite : bool
            Overwrites a previous iteration data file if found.

        Returns
        =======
        iteration_data : pandas.DataFrame
            DataFrame containing the data of the given iteration
        """

        self.iteration_data_file[iteration] = self.folders[iteration]['base']
        self.iteration_data_file[iteration] += '/iteration_data.csv'

        if not os.path.exists(self.iteration_data_file[iteration]) or overwrite:

            data = {'Chain': [], 'Index': [], 'Recombined': [], 'Mutated': [], 'Reverted': [], 'Sequence': []}

            for chain in self.msd.sequences:
                for index in self.msd.sequences[chain]:
                    sequence = self.msd.sequences[chain][index]
                    if sequence.active:
                        data['Chain'].append(chain)
                        data['Index'].append(index)
                        data['Recombined'].append(sequence.recombined)
                        data['Mutated'].append(sequence.mutated)
                        data['Reverted'].append(sequence.reverted)
                        data['Sequence'].append(sequence.sequence)

            self.iteration_data[iteration] = pd.DataFrame(data)
            self.iteration_data[iteration].set_index(['Chain', 'Index'], inplace=True)
            self.iteration_data[iteration].to_csv(self.iteration_data_file[iteration])

        else:
            # Read data from CSV file
            self.iteration_data[iteration] = pd.read_csv(self.iteration_data_file[iteration])

            # Convert NaN to None
            df = self.iteration_data[iteration]
            df = df.where(pd.notnull(df), None)
            self.iteration_data[iteration] = df

            self.iteration_data[iteration].set_index(['Chain', 'Index'], inplace=True)

    def setUpIterationInputs(self, iteration, relax_options=True, nstruct=1,
                             executable=None,
                             parallelization=None, cpus=1, dev_null=True):
        """
        Creates all input files to run an iteration of the GA.

        Parameters
        =========
        iteration : int
            Number of iteration to be run.
        relax_options : bool
            Add relax options to flags file.
        nstruct : int
            Number of replicas to run of the rosetta scripts protocol for each sequence.
        executable : str
            Name of the executable to run the rosetta scripts protocol.
        parallelization : str
            Launcher to run the protocol with: 'slurm' (srun), 'mpirun', or
            'serial' to run the executable directly with no launcher.
        cpus : int
            Number of processes to distribute the rosetta scripts protocol over.
            Only 'mpirun' uses it; 'serial' requires 1.

        returns
        =======
        commands : str
            The command to be executed for running the XML protocol over the population
            of sequences.
        """

        # Validate the launcher once, where it is supplied, rather than letting an
        # unusable value reach a generated shell line. _launcher_prefix() is the
        # single definition of the slurm, mpirun and serial invocations.
        _launcher_prefix(parallelization, cpus)
        # An explicit executable is used as given. Without one the cluster
        # launchers keep their historic fallback; serial refuses, rather than
        # inheriting a MareNostrum container command on an arbitrary host.
        executable = _resolve_executable(executable, parallelization)

        self.setIterationFolders(iteration)
        self.setIterationData(iteration)

        # Write the XML protocol
        self.xml_protocol['main'].write_xml(self.folders[iteration]['input'] + '/protocol.xml')

        if self.apo_energy and 'apo' not in self.xml_protocol:
            raise ValueError('There is no "apo" protocol in the given xml_protocols.')
        elif self.apo_energy:
            self.xml_protocol['apo'].write_xml(self.folders[iteration]['input'] + '/apo_protocol.xml')

        # Write params files if needed
        if self.msd.params_files != []:

            # Create params folder
            self.folders[iteration]['params'] = self.folders[iteration]['input'] + '/params'
            if not os.path.exists(self.folders[iteration]['params']):
                os.mkdir(self.folders[iteration]['params'])

            for params_file in self.msd.params_files:
                base_name = params_file.split('/')[-1]
                shutil.copyfile(params_file, self.folders[iteration]['params'] + '/' + base_name)

        # Write patches files if needed
        if self.msd.patches_files != []:

            # Create patches folder
            self.folders[iteration]['patches'] = self.folders[iteration]['input'] + '/patches'
            if not os.path.exists(self.folders[iteration]['patches']):
                os.mkdir(self.folders[iteration]['patches'])

            for patches_file in self.msd.patches_files:
                base_name = patches_file.split('/')[-1]
                shutil.copyfile(patches_file, self.folders[iteration]['patches'] + '/' + base_name)

        # Write the population's silent files
        # Preserve the first failing directory change or engine invocation.
        # The output path is library-owned and may contain spaces, so quote it.
        # Validate it first: a cd that fails inside a chained command is hard to read.
        output_folder = _validate_output_directory(
            self.folders[iteration]['output'], iteration)
        commands = 'set -e\ncd ' + _quote_path(output_folder) + '\n'
        for state in self.msd.states:

            # Create input silent files for each population

            if self.silent_input:
                input_file = str(state).zfill(2) + '_population.out'
                self.createPopulationSilentFile(state, self.folders[iteration]['input'] + '/' + input_file)

                # Create input flag files
                flags = rs.flags('../input_files/protocol.xml', nstruct=nstruct,
                                 input_silent='../input_files/' + input_file,
                                 input_native='../../input_states/state_'+str(state).zfill(2)+'.pdb',
                                 output_silent_file=input_file, rosetta_seed=self.rosetta_seed)

            else:
                input_pdb_folder = str(state).zfill(2) + '_population'
                pdb_tags = self.createPopulationPDBFiles(state, self.folders[iteration]['input'] + '/' + input_pdb_folder)

                # Create PDB list input file
                with open(self.folders[iteration]['input'] + '/' + input_pdb_folder+'.list', 'w') as lf:
                    for pdb_tag in pdb_tags:
                        lf.write('../input_files/' + input_pdb_folder+'/'+pdb_tag+'\n')

                # Create output folder to store optimised poses
                if not os.path.exists(self.folders[iteration]['output'] + '/' + input_pdb_folder):
                    os.mkdir(self.folders[iteration]['output'] + '/' + input_pdb_folder)

                # Create input flag files
                flags = rs.flags('../input_files/protocol.xml', nstruct=nstruct,
                                 l='../input_files/' + input_pdb_folder+'.list',
                                 output_path=input_pdb_folder, rosetta_seed=self.rosetta_seed)

            if self.msd.params_files != []:
                flags.addOption('in:file:extra_res_path', '../input_files/params')

            if self.msd.patches_files != []:
                for patch_file in self.msd.patches_files:
                    patch_file = patch_file.split('/')[-1]
                    flags.addOption('in:file:extra_patch_fa', '../input_files/patches/'+patch_file)

            if relax_options:
                flags.add_relax_options()
            flags_file = 'state_' + str(state).zfill(2) + '_flags'

            if self.sugars:
                flags.addOption('include_sugars')
                flags.addOption('write_pdb_link_records')
                flags.addOption('load_PDB_components', 'false')
                flags.addOption('alternate_3_letter_codes', 'pdb_sugar')
                # flags.addOption('write_glycan_pdb_codes')
                flags.addOption('auto_detect_glycan_connections')
                flags.addOption('maintain_links')

            if self.stability:
                if cpus > 1:
                    flags.addOption('inout:dbms:separate_db_per_mpi_process')
                database_name = 'state_' + str(state).zfill(2) + '.db'
                flags.addOption(f'inout:dbms:database_name', database_name)


            flags.write_flags(self.folders[iteration]['input'] + '/' + flags_file)

            # Write executable parallelization
            commands += _launcher_prefix(parallelization, cpus)
            commands += executable + ' @ ' + _quote_path('../input_files/' + flags_file)
            if dev_null:
                commands += ' > /dev/null'
            commands += '\n'

            if self.apo_energy:

                if self.silent_input:
                    # Create input flag files
                    flags = rs.flags('../input_files/apo_protocol.xml', nstruct=1,
                                     input_silent=input_file,
                                     output_silent_file=str(state).zfill(2)+'_apo_scores.out',
                                     score_only=True, overwrite=True)
                else:
                    # Create input flag files
                    flags = rs.flags('../input_files/apo_protocol.xml', nstruct=1,
                                     l='../input_files/' + input_pdb_folder+'.list',
                                     output_silent_file=str(state).zfill(2)+'_apo_scores.out',
                                     score_only=True, overwrite=True)

                if self.msd.params_files != []:
                    flags.addOption('in:file:extra_res_path', '../input_files/params')

                if self.msd.patches_files != []:
                    for patch_file in self.msd.patches_files:
                        patch_file = patch_file.split('/')[-1]
                        flags.addOption('in:file:extra_patch_fa', '../input_files/patches/'+patch_file)

                if self.sugars:
                    flags.addOption('include_sugars')
                    flags.addOption('write_pdb_link_records')
                    flags.addOption('load_PDB_components', 'false')
                    flags.addOption('alternate_3_letter_codes', 'pdb_sugar')
                    # flags.addOption('write_glycan_pdb_codes')
                    flags.addOption('auto_detect_glycan_connections')
                    flags.addOption('maintain_links')

                flags_file = str(state).zfill(2)+'_apo_flags'
                flags.write_flags(self.folders[iteration]['input']+'/'+flags_file)

                # Write executable parallelization
                commands += _launcher_prefix(parallelization, cpus)
                commands += (executable + ' @ ' + _quote_path('../input_files/' + flags_file)
                             + ' > /dev/null\n')

        commands += 'cd ' + '../' * len(self.folders[iteration]['output'].split('/')) + '\n'

        return commands

    def createPopulationByRecombination(self, max_attempts=1000, verbose=True):
        """
        Create a new population by using recombination of existing sequences.
        The method adds new recombined sequences without repeating them until reaching
        the population_size of active sequences.
        """
        #logger.debug(f"RNG calls (ini createPopulationByRecombination): {self.countrng}")
        if self.current_iteration == 1:
            skip_assert = True
        else:
            skip_assert = False

        for chain in self.msd.active_chains:

            # Check how many sequence to add when creating a new population
            # before there was a len(self.msd.getSequencesPool(chain, active=True, child=True) + 1
            n_recombinations = self.population_size - (len(self.msd.getSequencesPool(chain, active=True, child=True)))
            if n_recombinations == 0:
                print('Population is full, no recombination steps will be carried out.')
                return

            # Gather pool of sequences only from parent sequences
            if self.current_iteration == 1:
                sequence_pool_child = self.msd.getSequencesPool(chain, active=True, child=True)
                sequence_pool_parent = self.msd.getSequencesPool(chain, active=True, parent=True)
                sequence_pool = {**sequence_pool_parent, **sequence_pool_child}
                sequence_pool_indexes = list(sequence_pool.keys())
            else:
                sequence_pool = self.msd.getSequencesPool(chain, active=True, parent=True)
                sequence_pool_indexes = list(sequence_pool.keys())

            # Fill GA population by recombination of parent sequences
            recombined_parents = []
            n_recombined_children = len(self.msd.getSequencesPool(chain, active=True,
                                                                  child=True,
                                                                  recombined=True))
            n_tries = 0
            apply_mutations = False
            while n_recombined_children < n_recombinations:

                for i in range(n_recombinations - n_recombined_children):

                    # Select first parent to recombine
                    sequences_ids = [x for x in sequence_pool_indexes if x not in recombined_parents]
                    sequence1_id = self.rng.choice(sequences_ids)
                    self.countrng += 1
                    #logger.debug(f"Seq to recombine:")
                    #logger.debug(f"sequence1_id: {sequence1_id}")
                    recombined_parents.append(sequence1_id)

                    # Empty recombined parent list if it is full
                    if len(recombined_parents) == len(sequence_pool_indexes):
                        recombined_parents = []

                    # Select second parent to recombine
                    sequences_ids = [x for x in sequence_pool_indexes if x not in recombined_parents]
                    sequence2_id = self.rng.choice(sequences_ids)
                    self.countrng += 1
                    #logger.debug(f"sequence2_id: {sequence2_id}")
                    recombined_parents.append(sequence2_id)

                    # Empty recombined parent list if it is full
                    if len(recombined_parents) == len(sequence_pool_indexes):
                        recombined_parents = []

                    # Skip recombination if both indexes are equal
                    if sequence1_id == sequence2_id:
                        continue

                    # Recombine the two sequences to obtain a new child sequence
                    sequence1 = sequence_pool[sequence1_id]
                    sequence2 = sequence_pool[sequence2_id]
                    if verbose:
                        message = '\tRecombining sequence %s and sequence %s' % (sequence1_id, sequence2_id)
                        print(message)
                    child_sequence = self.recombineSequences(sequence1, sequence2, skip_assert=skip_assert)

                    if apply_mutations:
                        exists = True
                        while exists:
                            #logger.debug(
                            #    f"mutationRecombination child: {len(self.msd.getSequencesPool('A', active=True, child=True))}")
                            # Mutate sequence
                            mutated_sequence, oaa, naa = self.mutateSequence(child_sequence,
                                                                             return_aa_info=True)
                            mutated_sequence.recombinedMutated = True
                            reverted = False
                            # Check reversions for the mutated sequence
                            n_reversions = max(0, len(mutated_sequence.mutations) - self.max_mutations[chain])
                            if n_reversions > 0:
                                reverted_sequence = self.revertSequence(mutated_sequence)
                                mutated_sequence = reverted_sequence
                                mutated_sequence.reverted = True
                                reverted = True

                            exists = self.msd._checkIfSequenceExists(mutated_sequence)

                        if verbose:
                            mutation_label = ','.join([oaa[i] + str(i) + naa[i] for i in oaa])
                            if mutation_label != '':
                                print('\tSequence with index %s was mutated to %s' % (
                                    mutated_sequence.index, mutation_label))
                            if reverted and n_reversions == 1:
                                print(
                                    '\t%s mutation was randomly reverted for sequence %s to reach the maximum number of mutations' % (
                                        n_reversions, mutated_sequence.index))
                            elif reverted:
                                print(
                                    '\t%s mutations were randomly reverted for sequence %s to reach the maximum number of mutations' % (
                                        n_reversions, mutated_sequence.index))
                        child_sequence = mutated_sequence

                    # Add child sequences to MSD (repeat until solutions are unique)
                    self.msd.addSequences(child_sequence.sequence, chain, child=True, recombined=True, verbose=False)
                    #logger.debug(
                    #    f"Index:{child_sequence.index}/mutated:{child_sequence.mutated}/recombined:{child_sequence.recombined}"
                    #    f"/reverted:{child_sequence.reverted}/child:{True}/overwrite:{False}/active:{child_sequence.active}/"
                    #    f"recombinedMutated:{child_sequence.recombinedMutated}")

                # Count added sequences
                n_recombined_children = len(self.msd.getSequencesPool(chain, active=True, child=True, recombined=True))

                n_tries += 1

                #logger.debug(f"Recom: {n_recombined_children}")
                #logger.debug(f"Tries: {n_tries}")
                if n_tries == max_attempts:
                    message = 'The the maximum number of recombination attempts '
                    message += 'was exceeded. No new variants are emerging from '
                    message += 'recombining the current parents.'
                    print(message)
                    print('Recombined sequences will be mutated until new variants emerge:')
                    apply_mutations = True

        #logger.debug(f"RNG calls (fin createPopulationByRecombination): {self.countrng}")
        return apply_mutations

    def mutatePopulation(self, verbose=True):
        """
        Mutate existing recombined children sequences if no mutated sequences are
        already found in the current population,
        """

        for chain in self.msd.active_chains:

            mutated_sequences = self.msd.getSequencesPool(chain, active=True,
                                                          mutated=True, child=True)

            if mutated_sequences != {}:
                print('Mutation has already been applied in this iteration to chain %s' % chain)
                print('Skipping mutations.')
                return

            active_sequences = self.msd.getSequencesPool(chain, active=True, recombined=True, child=True)
            if active_sequences == {}:
                print('No recombined sequences were found for chain %s' % chain)
                print('Skipping mutations.')

            for index in active_sequences:

                # Mutate the parent sequence to obtain a new child sequence
                sequence = active_sequences[index]
                mutated_sequence, oaa, naa = self.mutateSequence(sequence,
                                                                 return_aa_info=True)

                if verbose:
                    mutation_label = ','.join([oaa[i] + str(i) + naa[i] for i in oaa])
                    if mutation_label != '':
                        print('\tSequence with index %s was mutated to %s' % (sequence.index, mutation_label))

                if mutated_sequence.sequence != sequence.sequence:

                    reverted = False
                    # Check reversions for the mutated sequence
                    n_reversions = max(0, len(mutated_sequence.mutations) - self.max_mutations[chain])
                    if n_reversions > 0:
                        exists = True
                        n_attempts = 0
                        while exists:
                            reverted_sequence = self.revertSequence(mutated_sequence)
                            exists = self.msd._checkIfSequenceExists(reverted_sequence, chain=chain)
                            n_attempts += 1
                            if n_attempts > 1000:
                                break
                        mutated_sequence = reverted_sequence

                        if n_reversions == 1:
                            print(
                                '\t%s mutation was randomly reverted for sequence %s to reach the maximum number of mutations' % (
                                    n_reversions, index))
                        else:
                            print(
                                '\t%s mutations were randomly reverted for sequence %s to reach the maximum number of mutations' % (
                                    n_reversions, index))

                        reverted = True

                    self.msd.addSequences(mutated_sequence.sequence, chain, sequence_index=index,
                                          mutated=True, recombined=sequence.recombined, reverted=reverted,
                                          replace=True, verbose=True, child=True)
                    #logger.debug(
                    #    f"Index:{index}/mutated:{mutated_sequence.mutated}/recombined:{sequence.recombined}/reverted:{mutated_sequence.reverted}"
                    #    f"/child:{True}/replacce:{True}/active:{mutated_sequence.active}")

    def mutateSequence(self, sequence, return_aa_info=False):
        """Sample mutations independently at the mutable positions of a sequence.

        At each selected position, draw an amino acid from the allowed alphabet.
        The current amino acid may be selected. The separate revertSequence method
        enforces the mutation-count limit during population generation.

        Parameters
        ----------
        sequence : msdSequence
            Candidate sequence, including its chain and reference sequence.
        return_aa_info : bool
            Also return the dictionaries of original and sampled amino acids.

        Returns
        -------
        msdSequence or tuple
            Mutated sequence, or the sequence and both dictionaries when
            return_aa_info is True.
        """
        chain = sequence.chain
        index = sequence.index
        mutatable_positions = self.msd.mutatable_positions[chain]

        oaa = {}
        naa = {}
        mutated_sequence = ''
        for i, s in enumerate(sequence):
            if i + 1 in mutatable_positions and self.rng.random() <= self.mutation_rate[chain]:
                self.countrng += 1
                oaa[i + 1] = s
                naa[i + 1] = self.rng.choice(mutatable_positions[i + 1])
                self.countrng += 1
                mutated_sequence += naa[i + 1]
            else:
                mutated_sequence += s

        mutated_sequence = msdSequence(mutated_sequence, chain, index, mutated=True,
                                       recombined=sequence.recombined,
                                       reverted=sequence.reverted,
                                       native_sequence=sequence.native)
        mutated_sequence.getMutations()

        if return_aa_info:
            return mutated_sequence, oaa, naa

        return mutated_sequence

    def recombineSequences(self, sequence1, sequence2, skip_assert=False):
        """Generate an msdSequence from two parent msdSequence objects.

        Retain shared substitutions and sample either parental residue with
        equal probability at differing mutable positions. Apply the sampled
        changes in random order, accepting additions only within the mutation
        count limit relative to the native sequence. skip_assert suppresses the
        final mutation-count assertion, not the limit on accepted additions.
        """

        def getNumberOfMutations(reference, target_seq):
            if len(reference) != len(target_seq):
                message = 'The given reference sequence is of different length than '
                message += "target sequence"
                raise ValueError(message)
            count = 0
            for r, s in zip(reference, target_seq):
                if r != s:
                    count += 1
            return count

        #logger.debug(f"RNG calls (ini recombineSequences): {self.countrng}")
        assert len(sequence1) == len(sequence2)
        chain = sequence1.chain
        native_sequence = sequence1.native

        # Initialise the child sequence to a list of the native sequence
        child_sequence = list(sequence1.native)

        # Set common positions into the child sequence
        for i, (s1, s2) in enumerate(zip(sequence1, sequence2)):
            if s1 == s2 and s1 != native_sequence[i]:
                child_sequence[i] = s1

        # Get recombination operations randomly in a list
        recombinations = []
        for p in self.msd.mutatable_positions[chain]:
            s1 = sequence1[p - 1]
            s2 = sequence2[p - 1]
            if s1 != s2:
                new_position = [s1, s2][self.rng.randint(0, 1)]
                self.countrng += 1
                #logger.debug(f"new positions: {new_position}")
                recombinations.append((p - 1, new_position))
        self.rng.shuffle(recombinations)
        self.countrng += 1

        # Apply recombinations
        for i, aa in recombinations:
            target = child_sequence.copy()
            target[i] = aa
            if child_sequence[i] != aa:
                assert child_sequence != target
            n_mutations = getNumberOfMutations(native_sequence, target)
            if n_mutations <= self.max_mutations[chain]:
                child_sequence = target

        # Convert child sequence back to string
        child_sequence = ''.join(child_sequence)

        # Check the number of mutations on the new child sequence
        n_mutations = getNumberOfMutations(native_sequence, child_sequence)

        if not skip_assert:
            assert n_mutations <= self.max_mutations[chain]

        child_sequence = msdSequence(child_sequence, sequence1.chain, self.msd.getNewSequenceIndex(chain),
                                     child=True,
                                     recombined=True,
                                     native_sequence=native_sequence)

        #logger.debug(f"RNG calls (fin recombineSequences): {self.countrng}")
        return child_sequence

    def revertSequence(self, sequence):
        """
        Randomly revert sequence positions to their native identity to reach the
        maximum number of mutations target.
        """

        # Define chain and native sequence
        chain = sequence.chain
        index = sequence.index
        native_sequence = self.msd.native_sequence[chain]
        assert len(sequence) == len(native_sequence)

        # Get possible reversions to apply
        n_reversions = max(0, len(sequence.mutations) - self.max_mutations[chain])
        mutation_indexes = [i for i in range(len(sequence.mutations))]

        # Get random set of reversions to apply
        np.random.seed(self.seed)
        #print(f"Np.random: {np.random.random()}")
        reversions = np.random.choice(mutation_indexes, size=n_reversions, replace=False)
        reversions = [sequence.mutations[i] for i in reversions]

        # Apply reversions to the original sequence
        reverted_sequence = list(sequence)
        for r in reversions:
            reverted_sequence[r[1] - 1] = r[0]
        reverted_sequence = ''.join(reverted_sequence)
        reverted_sequence = msdSequence(reverted_sequence, chain, index,
                                        reverted=True,
                                        mutated=sequence.mutated,
                                        recombined=sequence.recombined,
                                        native_sequence=sequence.native)

        reverted_sequence.getMutations()

        assert len(reverted_sequence.mutations) <= self.max_mutations[chain]

        return reverted_sequence

    def createPopulationSilentFile(self, state_index, silent_file):
        """
        Create a silent file containing the active population of sequences for the
        specified state.

        Parameters
        ==========
        state_index : int
            Index of the target state.
        silent_file : str
            Path to the output silent file.
        """
        # Define silent file object
        silent_file = silent(silent_file)

        # Define state
        state = self.msd.states[state_index]

        # Get sequence indexes
        sequence_indexes = []
        for chain in self.msd.active_chains:
            for index in self.msd.sequences[chain]:
                # Define sequence
                sequence = self.msd.sequences[chain][index]
                # Skip inactive sequences
                if not sequence.active:
                    continue
                sequence_indexes.append(index)
            break

        # Iterate each sequence index to create a pose object
        for index in sequence_indexes:
            tag = 'sequence_' + str(index).zfill(5)
            if tag not in silent_file.tags:  # Check if sequence is already present
                sequence_pose = state.pose.clone()
                for chain in self.msd.sequences:
                    sequence = self.msd.sequences[chain][index]

                    # Mutate state positions to the given sequence
                    mutations = self._getMutatedPositions(state.sequence[chain], sequence)
                    for m in mutations:
                        self.mutateResidue(sequence_pose, m[0], m[1])
                    ros_seq = sequence_pose.sequence()
                    seq_ini = sequence.sequence

                    ### A function should match these terms
                    if ros_seq[:-1] != seq_ini:
                        print(set(ros_seq[:-1]).difference(seq_ini))

                    #assert sequence_pose.sequence() == sequence.sequence

                # Write pose to silent file
                silent_file.write_pose(sequence_pose, tag)

        return silent_file

    def createPopulationPDBFiles(self, state_index, pdb_folder):
        """
        Create a set of PDB files containing the active population of sequences
        for the specified state.

        Parameters
        ==========
        state_index : int
            Index of the target state.
        pdb_folder : str
            Path to the output folder to store the PDB files.
        """

        if not os.path.exists(pdb_folder):
            os.mkdir(pdb_folder)

        # Define state
        state = self.msd.states[state_index]

        # Get sequence indexes
        sequence_indexes = []
        for chain in self.msd.active_chains:
            for index in self.msd.sequences[chain]:
                # Define sequence
                sequence = self.msd.sequences[chain][index]
                # Skip inactive sequences
                if not sequence.active:
                    continue
                sequence_indexes.append(index)
            break

        # Iterate each sequence index to create a pose object
        pdb_tags = []
        for index in sequence_indexes:
            tag = 'sequence_' + str(index).zfill(5)
            pdb_path = pdb_folder+'/'+tag+'.pdb'
            if not os.path.exists(pdb_path):  # Check if sequence is already present
                sequence_pose = state.pose.clone()
                for chain in self.msd.sequences:
                    sequence = self.msd.sequences[chain][index]

                    # Mutate state positions to the given sequence
                    mutations = self._getMutatedPositions(state.sequence[chain], sequence)
                    for m in mutations:
                        self.mutateResidue(sequence_pose, m[0], m[1])
                    ros_seq = sequence_pose.sequence()
                    seq_ini = sequence.sequence

                    ### A function should match these terms
                    if sequence_pose.sequence() != sequence.sequence:
                        logger.info(f"ros_seq != seq_ini")

                    #assert sequence_pose.sequence() == sequence.sequence

                # Write pose to PDB file
                sequence_pose.dump_pdb(pdb_path)
                pdb_tags.append(tag+'.pdb')

        return pdb_tags

    def mutateResidue(self, pose, mutant_position, mutant_aa):
        """
        For the given pose, mutate a target position to a new aa identity
        """
        toolbox.mutate_residue(pose, mutant_position, mutant_aa)

    def setXMLProtocol(self, xml_objects):
        """
        Give an XML containing the rosettascripts protocol to apply at each GA
        iteration.

        Parameters
        ==========
        xml_object : multistate_design.rosettaScripts.rosettaScripts.xmlScript
            XML object containing the XML protocol to evaluate the sequences.
        """
        self.xml_protocol['main'] = xml_objects['main']
        if 'apo' in xml_objects:
            self.xml_protocol['apo'] = xml_objects['apo']

    def selectParentsByNonDominatedRank(self, iteration, objectives, percentage=50.0, verbose=True,
                                        bias_type='max_energy', KT_min=0.5, KT_update=10, max_energy=10,
                                        max_energy_state=1, distances=None, distances_thresholds=None,
                                        filters=None, dynamic_filters=False):
        """Select distinct parents for the next generation by non-dominated rank.

        Rank the current and, when available, preceding generation's score
        records. Select int(population_size * percentage / 100) parents using
        the requested bias and filters. The default energy-window bias uses
        total_score in state 1; see docs/METHOD.md for the selection rules.
        """
        # Check bias type for rank selection.
        sequence_pool_child = self.msd.getSequencesPool('A', active=True, child=True)
        sequence_pool_parent = self.msd.getSequencesPool('A', active=True, parent=True)
        sequence_pool = {**sequence_pool_parent, **sequence_pool_child}
        #logger.debug(f"Sequence_pool (ini selectParentsByNonDominatedRank): ")
        #[logger.debug(seq[1].debugPrint()) for seq in sequence_pool.items()]

        implemented_bias = ['crowding', 'boltzmann', 'max_energy']
        if bias_type not in implemented_bias:
            message = 'Unknown bias type: %s ' % bias_type
            message += 'Implement biases are:' + str(implemented_bias)
            raise ValueError(message)

        # Read scores from the state score files
        if iteration > 1:
            iterations = [iteration - 1, iteration]  # Include previous iterations population.
        else:
            iterations = [iteration]

        # Read iteration data for selected interations
        iteration_data = self.readIterationScores(iterations)

        to_keep = int(self.population_size * percentage / 100)

        # Calculate NDS ranks for all sequences.
        iteration_data = self.assignNonDominatedRanks(iteration_data, objectives, distances, to_keep,
                                                      distances_thresholds=distances_thresholds,
                                                      filters=filters, dynamic_filters=dynamic_filters)

        # Check that the eligible distinct sequences can satisfy the parent quota
        # before entering any bias-specific selection loop.
        import math as _math

        eligible_labels = list(iteration_data.index.get_level_values('Sequence'))
        distinct_eligible = set(eligible_labels)

        if to_keep < 1:
            raise ValueError(
                'the requested parent quota is %s: population_size=%s with '
                'percentage=%s leaves nothing to select.'
                % (to_keep, self.population_size, percentage))
        if not distinct_eligible:
            raise ValueError('no eligible sequences were read for iteration(s) %s, so '
                             '%s parents cannot be selected.' % (iterations, to_keep))
        if to_keep > len(distinct_eligible):
            raise ValueError(
                'cannot select %s distinct parents from %s distinct eligible '
                'sequence(s). Lower percentage or raise the population size; the '
                'quota is not silently reduced.'
                % (to_keep, len(distinct_eligible)))

        # The state the bias reads must exist and carry usable scores.
        if bias_type in ('max_energy', 'boltzmann'):
            bias_state = max_energy_state if bias_type == 'max_energy' else 1
            state_rows = iteration_data[
                iteration_data.index.get_level_values('State') == bias_state]
            if state_rows.empty:
                raise ValueError(
                    'bias %r reads state %s, which has no rows in this iteration '
                    '(states present: %s).'
                    % (bias_type, bias_state,
                       sorted(set(iteration_data.index.get_level_values('State')))))
            if 'total_score' not in state_rows.columns:
                raise ValueError('bias %r needs a total_score column; columns present: '
                                 '%s.' % (bias_type, list(state_rows.columns)))
            bad = [v for v in state_rows['total_score']
                   if not isinstance(v, (int, float)) or _math.isnan(float(v))
                   or _math.isinf(float(v))]
            if bad:
                raise ValueError(
                    'bias %r found %s non-finite total_score value(s) in state %s; '
                    'selection would be undefined.' % (bias_type, len(bad), bias_state))
            if len(set(state_rows.index.get_level_values('Sequence'))) < to_keep:
                raise ValueError(
                    'state %s carries only %s distinct sequence(s) but %s parents are '
                    'requested.' % (bias_state, len(set(
                        state_rows.index.get_level_values('Sequence'))), to_keep))

        # Select sequences based on the NSD ranks
        selected_sequences = []

        # A pass budget for the quota loops below. Each pass must make progress; if a
        # sweep adds nothing the loop cannot converge and is stopped explicitly rather
        # than spinning. Feasible selections finish well inside this.
        _max_passes = max(100, 10 * to_keep)

        # Get front according to different strategies

        if bias_type == 'crowding':
            n_missing = to_keep
            for rank in iteration_data.index.levels[3]:
                if n_missing <= 0:
                    break
                rank_data = iteration_data[iteration_data.index.get_level_values('ND Ranks') == rank]

                # Bias rank selection according to the rank front crowding value
                # Add all sequences if missing are less than the rank members
                if rank_data.shape[0] < n_missing:
                    for sequence in rank_data.index.get_level_values('Sequence'):
                        if sequence not in selected_sequences:
                            selected_sequences.append(sequence)

                # Select sequences with the smallest reciprocal-distance crowding values.
                else:
                    rank_data = self.assignCrowdingDistance(rank_data, objectives)
                    count = 0
                    for sequence in rank_data.sort_values('Crowding').index.get_level_values('Sequence'):
                        # State-specific rows repeat sequence labels; count each parent once.
                        if sequence in selected_sequences:
                            continue
                        selected_sequences.append(sequence)
                        count += 1
                        if count == n_missing:
                            break
                n_missing = to_keep - len(selected_sequences)

        elif bias_type == 'boltzmann':
            KT = KT_min
            iteration_count = 0
            _passes = 0
            while len(selected_sequences) < to_keep:
                _before = len(selected_sequences)
                _passes += 1
                if _passes > _max_passes:
                    raise ValueError(
                        'boltzmann selection did not reach the quota of %s after %s '
                        'sweeps (held %s). Stopping rather than looping; check the '
                        'population size, percentage and score spread.'
                        % (to_keep, _max_passes, len(selected_sequences)))
                for rank in iteration_data.index.levels[3]:
                    rank_data = iteration_data[iteration_data.index.get_level_values('ND Ranks') == rank]
                    rank_data = self.assingBoltzmannBias(rank_data, ('total_score', 1))
                    rank_data = rank_data.sort_values('Bias', ascending=False)  # Sort by probability
                    rank_sequences = rank_data.index.get_level_values('Sequence')
                    probabilities = rank_data['Bias']
                    for p, sequence in zip(probabilities, rank_sequences):
                        if sequence not in selected_sequences and p >= self.rng.random():
                            self.countrng += 1
                            if len(selected_sequences) < to_keep:
                                selected_sequences.append(sequence)
                if len(selected_sequences) == to_keep:
                    break

                iteration_count += 1
                if iteration_count % KT_update == 0:
                    KT += 0.1

        elif bias_type == 'max_energy':
            _passes = 0
            while len(selected_sequences) < to_keep:
                _passes += 1
                _held_before = len(selected_sequences)
                if _passes > _max_passes:
                    raise ValueError(
                        'max_energy selection did not reach the quota of %s after %s '
                        'window expansions (held %s). Stopping rather than looping.'
                        % (to_keep, _max_passes, len(selected_sequences)))
                for rank in iteration_data.index.levels[3]:
                    rank_data = iteration_data[iteration_data.index.get_level_values('ND Ranks') == rank]
                    state_data = rank_data[rank_data.index.get_level_values('State') == max_energy_state]
                    sequences = state_data[state_data['total_score'] <= state_data['total_score'].min() + max_energy]
                    for index in sequences.sort_values('total_score').index:
                        # Count each selected sequence only once across the passes.
                        if (len(selected_sequences) < to_keep
                                and index[1] not in selected_sequences):
                            selected_sequences.append(index[1])

                if len(selected_sequences) == to_keep:
                    break

                # If a pass selects no new parent, advance directly to the smallest
                # energy window that can admit another sequence. Otherwise widen by 1 REU.
                if len(selected_sequences) == _held_before:
                    _next_boundary = None
                    for rank in iteration_data.index.levels[3]:
                        rank_data = iteration_data[
                            iteration_data.index.get_level_values('ND Ranks') == rank]
                        state_data = rank_data[
                            rank_data.index.get_level_values('State') == max_energy_state]
                        if state_data.empty:
                            continue
                        floor = state_data['total_score'].min()
                        for idx, row in state_data.iterrows():
                            if idx[1] in selected_sequences:
                                continue
                            needed = row['total_score'] - floor
                            if needed > max_energy and (_next_boundary is None
                                                        or needed < _next_boundary):
                                _next_boundary = needed
                    if _next_boundary is None:
                        raise ValueError(
                            'max_energy selection holds %s of %s parents and no '
                            'further eligible sequence exists at any window width.'
                            % (len(selected_sequences), to_keep))
                    max_energy = _next_boundary
                else:
                    max_energy += 1  # Add one to max energy for next iteration

        selected_sequences = sorted(selected_sequences)
        assert len(selected_sequences) == to_keep

        # Set as parent the selected sequences and deactivate the rest
        message = 'Setting %%%s of sequences as parents ' % percentage
        message += 'based on their non-dominant ranks and a %s bias:' % bias_type
        print(message)
        if bias_type == 'boltzmann':
            print('\tMaximum KT used for bias: %.2f [REU]' % KT)
        elif bias_type == 'max_energy':
            print('\tMaximum energy used for bias: %.2f [REU]' % max_energy)

        for chain in self.msd.sequences:
            for index in self.msd.sequences[chain]:
                sequence = self.msd.sequences[chain][index]
                if sequence.label in selected_sequences:
                    if verbose:
                        print('\tSetting sequence %s from chain %s as parent.' % (index, chain))
                    sequence.parent = True
                    sequence.active = True
                    sequence.child = False
                if not sequence.active:
                    continue

                if sequence.label not in selected_sequences:
                    if verbose:
                        print('\tDeactivating sequence %s from chain %s' % (index, chain))
                    sequence.active = False
                    sequence.parent = False
                    sequence.child = False
        sequence_pool_child = self.msd.getSequencesPool('A', active=True, child=True)
        sequence_pool_parent = self.msd.getSequencesPool('A', active=True, parent=True)
        sequence_pool = {**sequence_pool_parent, **sequence_pool_child}
        #logger.debug(f"Sequence_pool (fin selectParentsByNonDominatedRank):")
        #[logger.debug(seq[1].debugPrint()) for seq in sequence_pool.items()]

    def assignCrowdingDistance(self, data, objectives):
        """
        """
        objectives_data = self.getObjectivesData(data, objectives)
        coordinates = []
        sequences = []
        for row in objectives_data.iterrows():
            objs = np.array(row[1:][0])
            coordinates.append(objs)
            sequences.append(row[0])
        coordinates = np.array(coordinates)

        # Calculate distance matrix
        M = np.zeros((len(coordinates), len(coordinates)))
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if i > j:
                    M[i][j] = np.linalg.norm(coordinates[i] - coordinates[j])
                    M[j][i] = M[i][j]

        # Calculate crowding values
        crowding = np.sum(np.reciprocal(M, out=M, where=M != 0), axis=0)
        crowding = {s: c for s, c in zip(sequences, crowding)}

        # Assign zero crowding value to the selected optimum for each objective.
        best_sequences = []
        for o in objectives_data:
            # Use the same optimisation directions as non-dominated ranking.
            # Sequence-level objectives use chain labels rather than state indices.
            if self.netsolp_label in o:
                ascending = False      # solubility is maximised
            elif 'Potts Energy' in o:
                ascending = True       # Potts energy is minimised
            else:
                state = int(o.split('_')[0])
                if state in self.msd.positive_states:
                    ascending = True   # positive states are minimised
                elif state in self.msd.negative_states:
                    ascending = False  # negative states are maximised
                else:
                    # A structural objective requires a defined state direction.
                    raise ValueError(
                        'objective %r refers to state %s, which is neither a positive '
                        'nor a negative state (positive: %s, negative: %s), so its '
                        'optimisation direction is undefined.'
                        % (o, state, list(self.msd.positive_states),
                           list(self.msd.negative_states)))
            sorted_values = objectives_data.sort_values(o, ascending=ascending)
            best_sequences.append(sorted_values.index.get_level_values('Sequence')[0])

        crowding = [crowding[s] if s not in best_sequences else 0 for s in data.index.get_level_values('Sequence')]

        data = data.copy()
        data['Crowding'] = crowding

        return data

    def assingBoltzmannBias(self, data, objective, KT=1.2):

        objective_data = self.getObjectivesData(data, objective)
        sequences = []
        for row in objective_data.iterrows():
            sequences.append(row[0])

        objective, state = objective  # Unpack objective
        o = '1_' + objective
        total_energy = objective_data[o]
        energy_minimum = total_energy.min()
        relative_energy = total_energy - energy_minimum
        Z = np.sum(np.exp(-relative_energy / KT))
        probability = np.exp(-relative_energy / KT) / Z
        probability = probability / probability.max()
        boltzmann = {s: c for s, c in zip(sequences, probability)}

        boltzmann = [boltzmann[s] for s in data.index.get_level_values('Sequence')]

        data = data.copy()
        data['Bias'] = boltzmann

        return data

    def getObjectivesData(self, data, objectives):
        """Assemble one objective record per candidate sequence.

        Structural objectives are supplied as (score term, state) pairs. The input
        is indexed by (Iteration, Sequence, State). Required structural states must
        contain the same (Iteration, Sequence) identities; scores are aligned by
        those identities regardless of row order. Repeated keys, mismatched identity
        sets and invalid objective values raise ValueError.

        Sequence-level Potts and NetSolP values are checked for consistency across
        a sequence's structural states and reduced to one value per chain and
        sequence. The output is indexed by Sequence; structural columns use the
        state index followed by the score term, and sequence-level columns use the
        chain followed by the score name. Sequence labels must be unique across the
        iterations included in the comparison.
        """

        # Transform single objective tuple into a list
        if isinstance(objectives, tuple):
            objectives = [objectives]

        for level in ('Iteration', 'Sequence', 'State'):
            if level not in (data.index.names or []):
                raise ValueError(
                    'objective data must be indexed by (Iteration, Sequence, State); '
                    'the given data is indexed by %s. Values cannot be aligned by '
                    'identity without those keys.' % (list(data.index.names),))

        # No row may repeat a full (Iteration, Sequence, State) key. The reader rejects
        # this already, but a frame handed in directly - or one with only sequence-level
        # objectives, where no cross-state comparison would notice - must be checked
        # here too: a repeated state key makes the value for that identity ambiguous.
        if data.index.has_duplicates:
            repeated = sorted(set(data.index[data.index.duplicated()]))
            raise ValueError(
                'objective data contains %s repeated (Iteration, Sequence, State) '
                'key(s), for example %s; the value for each identity is ambiguous.'
                % (len(repeated), repeated[:3]))

        iteration_level = data.index.get_level_values('Iteration')
        sequence_level = data.index.get_level_values('Sequence')
        state_level = data.index.get_level_values('State')

        def keys_for(mask):
            """The (Iteration, Sequence) identity of the selected rows."""
            return pd.MultiIndex.from_arrays(
                [iteration_level[mask], sequence_level[mask]],
                names=['Iteration', 'Sequence'])

        def describe(index, limit=3):
            return list(index[:limit])

        state_objectives = [o for o in objectives if isinstance(o, tuple)]
        sequence_objectives = [o for o in objectives if not isinstance(o, tuple)]

        # The reference identity universe. A state-specific objective defines it from its
        # own state; with only sequence-level objectives there is no state to prefer, so
        # every identity present is used.
        if state_objectives:
            ref_state = state_objectives[0][1]
            ref_mask = np.asarray(state_level == ref_state)
            if not ref_mask.any():
                raise ValueError(
                    'the reference state %s has no rows in the given objective data; '
                    'states present: %s.'
                    % (ref_state, sorted(set(state_level))))
            reference = keys_for(ref_mask)
            ref_description = 'reference state %s' % (ref_state,)
        else:
            ref_state = None
            reference = pd.MultiIndex.from_arrays(
                [iteration_level, sequence_level],
                names=['Iteration', 'Sequence']).unique()
            ref_description = 'the sequences present'

        if reference.has_duplicates:
            repeated = sorted(set(reference[reference.duplicated()]))
            raise ValueError(
                '%s lists %s (Iteration, Sequence) key(s) more than once, for example '
                '%s; the association of scores to sequences is ambiguous.'
                % (ref_description.capitalize(), len(repeated), repeated[:3]))

        objectives_data = {}

        for o in objectives:

            if o in ('netsolp', 'potts_energy'):
                # One value per sequence, broadcast across that sequence's states.
                if o == 'netsolp':
                    labels = [self.netsolp_label]
                else:
                    labels = ['Potts Energy']

                for chain in self.msd.active_chains:
                    for label in labels:
                        column = chain + '_' + label
                        if column not in data:
                            message = f'The given objective "{column}" was not found in the computed objectives:\n'
                            message += str(list(data.keys()))
                            raise ValueError(message)

                        per_row = pd.Series(
                            data[column].to_numpy(),
                            index=pd.MultiIndex.from_arrays(
                                [iteration_level, sequence_level],
                                names=['Iteration', 'Sequence']))

                        # Consistency across the states of one identity. The reader
                        # broadcasts a single value, so anything else means the frame was
                        # assembled from disagreeing sources.
                        spread = per_row.groupby(level=['Iteration', 'Sequence']).nunique(
                            dropna=False)
                        inconsistent = spread.index[spread.to_numpy() > 1]
                        if len(inconsistent):
                            raise ValueError(
                                'objective %r holds more than one value for %s '
                                'sequence identity/identities across their states, for '
                                'example %s. A sequence-level objective must carry one '
                                'value per sequence; combining disagreeing values is '
                                'not defined.'
                                % (column, len(inconsistent),
                                   describe(inconsistent)))

                        reduced = per_row.groupby(
                            level=['Iteration', 'Sequence']).first()
                        missing = reference.difference(reduced.index)
                        if len(missing):
                            raise ValueError(
                                'objective %r has no value for %s of the sequences in '
                                '%s, for example %s.'
                                % (column, len(missing), ref_description,
                                   describe(missing)))
                        objectives_data[column] = reduced.reindex(reference).to_numpy()

            else:
                # Split objective
                o, state = o

                # Check if objective was calculated
                if o not in data:
                    message = f'The given objective "{o}" was not found in the computed objectives:\n'
                    message += str(list(data.keys()))
                    raise ValueError(message)

                state_mask = np.asarray(state_level == state)
                if not state_mask.any():
                    raise ValueError(
                        'the objective %r was requested for state %s, which has no rows '
                        'in the given objective data; states present: %s.'
                        % (o, state, sorted(set(state_level))))

                state_keys = keys_for(state_mask)
                if state_keys.has_duplicates:
                    repeated = sorted(set(state_keys[state_keys.duplicated()]))
                    raise ValueError(
                        'state %s lists %s (Iteration, Sequence) key(s) more than once, '
                        'for example %s; the association of scores to sequences is '
                        'ambiguous.' % (state, len(repeated), repeated[:3]))

                # Compare the FULL key sets, both directions, before aligning anything.
                missing = reference.difference(state_keys)
                extra = state_keys.difference(reference)
                if len(missing) or len(extra):
                    raise ValueError(
                        'state %s does not carry the same sequences as %s: %s missing '
                        '(e.g. %s), %s unexpected (e.g. %s). Objective values are '
                        'matched by sequence identity, and a mismatched key set is not '
                        'resolved by row position.'
                        % (state, ref_description, len(missing), describe(missing),
                           len(extra), describe(extra)))

                values = pd.Series(data[o].to_numpy()[state_mask], index=state_keys)
                objectives_data[str(state)+'_'+o] = values.reindex(reference).to_numpy()

        objectives_data = pd.DataFrame(objectives_data, index=reference)

        # Preserve the published API: indexed by Sequence. Only safe while each Sequence
        # label is one identity; across iterations it need not be, and guessing how to
        # combine them would change selection semantics.
        sequence_index = objectives_data.index.get_level_values('Sequence')
        if sequence_index.has_duplicates:
            repeated = sorted(set(sequence_index[sequence_index.duplicated()]))
            iterations = sorted(set(objectives_data.index.get_level_values('Iteration')))
            raise ValueError(
                'the same sequence label occurs in more than one iteration (%s repeated '
                'label(s), for example %s; iterations present: %s). Downstream '
                'selection treats a sequence label as a unique identity, so these '
                'cannot be combined without changing its meaning.'
                % (len(repeated), repeated[:3], iterations))
        objectives_data.index = pd.Index(sequence_index, name='Sequence')

        # Every objective that reaches dominance must be numeric and finite: a
        # non-numeric column cannot be compared, and NaN or inf makes the comparison
        # undefined. Both are rejected here rather than carried into ranking.
        for column in objectives_data.columns:
            values = objectives_data[column]
            # The dtype itself has to be numeric. Attempting a conversion is not a
            # sufficient test: a column of numeric-looking strings such as '10' and '2'
            # converts without complaint here, yet assignNonDominatedRanks compares the
            # stored column directly, where '10' < '2' holds lexicographically and the
            # fronts come out wrong. Booleans are excluded for the same reason - they
            # are not a real objective value. Numeric input is required, not inferred.
            if (not pd.api.types.is_numeric_dtype(values)
                    or pd.api.types.is_bool_dtype(values)
                    or pd.api.types.is_complex_dtype(values)):
                raise ValueError(
                    'objective %r is not numeric (dtype %s), so dominance comparisons '
                    'are undefined. Objective values must be real numbers, not strings '
                    'or booleans, even when they look numeric. Example value: %r.'
                    % (column, values.dtype,
                       values.iloc[0] if len(values) else None))
            numeric = values.to_numpy(dtype=float)
            not_finite = ~np.isfinite(numeric)
            if not_finite.any():
                bad = sorted(set(values.index[not_finite]))
                raise ValueError(
                    'objective %r is not finite for %s sequence(s), for example %s; '
                    'dominance comparisons would be undefined.'
                    % (column, len(bad), bad[:3]))

        return objectives_data

    def assignNonDominatedRanks(self, data, objectives, distances, to_keep, distances_thresholds=None,
                                filter_incr=0.5, filters=None, dynamic_filters=False):
        """Assign successive fronts using strict dominance across all objectives.

        Apply any configured row-level score and distance thresholds before
        assembling the per-sequence objective table. A candidate dominates
        another only when strictly better on every objective, respecting the
        direction of each score. See docs/METHOD.md for filter and rank semantics.
        """

        # Filter by distances if given
        if distances or filters:

            dynamic_metrics = {} # Declare filter labels here
            metric_data = data.copy()  # bind before either branch (filters-only path)

            if distances:
                # Combine distances as metrics
                for metric in distances:
                    distance_labels = []
                    for distance in distances[metric]:
                        chain1, resid1, atomname1 = distance[0]
                        chain2, resid2, atomname2 = distance[1]
                        label1 = chain1+'_'+str(resid1)+'_'+atomname1
                        label2 = chain2+'_'+str(resid2)+'_'+atomname2
                        label = 'distance_'+label1+'-'+label2
                        distance_labels.append(label)

                    metric_data[metric] = metric_data[distance_labels].min(axis=1)

                # Set distance thresholds if given
                if distances_thresholds:
                    dynamic_metrics = {metric: distances_thresholds[metric] for metric in distances}
                else:
                    dynamic_metrics = {metric: 3.5 for metric in distances}

            # Add filter labels and thresholds
            if filters:
                for filter in filters:
                    dynamic_metrics[filter[0]] = filter[1]

            _dyn_passes = 0
            _MAX_DYN_PASSES = 1000
            dist_restrictive = None
            while True:
                # apply the filters to the dataframe
                max_restrictive = 0
                filtered_metric_data = metric_data.copy()

                for col in metric_data.columns:
                    if col in dynamic_metrics:
                        prev_len = len(filtered_metric_data)

                        # Filter by threshold for the specific distance
                        filtered_metric_data = filtered_metric_data[filtered_metric_data[col] < dynamic_metrics[col]]
                        post_len = len(filtered_metric_data)

                        # Look for the most restrictive column
                        if (prev_len - post_len) >= max_restrictive:
                            max_restrictive = prev_len - post_len
                            dist_restrictive = col

                if dynamic_filters:
                    if to_keep < len(filtered_metric_data):
                        break
                    # Bound threshold relaxation and require a reachable row-count
                    # target and a restrictive metric that can be relaxed.
                    _dyn_passes += 1
                    if dist_restrictive is None:
                        raise ValueError(
                            'dynamic filters cannot advance: no metric column was '
                            'restrictive, so there is nothing to relax. Metrics '
                            'configured: %s; columns present: %s.'
                            % (sorted(dynamic_metrics), list(metric_data.columns)))
                    if dist_restrictive not in metric_data.columns:
                        raise ValueError(
                            'dynamic filters reference metric %r, which is not a column '
                            'of the score data (columns: %s).'
                            % (dist_restrictive, list(metric_data.columns)))
                    if to_keep >= len(metric_data):
                        raise ValueError(
                            'dynamic filters cannot reach the target: %s rows are '
                            'required but the unfiltered data holds only %s, so no '
                            'threshold relaxation can satisfy it.'
                            % (to_keep + 1, len(metric_data)))
                    if _dyn_passes > _MAX_DYN_PASSES:
                        raise ValueError(
                            'dynamic filters did not reach the target of more than %s '
                            'rows after %s relaxations (last count %s, most restrictive '
                            'metric %r). Stopping rather than looping.'
                            % (to_keep, _MAX_DYN_PASSES, len(filtered_metric_data),
                               dist_restrictive))
                    dynamic_metrics[dist_restrictive] += filter_incr
                else:
                    break

        else:
            filtered_metric_data = data.copy()

        # Create data frame containing all the objectives' values for each sequence
        objectives_data = self.getObjectivesData(filtered_metric_data, objectives)

        data = filtered_metric_data

        ranks = {}  # For storing rank values for each sequence
        assigned = []  # For storing already assigned ranks

        # Every structural objective must have a defined optimisation direction
        # before ranking, so that each objective contributes to dominance.
        for _objective in objectives_data.columns:
            if self.netsolp_label in _objective or 'Potts Energy' in _objective:
                continue
            _state = int(_objective.split('_')[0])
            if (_state not in self.msd.positive_states
                    and _state not in self.msd.negative_states):
                raise ValueError(
                    'objective %r refers to state %s, which is neither a positive nor '
                    'a negative state (positive: %s, negative: %s). Its optimisation '
                    'direction is undefined, so it cannot take part in dominance.'
                    % (_objective, _state, list(self.msd.positive_states),
                       list(self.msd.negative_states)))

        # (considering negative and positive selections)
        rank_count = 1
        data = data.copy()
        filtered_data = objectives_data
        while filtered_data.shape[0] > 0:
            for index, value in filtered_data.iterrows():
                filtered = filtered_data
                for o in filtered:
                    if self.netsolp_label in o:
                        filtered = filtered[filtered[o] > value[o]]
                    elif 'Potts Energy' in o:
                        filtered = filtered[filtered[o] < value[o]]
                    else:
                        state = int(o.split('_')[0])
                        if state in self.msd.positive_states:
                            filtered = filtered[filtered[o] < value[o]]
                        if state in self.msd.negative_states:
                            filtered = filtered[filtered[o] > value[o]]

                if filtered.shape[0] == 0:
                    ranks[index] = rank_count
                    assigned.append(index)
            filtered_data = filtered_data[~filtered_data.index.isin(assigned)]
            rank_count += 1

        #logger.debug(f"Sequences_ranks: {ranks}")
        sequences_ranks = []
        for index in data.index:
            sequence_index = ranks[index[1]]
            sequences_ranks.append(sequence_index)

        data.reset_index(inplace=True)
        data['ND Ranks'] = sequences_ranks
        data.set_index(['Iteration', 'Sequence', 'State', 'ND Ranks'], inplace=True)

        return data

    def selectParentsByFitness(self, iteration, percentage=50.0, verbose=True):
        """
        Select parents by evaluating the fitness function on the states' populations.
        Only the given percentage of the best fit parents will be kept to give origin
        to next generation. A random fraction of sequences (defined by the elites_fraction
        parameter) with lower fitness than the fitness_threshold will also be passed
        to the next generation.

        Parameters
        ==========
        iteration : int
            Number of the GA iteration.
        percentage : float
            The percentage of the best fit parents to keep for the next iteration.
        """
        #logger.debug(f"RNG calls (ini selectParentsByFitness): {self.countrng}")
        # Read the scores from the score files
        scores = {}
        for state in self.msd.states:
            #score_file = self.folders[iteration]['output'] + '/' + str(state).zfill(2) + '_population.sc'
            score_file = self.folders[iteration]['output'] + '/' + str(state).zfill(2) + '_population.out'

            # Check that score file exists
            if not os.path.exists(score_file):
                message = 'Output score file for %s state with index %s not found. ' % (self.msd.states[state], state)
                message += 'Check that iteration %s has finish running.' % iteration
                raise ValueError(message)

            # Add scores to energy files
            scores[state] = self.addStateEnergyToSequences(state, score_file)

        # Get active sequences
        for chain in self.msd.active_chains:
            active_sequences = self.msd.getSequencesPool(chain, active=True)

        # Calculate the fitness function for each sequence
        fitness = None
        for state in self.msd.positive_states:
            # Get total scores array
            total_score = []
            for index in active_sequences:
                total_score.append(active_sequences[index].states_energy[state])
            total_score = np.array(total_score)

            # Add scores from positive states
            if isinstance(fitness, type(None)):
                fitness = total_score - total_score.min()
            else:
                fitness += total_score - total_score.min()

        for state in self.msd.negative_states:
            # Get total scores array
            total_score = []
            for index in active_sequences:
                total_score.append(active_sequences[index].states_energy[state])
            total_score = np.array(total_score)

            # Subtract scores from negative states
            if isinstance(fitness, type(None)):
                fitness = -(total_score - total_score.min())
            else:
                fitness -= (total_score - total_score.min())

        # Filter models by fitness function
        to_keep = int(fitness.shape[0] * percentage / 100)
        fitness_threshold = list(sorted(fitness))[to_keep]

        # Create fitness dictionary by sequence index
        fitness = {index: value for index, value in zip(active_sequences, fitness)}

        # Get indexes of sequences to filter out by fitness
        parent_indexes = {}
        for chain in self.msd.active_chains:
            parent_indexes[chain] = []
            for index in fitness:
                if fitness[index] <= fitness_threshold:
                    parent_indexes[chain].append(index)

        fitness_values = np.array([fitness[index] for index in fitness])

        # Remove less fit sequences
        print('Setting %%%s of sequences as parents based on their fitness scores:' % percentage)
        print('\tMax fitness: %s' % fitness_values.max())
        print('\tMin fitness: %s' % fitness_values.min())
        print('\tFitness selection threshold: %s' % fitness_threshold)
        print()
        elite_pool = []
        for chain in self.msd.sequences:
            for index in self.msd.sequences[chain]:
                sequence = self.msd.sequences[chain][index]

                # Skip inactive sequences
                if not sequence.active:
                    continue

                if index not in parent_indexes[chain]:
                    if verbose:
                        print('\tDeactivating sequence %s from chain %s with a fitness of %s' % (
                            index, chain, fitness[index]))
                    sequence.active = False
                    sequence.parent = False
                    sequence.child = False
                    elite_pool.append(sequence)
                else:
                    if verbose:
                        print('\tSetting sequence %s from chain %s with fitness of %s as parent.' % (
                            index, chain, fitness[index]))
                    sequence.parent = True
                    sequence.active = True
                    sequence.child = False
                    sequence.recombined = False
                    sequence.mutated = False

            # Select elite sequnces
            elite_sequences = []
            iteration_elites = 100
            for i in range(self.niteration - 1, iteration_elites):
                elite_sequence = self.rng.choice([s for s in elite_pool if s not in elite_sequences])
                self.countrng += 1
                elite_sequences.append(elite_sequence)
                elite_sequence.activate()
                elite_sequence.parent = True
                elite_sequence.child = False
                elite_sequence.recombined = False
                elite_sequence.mutated = False
                print('\tSetting sequence %s from chain %s with fitness of %s as elite.' % (
                    elite_sequence.index, chain, fitness[elite_sequence.index]))
            assert len(elite_sequences) == self.n_elites
        #logger.debug(f"RNG calls (fin selectParentsByFitness): {self.countrng}")

    def addStateEnergyToSequences(self, state, score_file):
        """
        Add state energy information to MSD sequences from a score file.

        Parameters
        ==========
        state : int
            Index of MSD state to add energies.
        score_file : str
            Path to the score file where to read energies.

        Returns
        =======
        scores : pd.DataFrame
            Dataframe containing the scores from the score file.
        """

        # Read the scores from the score files
        if not os.path.exists(score_file):
            message = 'Output score file for state %s with index %s not found. ' % (self.msd.states[state], state)
            raise ValueError(message)
        scores = readScoreFile(score_file, keep_duplicate_rows=True,
                               normalise_total_score=True)
        if scores is None or scores.empty or 'total_score' not in scores:
            raise ValueError('No usable total_score records in %s.' % score_file)
        labels = ['_'.join(str(tag).split('_')[:2]) for tag in scores.index]
        if len(set(labels)) != len(labels):
            raise ValueError('Repeated sequence identities in %s; state energies '
                             'were not assigned.' % score_file)

        # Resolve every identity before updating any sequence; tied scores do not
        # make distinct sequence records interchangeable.
        assignments = []
        for label, (_, score) in zip(labels, scores.iterrows()):
            for chain in self.msd.sequences:
                sequence = self.msd.getSequenceByLabel(label, chain)
                if sequence is None:
                    raise ValueError('Unknown sequence %s for chain %s in %s; '
                                     'state energies were not assigned.' %
                                     (label, chain, score_file))
                assignments.append((sequence, score['total_score']))
        for sequence, energy in assignments:
            sequence.addStateEnergy(state, energy)

        return scores

    def _getMutatedPositions(self, native_sequence, target_sequence):
        """
        Compare target sequence to native to obtain the mutated positions

        Parameters
        ==========
        native_sequence : str
            Native sequence
        target_sequence : str
            Target sequence

        Returns
        =======
        mutations : list
            List of tuples containing the mutated positions and AA identities.
        """

        if isinstance(native_sequence, msdSequence):
            native_sequence = native_sequence.sequence

        if isinstance(target_sequence, msdSequence):
            target_sequence = target_sequence.sequence

        assert len(native_sequence) == len(target_sequence)

        mutations = []
        for i, (ns, ts) in enumerate(zip(native_sequence, target_sequence)):
            if ns != ts:
                mutations.append((i + 1, ts))

        return mutations

    def _create_first_population(self, sequence_init, chain, n_missing, mutated_seq_pct):
        """
        Creates the initial mutated sequences from the sequences that already exist

        Parameters
        ==========
        sequence_init : dict
            Initial sequence pool
        chain : str
            PDB ID of the active sequences to get.
        n_missing: int
            number of the initial missing sequences
        mutated_seq_pct: float
            percentage of the initial sequences that will get by mutation

        """
        #logger.debug(f"RNG calls (ini _create_first_population): {self.countrng}")
        index = self.population_size - n_missing + 1
        print(f"Populating {mutated_seq_pct * 100}% of the {self.population_size} total population")
        if index > self.population_size * mutated_seq_pct:
            print(f"Population already at {mutated_seq_pct * 100}%, no mutations will occur")

        while index <= self.population_size * mutated_seq_pct:
            print(f"Creating mutated sequence {index} of {self.population_size * mutated_seq_pct}")
            exist = True
            if len(sequence_init) > 1:
                sequence_to_mutate = sequence_init[self.rng.randrange(1, len(sequence_init))]
                self.countrng += 1
            else:
                sequence_to_mutate = sequence_init[1]
            while exist:
                mutated_sequence = self.mutateSequence(sequence_to_mutate)
                exist = self.msd._checkIfSequenceExists(mutated_sequence, chain=chain)

            self.msd.addSequences(mutated_sequence.sequence, chain, sequence_index=index, mutated=True, child=True,
                                  replace=True, verbose=False, active=True)
            #logger.debug(f"Index:{index}/mutated:{True}/recombined:{False}/reverted:{False}"
            #             f"/child:{True}/overwrite:{True}/active:{True}/firstPopu:{True}")
            index += 1

    def get_seed(self):
        """
        Get the seed which is using random
        Returns
        =======
        seed : int
            Seed
        """
        return self.seed

    def set_seed(self, seed):
        """
        Set the seed to use with random
        Parameters
        ==========
        seed : int
            Seed
        """
        self.seed = seed
        self.rng.seed(self.seed)


def round_half_up(n, decimals=0):
    multiplier = 10 ** decimals
    return int(floor(n * multiplier + 0.5) / multiplier)
