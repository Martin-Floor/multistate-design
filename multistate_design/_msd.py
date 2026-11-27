from pyrosetta import init, pose_from_file, Pose, Vector1, rosetta
import os

from ._state import msdState
from ._sequence import msdSequence
from ._aminoacids import protein_aa

class msd:
    """Collect structural states, sequence populations and the mutation library for design."""
    def __init__(self, sugars=False):
        """Initialise the design container and PyRosetta."""
        self.states = {}
        self.positive_states = []
        self.negative_states = []
        self.sequences = {}
        self.n_states = 0
        self.n_sequences = {}
        self.active_chains = []
        self.mutatable_positions = {}
        self.allowed_aminoacids = {}
        self.params_files = []
        self.patches_files = []
        self.native_sequence = None

        init_options = ''
        if sugars:
            init_options =  '-include_sugars '
            init_options += '-write_pdb_link_records '
            init_options += '-load_PDB_components false '
            init_options += '-alternate_3_letter_codes pdb_sugar '
            init_options += '-write_glycan_pdb_codes '
            init_options += '-auto_detect_glycan_connections '
            init_options += '-maintain_links '

        init(init_options)

    def addStateFromPose(self, pose, label, state_index=None, overwrite=False,
                         negative_state=False, chains=None):
        """Register a PyRosetta pose as a structural state.

        pose and label identify the model. state_index defaults to the next
        state number; overwrite permits replacement at an existing index.
        negative_state=True assigns a state whose structural objectives are
        maximised; positive states are minimised. Supply chains explicitly
        for every state, using the same active design chain A for GA runs.
        """

        if state_index == None:
            state_index = self.n_states+1

        if state_index > self.n_states+1:
            error_message = 'State index %s given should not be larger than the ' % state_index
            error_message += ' current number of states (%s) +1.' % self.n_states
            raise ValueError(error_message)

        if state_index in self.states and not overwrite:
            error_message = 'State index %s already present in MSD states. ' % state_index
            error_message += 'Please give a different index or give overwrite=True'
            raise ValueError(error_message)

        elif state_index in self.states and overwrite:
            warning_message = 'State index %s already present in MSD states. ' % state_index
            warning_message += 'The previous state with same index was overwritten.'
            print(warning_message)

        if chains is None:
            error_message = "Please define at least one active chain"
            raise ValueError(error_message)

        state = msdState(pose, label)
        self.states[state_index] = state

        # Activate chains for the state
        self.active_chains = chains

        if negative_state:
            self.negative_states.append(state_index)
        else:
            self.positive_states.append(state_index)

        self.n_states += 1

        # Add the state 1 sequence as default sequence
        if self.native_sequence == None and state_index == 1:
            self.setNativeSequence()

        # Check the native sequence length matches the state sequence length.
        elif isinstance(self.native_sequence, str):
            if len(self.native_sequence) != len(state.sequence):
                message = 'The native sequence length do not match the state %s ' % state_index
                raise ValueError(message)

    def addStateFromPDB(self, pdb_file, label=None, params_files=None, patches_files=None,
                        state_index=None, negative_state=False, overwrite=False, chains=None):
        """Load a PDB model as a structural state.

        pdb_file is the input path; label defaults to its filename without
        the .pdb suffix. Supply Rosetta params_files for additional residue
        types and, when needed, patches_files together with the params files.
        state_index defaults to the next state number. negative_state selects
        the negative-design direction; overwrite permits replacing an existing
        index. Pass the active chain list explicitly, consistently across
        states. See addStateFromPose for state registration.
        """

        if label == None:
            label = pdb_file.split('/')[-1].replace('.pdb', '')

        # Create empty pose
        pose = Pose()

        if params_files != None:

            # Check params file input
            if isinstance(params_files, str):
                params_files = [params_files]

            if not isinstance(params_files, list):
                error_message = 'Params files must be given as string in case of a single file '
                error_message += 'or as a list of strings representing multiple params files.'
                raise ValueError(error_message)

            if patches_files != None:

                # Check patches files input
                if isinstance(patches_files, str):
                    patches_files = [patches_files]

                if not isinstance(patches_files, list):
                    error_message = 'Patches files must be given as string in case of a single file '
                    error_message += 'or as a list of strings representing multiple patches files.'
                    raise ValueError(error_message)

            # Add params files to class
            for params_file in params_files:
                if params_file not in self.params_files:
                    self.params_files.append(params_file)

            if patches_files != None:
                patches = rosetta.utility.vector1_std_string(0)
                meta_patches = rosetta.utility.vector1_std_string(0)
                for patch_file in patches_files:
                    self.patches_files.append(patch_file)
                    patches.append(patch_file)

            # Feed params files as a new residue type set
            params = Vector1(params_files)
            res_set = pose.conformation().modifiable_residue_type_set_for_conf()
            res_set.read_files_for_base_residue_types(params)
            if patches_files != None:
                res_set.add_patches(patches, meta_patches)
            pose.conformation().reset_residue_type_set_for_conf(res_set)

        # Load PDB file as a pose
        pose_from_file(pose, pdb_file)
        seq = pose.sequence()

        self.addStateFromPose(pose, label, state_index=state_index, negative_state=negative_state,
                              overwrite=overwrite, chains=chains)

    def addSequences(self, sequences, chain, sequence_index=None, parent=False, recombined=False,
                     child=False, active=True, mutated=False, reverted=False, verbose=True, replace=False):
        """
        Add a set of sequences to the sequence pool for MSD optimization.

        Parameters
        ==========
        sequences : list or str
            List of sequences to add to the MSD sequence pool.
        chain : str
            PDB index of the chain the sequences belong to.
        sequence_index : int
            Index to assign to the sequence. If not given the sequence will be appended
            to the end, continuing the numbering from the last sequence index found.
        child : bool
            Determines if this sequence is currently being treated as a child sequence
            in the Genetic Algorithm.
        parent : bool
            Determines if this sequence is currently being treated as a parent sequence
            in the Genetic Algorithm.
        active : bool
            Determines if this sequence is currently being treated as active in the
            Genetic Algorithm, i.e., active in the pool of sequences being evaluated.
        mutated : bool
            Determines if this sequence comes from a mutation of another sequence.
        recombined : bool
            Determines if this sequence comes from a recombination of parent sequences.
        verbose : bool
            Print warning messages.
        replace : bool
            replace a sequence entry from the dictionary with the same index.
        """

        # Create an entry for the chain if not present.
        self.sequences.setdefault(chain, {})
        self.n_sequences.setdefault(chain, 0)

        if chain not in self.active_chains:
            raise ValueError("Trying to add sequences to an inactive chain...")

        # Check if sequence index is given
        if sequence_index == None:
            if self.sequences[chain] != {}:
                sequence_index = self.getNewSequenceIndex(chain)
            else:
                sequence_index = 1

        # Check if sequence index is already contained and raise error if not overwriting
        if sequence_index in self.sequences[chain] and not replace:
            error_message = 'Sequence index %s already present in MSD sequences. ' % sequence_index
            error_message += 'Please give a different index or give replace=True'
            raise ValueError(error_message)

        # Check if sequence index is already contained and warn that it will be replaced
        elif sequence_index in self.sequences[chain] and replace and verbose:
            warning_message = 'Sequence index %s already present in MSD sequences. ' % sequence_index
            warning_message += 'The previous sequence with same index was replaced.'
            print(warning_message)

        # Check that sequences will be processed as list
        if isinstance(sequences, str):
            sequences = [sequences]

        if not isinstance(sequences, list):
            error_message = 'Sequences must be given as string in case of a single sequence '
            error_message += 'or as a list of strings representing the sequences.'
            raise ValueError(error_message)

        for i, sequence in enumerate(sequences):

            # Create an MSD sequence instance
            sequence = msdSequence(sequence, chain, sequence_index, parent=parent,
                                   label='sequence_'+str(sequence_index).zfill(5),
                                   child=child, active=active, mutated=mutated,
                                   reverted=reverted, recombined=recombined,
                                   native_sequence=self.native_sequence[chain])

            # Get mutations if a native sequence has been set.
            if self.native_sequence[chain] != None:
                sequence.getMutations()

            found_index = self._checkIfSequenceExists(sequence)
            if found_index:
                if verbose:
                    print('Sequence:\n%s\nwas already found with index %s. Ignoring it.' %
                          (sequence.sequence, found_index))
            elif replace:
                self.sequences[chain][sequence_index] = sequence
                sequence_index += 1
            else:
                self.sequences[chain][sequence_index] = sequence
                sequence_index += 1
                self.n_sequences[chain] += 1


    def getNewSequenceIndex(self, chain):
        """
        Get the index for a new sequences to be added to this chain.
        """
        return max(list(self.sequences[chain].keys()))+1

    def addSequencesFromMutations(self, mutants, chain, reference_state=1, child=True,
                                  parent=True, active=True):
        """Create candidate sequences by substituting residues in a reference chain.

        mutants is a list of mutation sets; each set contains
        (one-based chain-sequence position, amino-acid letter) pairs.
        Positions refer to the chain sequence in reference_state, not PDB
        residue numbers. chain selects that sequence. child, parent and
        active set the corresponding population flags.

        Return the generated sequence strings; addSequences handles duplicate
        entries when adding them to the population.
        """

        reference_sequence = self.states[reference_state].sequence[chain]
        mutant_sequences = []
        for mutant in mutants:
            mutations = {m[0]:m[1] for m in mutant}
            mutant_sequence = ''
            for i,s in enumerate(reference_sequence):
                if i+1 in mutations:
                    mutant_sequence += mutations[i+1]
                else:
                    mutant_sequence += s
            mutant_sequences.append(mutant_sequence)

        self.addSequences(mutant_sequences, chain, child=child, parent=parent,
                          active=active)

        return mutant_sequences

    def addSequencesFromFasta(self, fasta_file, chain, child=True, parent=True, active=True):
        """
        Add sequences to MSD from a fasta file

        Parameters
        ==========
        fasta_file : str
            Path to the fasta file containing the sequences to add.
        """

        sequences = _readSequencesFromFasta(fasta_file)

        self.addSequences(sequences, chain, child=child, parent=parent,
                          active=active)


    def addStateSequence(self, state, child=False, parent=True, active=True):
        """
        Add the current state sequences as input sequences

        Parameters
        ==========
        state : int
            Index of the state to add its sequence.
        child : bool
            Determines if this sequence is currently being treated as a child sequence
            in the Genetic Algorithm.
        parent : bool
            Determines if this sequence is currently being treated as a parent sequence
            in the Genetic Algorithm.
        active : bool
            Determines if this sequence is currently being treated as active in the
            Genetic Algorithm, i.e., active in the pool of sequences being evaluated.
        """

        for chain in self.states[state].sequence:

            # Skip inactive chains
            if chain not in self.active_chains:
                continue

            self.addSequences(self.states[state].sequence[chain], chain, child=child,
                              parent=parent, active=active)

    def setNativeSequence(self, sequence=None, state_index=None):
        """
        Set the native sequence of the MSD object. This sequence is used to calculate
        the mutated positions of each sequence. If no input is given the native
        sequence is gathered from the first state sequence.

        Parameters
        ==========
        sequence : str
            A string representing the native sequence
        state_index : str
            Index of the state from which to gather the native sequence.
        """

        if sequence != None:
            self.native_sequence = sequence
        elif state_index != None:
            self.native_sequence = self.states[state_index].sequence
        else:
            self.native_sequence = self.states[1].sequence

        for state in self.states:
            if len(self.native_sequence) != len(self.states[state].sequence):
                message = 'The sequence length do not match state %s sequence length' % state
                raise ValueError(message)

        for chain in self.sequences:
            for sequence in self.sequences[chain]:
                sequence.getMutations()

    def storeStatesAsPDBs(self, output_folder, overwrite=False, verbose=True):
        """
        Store a state as a PDB file.

        Parameters
        ==========
        state : int
            Index of the state to store.
        output_folder : str
            Folder path to store the PDB files.
        overwrite : bool
            Overwrite existing structures.
        """

        if not os.path.exists(output_folder):
            os.mkdir(output_folder)

        for state in self.states:
            output_file = output_folder+'/state_'+str(state).zfill(2)+'.pdb'
            if os.path.exists(output_file) and not overwrite:
                if verbose:
                    print('File %s already exist. skipping')
                continue
            self.states[state].storeStateAsPDB(output_file)

    def removeSequence(self, sequence_index, chain):
        """
        Remove sequence from the pool of sequences.

        Parameters
        ==========
        sequence_index : int
            The index of the sequence to remove
        chain : str
            PDB index of the chain to remove sequence index from
        """

        del self.sequences[chain][sequence_index]

    def getSequenceByLabel(self, label, chain):
        """
        Get an MSD sequence by its assigned label.

        Parameters
        ==========
        label : str
            Label associated with the target sequence.
        chain : str
            PDB ID of the chain to which the sequence is associated with.
        """

        for index in self.sequences[chain]:
            if self.sequences[chain][index].label == label:
                return self.sequences[chain][index]

    def setMutatablePositions(self, residue_positions, chain, not_native_aa=False):
        """Define the allowed substitutions for the active design chain.

        residue_positions is a list of state-1 PDB residue numbers (all
        canonical amino acids allowed), or a mapping from those numbers to
        lists of permitted amino-acid letters. chain identifies the PDB chain.
        The method converts PDB numbers to state-1 Rosetta pose indices, used
        by the GA as one-based sequence positions; these must correspond to
        the design-chain sequence. Use chain A for GA runs.

        For a mapping, the native residue is appended when absent unless
        not_native_aa=True. This flag suppresses automatic addition rather
        than removing an explicitly supplied native residue. Each call replaces
        the previous mutation library.

        Return the mapping from pose indices to permitted amino-acid letters.
        """
        # Add chain to mutatable positions attribute
        self.mutatable_positions = {}
        self.mutatable_positions.setdefault(chain, {})

        # Add residue indexes to mutatable positions attribute
        for r in residue_positions:

            # Get pose index based on residue PDB index and chain
            r_index = self.states[1].pdb2pose[(r, chain)]

            # Get native aminoacid at residue position
            native_aa = self.native_sequence[chain][r_index-1]
            if isinstance(residue_positions, dict) and native_aa not in residue_positions[r] and not not_native_aa:
                print('Native aminocid %s was not found for PDB position %s-%s.' % (native_aa, r, chain))
                print('Adding it to the mutational library.')
                residue_positions[r].append(native_aa)

            # Add allowed aminoacids defined in the dictionary
            if isinstance(residue_positions, dict):
                self.mutatable_positions[chain][r_index] = []
                for aa in residue_positions[r]:
                    if aa in protein_aa:
                        self.mutatable_positions[chain][r_index].append(aa)
                    else:
                        raise ValueError('Unknown aminoacid %s given at position %s.' % (aa, r))

            # Add all 20 aminoacids by default
            elif isinstance(residue_positions, list):
                self.mutatable_positions[chain][r_index] = protein_aa
            else:
                raise ValueError('residue_positions must be either a list or a dictionary!')

        # Check that residues are contained in each state.
            self.mutatable_positions[chain]

        return self.mutatable_positions[chain]

    def getSequencesWithEnergy(self, return_strings=True):
        """
        Get the sequences in the population of a specific chain that contain energy
        values for all states. The sequences are rutrned as a dict of sequence strings
        or msdSequence objects.

        Parameters
        ==========
        chain : str
            PDB ID of the active sequences to get.
        return_strings : bool
            Only return the strings representing the sequences

        Returns
        =======
        energy_pool: dict
            Dictionary of sequences energetically evaluated in all states.
        """
        energy_pool = {}
        for chain in self.sequences:
            for index in self.sequences[chain]:
                sequence = self.sequences[chain][index]
                if sequence.containsEnergies(self.n_states):
                    if return_strings:
                        energy_pool[index] = sequence.sequence
                    else:
                        energy_pool[index] = sequence
        return energy_pool

    def getSequencesPool(self, chain, active=None, recombined=None, mutated=None,
                         parent=None, child=None):
        """Return a dictionary of msdSequence objects keyed by sequence index.

        chain selects the population. The active, recombined, mutated, parent
        and child flags may each be True or False; None leaves that property
        unrestricted. The returned entries satisfy all specified flags.
        """
        sequences_pool = {}
        for index in self.sequences[chain]:
            sequence = self.sequences[chain][index]

            # Check for active sequences
            if isinstance(active, bool):
                if active:
                    if not sequence.active:
                        continue
                else:
                    if sequence.active:
                        continue

            # Check for recombined sequences
            if isinstance(recombined, bool):
                if recombined:
                    if not sequence.recombined:
                        continue
                else:
                    if sequence.recombined:
                        continue

            # Check for mutated sequences
            if isinstance(mutated, bool):
                if mutated:
                    if not sequence.mutated:
                        continue
                else:
                    if sequence.mutated:
                        continue

            # Check for parent sequences
            if isinstance(parent, bool):
                if parent:
                    if not sequence.parent:
                        continue
                else:
                    if sequence.parent:
                        continue

            # Check for child sequences
            if isinstance(child, bool):
                if child:
                    if not sequence.child:
                        continue
                else:
                    if sequence.child:
                        continue

            sequences_pool[index] = sequence

        return sequences_pool

    def _checkIfSequenceExists(self, sequence, chain=None):
        """
        Check if sequence has already been added to the MSD.

        Parameters
        ==========
        sequence : str
            Target sequence to check
        chain : str
            PDB index of the chain the sequence belongs to.

        Returns
        =======
        found_index : int or bool
            If sequence found in the MSD it returns its index otherwise returns False.
        """

        # Check for variables if sequence given as string
        if isinstance(sequence, str):
            if chain == None:
                error_message = 'If sequence given as string you need to specify '
                error_message += 'the PDB chain ID.'
                raise ValueError(error_message)

        # Check for variables if sequence given as msdSequence class
        elif isinstance(sequence, msdSequence):
            chain = sequence.chain
            sequence = sequence.sequence

        all_sequences = [self.sequences[chain][s].sequence for s in self.sequences[chain]]
        all_indexes = [s for s in self.sequences[chain]]
        if sequence in all_sequences:
            found_index = all_indexes[all_sequences.index(sequence)]
        else:
            found_index = False

        return found_index

def _readSequencesFromFasta(fasta_file):
    """
    Read sequences from a fasta file into a dictionary.

    Parameters
    ==========
    fasta_file : str
        Path to the input fasta file
    """

    sequences = {}
    with open(fasta_file) as ff:
        name = None
        for l in ff:
            if l.startswith('>'):
                name = l[1:].strip()
                sequences.setdefault(name, '')
            else:
                sequences[name] += l.strip()
    sequences = [sequences[s] for s in sequences]

    return sequences
