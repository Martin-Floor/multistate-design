import numpy as np

class msdSequence:
    """Represent a candidate amino-acid sequence in a design population.

    Store its chain, sequence identifier, native reference, population flags,
    substitution list and state-specific scores.
    """

    def __init__(self, sequence, chain, index, native=None, child=False, parent=False, active=True,
                 label=None, native_sequence=None, mutated=False, recombined=False, reverted=False,
                 recombinedMutated=False):
        """
        Initialise a candidate sequence record.

        Parameters
        =========
        sequence : str
            Amino acid sequence string
        chain : str
            PDB chain to which this sequence represents a variant.
        index : int
            The index of the sequence in the Genetic Algorithm
        child : bool
            Determines if this sequence is currently being treated as a child sequence
            in the Genetic Algorithm.
        parent : bool
            Determines if this sequence is currently being treated as a parent sequence
            in the Genetic Algorithm.
        active : bool
            Determines if this sequence is currently being treated as active in the
            Genetic Algorithm, i.e., active in the pool of sequences being evaluated.
        label : str
            The string representing the label (description) of the sequence.
        mutated : bool
            Determines if this sequence comes from a mutation of a parent sequence.
        recombined : bool
            Determines if this sequence comes from a recombination of parent sequences.
        reverted : bool
            Determines if this sequence has been reverted to fulfill the maximum number of mutations.
        """

        self.sequence = sequence
        self.chain = chain
        self.index = index
        self.parent = parent
        self.child = child
        self.active = active
        self.label = label
        self.native = native_sequence
        self.states_energy = {}
        self.recombined = recombined
        self.mutated = mutated
        self.reverted = reverted
        self.recombinedMutated = recombinedMutated
        self.mutations = []

    def addStateEnergy(self, state, energy):
        """
        Set the optimised energy of the sequence in the context of a specific state.

        Parameters
        ==========
        state : int
            State index
        energy : float
            Score of the sequence when evaluated in the state.
        """
        self.states_energy[state] = energy

    def containsEnergies(self, n_states):
        """
        Return if sequence contain N energy values in its states_energy attribute
        for the N number of states specified.
        """
        count = 0
        for state in self.states_energy:
            if isinstance(self.states_energy[state], float):
                if not np.isnan(self.states_energy[state]):
                    count += 1
        if count == n_states:
            return True
        else:
            return False

    def setNativeSequence(self, native_sequence):
        """
        Define a sequence as the native sequence. This is used to calculate the
        list of mutations that the current sequence carries.

        Parameters
        ==========
        native_sequence : str
            The string representing the native sequence
        """
        # Check that sequences have the same length
        if len(native_sequence) != len(self):
            message = 'The native sequence should have the same length as the current '
            message += 'sequence object.'
            raise ValueError(message)
        self.native = native_sequence

    def getMutations(self):
        """Update self.mutations relative to the stored native sequence.

        Each substitution is a tuple of native residue, one-based sequence
        position and candidate residue. This method updates the attribute
        in place rather than returning the list.
        """

        self.mutations = []
        for i, (r, s) in enumerate(zip(self.native, self.sequence)):
            if r != s:
                self.mutations.append((r, i + 1, s))

    def mutatePosition(self, index, aa):
        sequence = list(self.sequence)
        sequence[index] == aa
        self.sequence = ''.join(sequence)
        self.getMutations()

    def __iter__(self):
        # returning __iter__ object
        self._iter_n = -1
        self._stop_inter = len(self.sequence)
        return self

    def __next__(self):
        self._iter_n += 1
        if self._iter_n < self._stop_inter:
            return self.sequence[self._iter_n]
        else:
            raise StopIteration

    def __getitem__(self, i):
        return self.sequence[i]

    def __len__(self):
        return len(self.sequence)

    def __repr__(self):
        label = 'Chain : %s\n' % self.chain
        label += 'Index : %s\n' % self.index
        label += 'Active : %s\n' % self.active
        label += 'Parent : %s\n' % self.parent
        label += 'Child : %s\n' % self.child
        label += 'Recombined : %s\n' % self.recombined
        label += 'Mutated : %s\n' % self.mutated
        label += 'Sequence : %s\n' % self.sequence
        if self.mutations != []:
            label += 'Mutations:\n'
            for m in self.mutations:
                label += '\t' + m[0] + str(m[1]) + m[2] + '\n'
        return label

    def debugPrint(self):
        label = f"Chain:{self.chain}/Index:{self.index}/mutated:{self.mutated}/recombined:{self.recombined}/reverted:{self.reverted}"
        label += f"/recombinedMutated:{self.recombinedMutated}/child:{self.child}/parent:{self.parent}/active:{self.active}"
        return label
