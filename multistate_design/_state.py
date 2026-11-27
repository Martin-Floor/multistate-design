from ._aminoacids import protein_aa
from pyrosetta import rosetta
import numpy as np
import itertools
from scipy.spatial import distance_matrix

class msdState:
    """Represent a structural state as a PyRosetta pose with residue and sequence mappings."""
    def __init__(self, pose, label):
        """
        Creates a new MSD state object.

        Paramters
        =========
        pose : pyrosetta.rosetta.core.pose.Pose
            Pose representing the target state.
        label : str
            A label describing the state.
        """
        self.pose = pose
        self.label = label
        self.pose2pdb = self._getPose2PDB()
        self.pdb2pose = self._getPDB2Pose()
        self.pdb2sequence = self._getPDB2Sequence()
        self.sequence = self.getStateSequence(by_chains=True)

    def getStateSequence(self, by_chains=False):
        """Extract protein sequences keyed by PDB chain ID.

        Use by_chains=True for the per-chain mapping. Protein residues are
        traversed in pose order; non-protein residues are excluded. The
        by_chains=False branch currently returns an empty dictionary.
        """
        pose_sequence = self.pose.sequence()
        sequence = {}
        if by_chains:
            for r in range(1, self.pose.total_residue()+1):

                # Skip not protein residue
                if not self.pose.residue(r).is_protein():
                    continue

                resid, chain = self.pose2pdb[r]
                if pose_sequence[r-1] in protein_aa:
                    sequence.setdefault(chain, '')
                    sequence[chain] += pose_sequence[r-1]
                elif pose_sequence[r-1] == 'X': # non-canonical residues code
                    sequence[chain] += pose_sequence[r-1]
                elif pose_sequence[r-1] == 'Z': # hetatm residues code
                    continue
                elif pose_sequence[r-1] == 'w': # water code
                    continue
                else:
                    raise ValueError(f'Non-canonical amino acid {pose_sequence[r-1]} found in pose.')
        return sequence

    def getMetalCoordinations(self, max_dist_cutoff=2.9, step_dist_cutoff=0.01):
        """
        Get the atoms coordinating all metal residues in an iterative fashion. The distance cutoff
        is changed until the expected metal coordination is fulfilled. In case the max_dist_cutoff
        value is reached the iterative iteration is stopped and a warning is issued to check the
        input values.

        Parameters
        ==========
        max_dist_cutoff : float
            Maximum distance cutoff to select coordinating atoms.
        step_dist_cutoff : float
            Step size to take in the iterative search for coordinating atoms.

        Returns
        =======
        coord_atoms : dict
            Dictionary containing as keys the metal and as values the coordinating atoms.
            The atoms are given as PDB-numbered tuples, i.e., (chain, residue, atom).
        """

        pose = self.pose
        pose2pdb = self.pose2pdb

        expected_coordination = {
            'CA' : 6,
        }

        # Get metal residues
        metal_residues = []
        metal_coordinates = []
        for r in range(1, pose.total_residue()+1):
            residue = pose.residue(r)
            if residue.has_property('METAL'):
                metal_residues.append((r, residue.name()))
                metal_coordinates.append(np.array(residue.atom(1).xyz()))

        metal_coordinates = np.array(metal_coordinates)

        # Get acceptor atoms coordinates of metal binding or water residues
        coordinates = []
        atoms = []
        # Iterate metalbinding or water residues
        for r in range(1, pose.total_residue()+1):
            residue = pose.residue(r)

            if residue.is_metalbinding() or residue.is_water():
                atom_type_set = residue.atom_type_set()

                # Iterate over acceptor atoms
                for a in range(1, pose.residue_type(r).natoms()+1):
                    at_type_index = pose.residue(r).atom_type_index(a)
                    at_type = atom_type_set[at_type_index]

                    # Get atoms and coordiantes
                    if at_type.is_acceptor():
                        coordinates.append(np.array(residue.atom(a).xyz()))
                        atoms.append((r,a))

        coordinates = np.array(coordinates)
        atoms = np.array(atoms)

        # Get coordinating atoms
        dist_cutoff = 2.2
        coord_atoms = {}
        failed = False
        for (metal, name), mcoord in zip(metal_residues, metal_coordinates):

            if name not in expected_coordination:
                m = 'Your metal {name} has not an expected coordination defined!'
                m += 'Please add it manually to this function.'
                raise ValueError(m)

            resid, chain = pose2pdb[metal]

            coordination = np.array([])
            while coordination.shape[0] < expected_coordination[name]:

                # Calculate metal- acceptor distances
                dist = np.linalg.norm(mcoord-coordinates, axis=1)

                # Get atoms closer than the cutoff
                coordination = atoms[dist <= dist_cutoff]

                if dist_cutoff >= max_dist_cutoff:
                    if coordination.shape[0] != expected_coordination[name]:
                        m = f'WARNING: Maximum coordination found for {name} {resid} {chain} is {len(coordination)}.'
                        m += f'Expected coordination is {expected_coordination[name]}.'
                        print(m)
                        failed = True
                    break

                # Update the dist_cutoff value
                dist_cutoff += step_dist_cutoff

            metal_residue = (chain, resid, name)
            coord_atoms[metal_residue] = []
            for r, a in coordination:
                c_resid, c_chain = pose2pdb[r]
                c_atom_name = pose.residue(r).atom_name(a).strip()
                c_residue = (c_chain, c_resid, c_atom_name)
                coord_atoms[metal_residue].append(c_residue)

        if failed:
            print('For correctness, please check your input structure or try increasing the max_distcutoff_multiplier value.')

        return  coord_atoms

    def findNeighbourPositions(self, target_residues, distance=5.0, exclude_positions=None):
        """
        Find positions with sidechains in close contact to the target residues.

        Parameters
        ==========
        target_residues : list
            List of residues as PDB (chain, resid) tuples around which to look for neighbour residues.
        distance : float
            Distance used as threshold for sidechain contacts.
        exclude_positions : list
            List pof residues to be excluded from the neighbours list.

        Returns
        =======
        nbr_positions : list
            Neighbours positions to the given residues.
        """

        # Check input for target residues
        if not isinstance(target_residues, list):
            raise ValueError('target_residues must be a list of 2-element tuples (chain, residue)')
        else:
            tr = []
            for r in target_residues:
                if not isinstance(r, tuple) or not len(r) == 2:
                    raise ValueError('target_residues must be a list of 2-element tuples (chain, residue)')
                tr.append(self.pdb2pose[r])

        if exclude_positions == None:
            exclude_positions = []

        target_residues = np.array(tr)

        # Get protein and peptide residues
        protein_residues = self._getPoseResidues(by_chains=False, only_protein=True)
        protein_residues = np.array(protein_residues)

        # Get peptide and protein coordinates
        target_coordinates = self._getCoordinates(target_residues, sc_only=True)
        protein_coordinates, coordinate_indexes = self._getCoordinates(protein_residues,
                                                                       sc_only=True,
                                                                       return_indexes=True)
        protein_CA_coordinates = self._getCoordinates(protein_residues, atom_names='CA')
        protein_CB_coordinates = self._getCoordinates(protein_residues, atom_names='CB')

        # Calculate distances
        distances_CA = distance_matrix(target_coordinates, protein_CA_coordinates)
        distances_CB = distance_matrix(target_coordinates, protein_CB_coordinates)
        distances_SC = distance_matrix(target_coordinates, protein_coordinates)

        # Get closest sidechain distance by residue
        residue_distances_SC = []
        for r in coordinate_indexes:
            if any(coordinate_indexes[r]):
                residue_distances_SC.append(np.min(distances_SC[:,coordinate_indexes[r]]))
            else:
                residue_distances_SC.append(np.inf)

        residue_distances_SC = np.array(residue_distances_SC)

        # Select residues inside the distance threshold
        # Filter them by their CA-CB orientation
        CA_CB_vector = np.where(distances_CA > distances_CB)[1]
        SC_distances = np.where(residue_distances_SC <= distance)
        vector = list(set(protein_residues[SC_distances]))
        nbr_positions = list(set(protein_residues[CA_CB_vector]))
        nbr_positions = sorted([x for x in nbr_positions if x in vector])

        # Convert NBR positions back to PDB indexes
        # Filter residues if in excluded positions
        nbr_positions = [self.pose2pdb[x] for x in nbr_positions if (x not in exclude_positions)]

        return nbr_positions

    def createMetalConstraintFile(self, cst_file, max_dist_cutoff=2.9, bond_cst_std=0.1, angle_cst_std=0.1):
        """
        Create a constraint file containing all metal bond and angle constraints.

        Paramters
        =========
        cst_file : str
            Path to the output constraint file.
        max_dist_cutoff : float
            Maximum distance cutoff to select coordinating atoms (for details see getMetalCoordinations()
            function in this class).
        bond_cst_std : float
            std term in the bond harmonic constraint.
        angle_cst_std : float
            std term in the angle harmonic constraint.
        """

        def computeAngle(coord1, coord2, coord3):
            """
            Compute angle from three coordinates
            """
            v1 = coord1 - coord2
            v2 = coord3 - coord2
            cos_theta = np.dot(v1, v2)/(np.linalg.norm(v1)*np.linalg.norm(v2))
            angle = np.arccos(np.clip(cos_theta, -1, 1))

            return angle

        coordinations = self.getMetalCoordinations(max_dist_cutoff=max_dist_cutoff)

        bonds = {}
        angles = {}
        for metal in coordinations:
            atoms_and_metal = [metal]

            # Get all constraint bonds
            bonds[metal] = []
            for atom in coordinations[metal]:

                # Calculate distance
                res1 = self.pdb2pose[(metal[1], metal[0])]
                res2 = self.pdb2pose[(atom[1], atom[0])]

                atom1 = self.pose.residue(res1).atom(metal[2])
                atom2 = self.pose.residue(res2).atom(atom[2])

                atom1_xyz = np.array(atom1.xyz())
                atom2_xyz = np.array(atom2.xyz())

                distance = np.linalg.norm(atom1_xyz-atom2_xyz)

                if distance > 3.0:
                    print(distance)

                # Store values
                bond = ((metal, atom), distance)
                bonds[metal].append(bond)
                atoms_and_metal.append(atom)

            # Get all constraint angles
            angles[metal] = set()
            for c in itertools.combinations(atoms_and_metal, 3):
                if metal in c:

                    # Put metal atom in the middle
                    ang_atms = (c[1], c[0], c[2])

                    # Calculate distance
                    res1 = self.pdb2pose[(ang_atms[0][1], ang_atms[0][0])]
                    res2 = self.pdb2pose[(ang_atms[1][1], ang_atms[1][0])]
                    res3 = self.pdb2pose[(ang_atms[2][1], ang_atms[2][0])]

                    atom1 = self.pose.residue(res1).atom(ang_atms[0][2])
                    atom2 = self.pose.residue(res2).atom(ang_atms[1][2])
                    atom3 = self.pose.residue(res3).atom(ang_atms[2][2])

                    atom1_xyz = np.array(atom1.xyz())
                    atom2_xyz = np.array(atom2.xyz())
                    atom3_xyz = np.array(atom3.xyz())

                    distance = computeAngle(atom1_xyz, atom2_xyz, atom3_xyz)
                    angle = ((c[1], c[0], c[2]), distance)
                    angles[metal].add(angle)


        # Write atom cst lines
        cf = open(cst_file, 'w')
        for metal in bonds:
            for (atom1, atom2), distance in bonds[metal]:
                bond_cst_line =  'AtomPair '
                bond_cst_line += atom1[2]+' '+str(atom1[1])+atom1[0]+' '
                bond_cst_line += atom2[2]+' '+str(atom2[1])+atom2[0]+' '
                bond_cst_line += 'HARMONIC '
                bond_cst_line += '%.4f' % (distance)+' '
                bond_cst_line += str(bond_cst_std)+'\n'
                cf.write(bond_cst_line)

        for metal in angles:
            for (atom1, atom2, atom3), angle in angles[metal]:
                angle_cst_line =  'Angle '
                angle_cst_line += atom1[2]+' '+str(atom1[1])+atom1[0]+' '
                angle_cst_line += atom2[2]+' '+str(atom2[1])+atom2[0]+' '
                angle_cst_line += atom3[2]+' '+str(atom3[1])+atom3[0]+' '
                angle_cst_line += 'HARMONIC '
                angle_cst_line += '%.4f' % (angle)+' '
                angle_cst_line += str(angle_cst_std)+'\n'
                cf.write(angle_cst_line)

        cf.close()

    def createCAConstraintFile(self, cst_file, sd=1.0):
        """
        Create a cst file restraining all alpha carbons to their input coordinates
        with an harmonic constraint.

        Parameters
        ==========
        cst_file : str
            Path to the output constraint file
        sd : float
            Standard deviation parameter of the HARMONIC constraint.
        """

        pose = self.pose
        pose2pdb = self.pose2pdb

        cst_file = open(cst_file, 'w')
        ref_res = None

        for r in range(1, pose.total_residue()+1):

            residue = pose.residue(r)
            if not residue.is_protein():
                continue

            res, chain = pose2pdb[r]

            if not ref_res:
                ref_res, ref_chain = res, chain

            # Update reference if chain changes
            if ref_chain != chain:
                ref_res, ref_chain = res, chain

            for atom in range(1, residue.natoms()+1):
                if residue.atom_name(atom).strip() == 'CA':
                    ca_atom = atom

            ca_coordinte = list(residue.xyz(ca_atom))

            cst_line = 'CoordinateConstraint '
            cst_line += 'CA '+str(res)+chain+' '
            cst_line += ' CA '+str(ref_res)+ref_chain+' '
            cst_line += str(' '.join([str('%.4f' % c) for c in ca_coordinte]))+' '
            cst_line += 'HARMONIC 0 '+str(sd)+'\n'
            cst_file.write(cst_line)

        cst_file.close()

    def storeStateAsPDB(self, output_file):
        """
        Save state pose as a PDB file
        """
        if not output_file.endswith('.pdb'):
            output_file += '.pdb'
        self.pose.dump_pdb(output_file)

    def _getPose2PDB(self):
        """
        Get the resid and chain PDB indexes for a residue.

        Returns
        =======
        pose2pdb : dict
            Dictionary by Python residue index storing PDB residue and chain index.
        """
        pose2pdb = {}
        for r in range(1, self.pose.total_residue()+1):
            resid, chain = self.pose.pdb_info().pose2pdb(r).split()
            pose2pdb[r] = (int(resid), chain)
        return pose2pdb

    def _getPDB2Pose(self):
        """
        Get the pyrosetta residue index of a resid and chain PDB indexes;.

        Returns
        =======
        pdb2pose : dict
            Dictionary by Python residue and chain PDB indexes storing their pyrosetta
            residue index.
        """
        pdb2pose= {}
        for r in range(1, self.pose.total_residue()+1):
            resid, chain = self.pose.pdb_info().pose2pdb(r).split()
            pdb2pose[(int(resid), chain)] = r
        return pdb2pose

    def _getPDB2Sequence(self):
        """
        Get the pyrosetta residue index of a resid and chain PDB indexes;.

        Returns
        =======
        pdb2pose : dict
            Dictionary by Python residue and chain PDB indexes storing their pyrosetta
            residue index.
        """
        pdb2sequence = {}
        pose_sequence = self.pose.sequence()
        for r in range(1, self.pose.total_residue()+1):
            resid, chain = self.pose2pdb[r]
            if pose_sequence[r-1] in protein_aa:
                pdb2sequence.setdefault(chain, {})
                pdb2sequence[(int(resid), chain)] = pose_sequence[r-1]
        return pdb2sequence

    def _getPoseResidues(self, chains=None, by_chains=True, only_protein=False):
        """
        Get a dictionary by chain IDs containing a list of residue indexes in each chain
        in pyrosetta numbering.
        """

        if isinstance(chains, str):
            chains = [chains]

        # Store residues list
        if by_chains:
            residues = {}
        else:
            residues = []
        for r in range(1, self.pose.total_residue()+1):

            # Filter residues if they are not protein
            if only_protein and not self.pose.residue(r).is_protein():
                continue

            (resid, chain) = self.pose.pdb_info().pose2pdb(r).split()

            if chains != None and chain not in chains:
                continue

            if by_chains:
                residues.setdefault(chain,[])
                residues[chain].append(r)
            else:
                residues.append(r)

        if chains != None and len(chains) == 1 and by_chains:
            return residues[chains[0]]

        return residues

    def _getCoordinates(self, residues, atom_names=None, sc_only=False, return_indexes=False,
                        only_protein=True):
        """
        Get atomic coordinates of the specified atoms.
        """

        if isinstance(atom_names, str):
            atom_names = [atom_names]

        coordinates = []
        if return_indexes:
            residue_indexes = {}
            count = 0
        for r in residues:
            residue = self.pose.residue(r)

            if return_indexes:
                residue_indexes[r] = []

            if atom_names != None:
                for atom_name in atom_names:
                    if atom_name == 'CB' and 'GLY' in residue.name():
                        atom_name = 'HA3'
                    atom = np.array(residue.xyz(atom_name))
                    coordinates.append(atom)
            else:
                for atom in range(1, residue.natoms()+1):
                    if sc_only and residue.atom_is_backbone(atom):
                        continue
                    coordinates.append(residue.atom(atom).xyz())
                    if return_indexes:
                        residue_indexes[r].append(count)
                        count += 1

            if return_indexes:
                residue_indexes[r] = np.array(residue_indexes[r])

        coordinates = np.array(coordinates)

        if return_indexes:
            return coordinates, residue_indexes

        return coordinates

    def __repr__(self):
        return self.label

    def __str__(self):
        """
        Prints the label associated with the MSD state.
        """
        return self.label
