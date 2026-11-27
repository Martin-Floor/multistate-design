import xml.etree.ElementTree as ElementTree

class filters:

    class ddg:

        def __init__(self, name="ddg", scorefxn=None, threshold=None, jump=1, confidence=1.0,
                     chain_num=None, repeats=None, repack=None, relax_mover=None,
                     repack_bound=None, repack_unbound=None, relax_bound=None,
                     relax_unbound=None, filter=None, extreme_value_removal=None):

            self.type = 'filter'
            self.name = name
            self.scorefxn = scorefxn
            self.threshold = threshold
            self.jump = jump
            self.confidence = confidence
            self.chain_num = chain_num
            self.repeats = repeats
            self.repack = repack
            self.relax_mover = relax_mover
            self.repack_bound = repack_bound
            self.repack_unbound = repack_unbound
            self.relax_bound = relax_bound
            self.relax_unbound = relax_unbound
            self.filter = filter
            self.extreme_value_removal = extreme_value_removal

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('Ddg')
            self.root.set('name', str(self.name))
            self.root.set('jump', str(self.jump))
            if self.confidence != 1.0:
                self.root.set('confidence', str(self.confidence))

    class sasa:

        def __init__(self, name="sasa_filter", threshold=800, upper_threshold=1000000,
                     hydrophobic=False, polar=False, jump=1, sym_dof_names="", confidence=1.0):

            self.type = 'filter'
            self.name = name
            self.confidence = confidence
            self.jump = jump
            self.threshold = threshold
            self.upper_threshold = upper_threshold
            self.hydrophobic = hydrophobic
            self.polar = polar
            self.jump = jump
            self.sym_dof_names =sym_dof_names

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('Sasa')
            self.root.set('name', str(self.name))
            self.root.set('jump', str(self.jump))
            if self.confidence != 1.0:
                self.root.set('confidence', str(self.confidence))
            if self.hydrophobic:
                self.root.set('hydrophobic', str(1.0))
            if self.polar:
                self.root.set('polar', str(1.0))

    class buriedUnsatHbonds:

        def __init__(self, name="buriedUnsatHbonds", residue_selector=None, report_sc_heavy_atom_unsats=True,
                     scorefxn=None, ignore_surface_res=True, print_out_info_to_pdb=True, residue_surface_cutoff=None,
                     atomic_depth_selection=5.5, cutoff=None, burial_cutoff=None, atomic_depth_deeper_than=True, confidence=1.0):

            self.type = 'filter'
            self.name = name
            self.residue_selector = residue_selector
            self.report_sc_heavy_atom_unsats = report_sc_heavy_atom_unsats
            self.scorefxn = scorefxn
            self.ignore_surface_res = ignore_surface_res
            self.residue_surface_cutoff = residue_surface_cutoff
            self.print_out_info_to_pdb = print_out_info_to_pdb
            self.atomic_depth_selection = atomic_depth_selection
            self.atomic_depth_deeper_than = atomic_depth_deeper_than
            self.cutoff = cutoff
            self.burial_cutoff = burial_cutoff
            self.confidence = confidence

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('BuriedUnsatHbonds')
            self.root.set('name', self.name)
            if self.residue_selector:
                if isinstance(self.residue_selector, str):
                    self.root.set('residue_selector', self.residue_selector)
                else:
                    self.root.set('residue_selector', self.residue_selector.name)
            self.root.set('report_sc_heavy_atom_unsats', str(self.report_sc_heavy_atom_unsats).lower())
            if self.scorefxn:
                if isinstance(self.scorefxn, str):
                    self.root.set('scorefxn', self.scorefxn)
                else:
                    self.root.set('scorefxn', self.scorefxn.name)
            self.root.set('ignore_surface_res', str(self.ignore_surface_res).lower())
            self.root.set('print_out_info_to_pdb', str(self.print_out_info_to_pdb).lower())
            self.root.set('atomic_depth_deeper_than', str(self.atomic_depth_deeper_than).lower())
            self.root.set('atomic_depth_selection', str(self.atomic_depth_selection))
            if self.residue_surface_cutoff:
                self.root.set('residue_surface_cutoff', str(self.residue_surface_cutoff))
            if self.cutoff:
                self.root.set('cutoff', str(self.cutoff))
            if self.burial_cutoff:
                self.root.set('burial_cutoff', str(self.burial_cutoff))
            self.root.set('confidence', str(self.confidence))

    class cavityVolume:

        def __init__(self, name='cavityVolume', confidence=1.0):
            self.type = 'filter'
            self.name = name
            self.confidence = confidence

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('CavityVolume')
            self.root.set('name', str(self.name))
            self.root.set('confidence', str(self.confidence))

    class packStat:

        def __init__(self, name="packstat", threshold=0.65, chain=0, repeats=3, confidence=1.0):
            self.type = 'filter'
            self.name = name
            self.threshold = threshold
            self.chain = chain
            self.repeats = repeats
            self.confidence = confidence

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('PackStat')
            self.root.set('name', str(self.name))
            self.root.set('threshold', str(self.threshold))
            self.root.set('chain', str(self.chain))
            self.root.set('repeats', str(self.repeats))
            self.root.set('confidence', str(self.confidence))

    class buriedSurfaceArea:

        def __init__(self, name='buriedSurfaceArea', atom_mode="hydrophobic_atoms",
                     residue_selector=None, confidence=1.0):
            self.type = 'filter'
            self.name = name
            self.atom_mode = atom_mode
            self.residue_selector = residue_selector
            self.confidence = confidence

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('BuriedSurfaceArea')
            self.root.set('name', str(self.name))
            self.root.set('atom_mode', self.atom_mode)
            if self.residue_selector:
                if isinstance(self.residue_selector, str):
                    self.root.set('residue_selector', self.residue_selector)
                else:
                    self.root.set('residue_selector', self.residue_selector.name)
            self.root.set('confidence', str(self.confidence))

    class exposedHydrophobics:

        def __init__(self, name="exposed_hydro", sasa_cutoff=20, threshold=-1, confidence=1.0):
            self.type = 'filter'
            self.name = name
            self.sasa_cutoff = sasa_cutoff
            self.threshold = threshold
            self.confidence = confidence

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('ExposedHydrophobics')
            self.root.set('name', self.name)
            self.root.set('sasa_cutoff', str(self.sasa_cutoff))
            self.root.set('threshold', str(self.threshold))
            self.root.set('confidence', str(self.confidence))

    class oversaturatedHbondAcceptorFilter:

        def __init__(self, name='oversaturatedHbondAcceptorFilter', scorefxn=None,
                     max_allowed_oversaturated=200, consider_mainchain_only=False,
                     confidence=1.0):
            self.type = 'filter'
            self.name = name
            self.scorefxn = scorefxn
            self.max_allowed_oversaturated = max_allowed_oversaturated
            self.consider_mainchain_only = consider_mainchain_only
            self.confidence = confidence

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('OversaturatedHbondAcceptorFilter')
            self.root.set('name', self.name)
            if self.scorefxn:
                if isinstance(self.scorefxn, str):
                    self.root.set('scorefxn', self.scorefxn)
                else:
                    self.root.set('scorefxn', self.scorefxn.name)
            self.root.set('max_allowed_oversaturated', str(self.max_allowed_oversaturated))
            self.root.set('consider_mainchain_only', str(self.consider_mainchain_only).lower())
            self.root.set('confidence', str(self.confidence))

    class rmsd:

        def __init__(self, name='rmsd', reference_name=None, symmetry=False,
                     chains=None, superimpose_on_all=False, superimpose=True,
                     threshold=5, by_aln=False, aln_files=None, template_names=None,
                     query_names=None, rms_residues_from_pose_cache=None, confidence=1.0):

            self.type = 'filter'
            self.name = name
            self.reference_name = reference_name
            self.symmetry = symmetry
            self.chains = chains
            self.superimpose_on_all = superimpose_on_all
            self.superimpose = superimpose
            self.threshold = threshold
            self.by_aln = by_aln
            self.aln_files = aln_files
            self.template_names = template_names
            self.query_names = query_names
            self.rms_residues_from_pose_cache = rms_residues_from_pose_cache
            self.confidence = confidence

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('Rmsd')
            self.root.set('name', str(self.name))
            self.root.set('threshold', str(self.threshold))
            self.root.set('superimpose', str(int(self.superimpose)))
            if self.confidence != 1.0:
                self.root.set('confidence', str(self.confidence))
            if self.symmetry:
                self.root.set('symmetry', str(int(self.symmetry)))
            if self.superimpose_on_all:
                self.root.set('superimpose_on_all', str(int(self.superimpose_on_all)))
            if self.by_aln:
                self.root.set('by_aln', str(int(self.by_aln)))
            if self.aln_files != None:
                self.root.set('aln_files', self.aln_files)
            if self.reference_name != None:
                self.root.set('reference_name', self.reference_name)
            if self.chains != None:
                self.root.set('chains', self.chains)
            if self.aln_files != None:
                self.root.set('aln_files', self.aln_files)
            if self.template_names != None:
                self.root.set('template_names', self.template_names)
            if self.query_names != None:
                self.root.set('query_names', self.query_names)
            if self.rms_residues_from_pose_cache != None:
                self.root.set('rms_residues_from_pose_cache', self.rms_residues_from_pose_cache)

    class time:

        def __init__(self, name='Time'):

            self.type = 'filter'
            self.name = name

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('Time')
            self.root.set('name', self.name)

    class scoreType:

        def __init__(self, name='scoreType', score_type='total_score', threshold=None,
                     scorefxn=None, confidence=1.0):

            self.type = 'filter'
            self.name = name
            self.score_type = score_type
            self.threshold = threshold
            self.scorefxn = scorefxn
            self.confidence = confidence

        def generateXml(self):

            self.xml = ElementTree
            self.root = self.xml.Element('ScoreType')
            self.root.set('name', self.name)
            self.root.set('score_type', self.score_type)
            self.root.set('confidence', str(self.confidence))
            if self.threshold != None:
                self.root.set('threshold', str(self.threshold))
            if self.scorefxn:
                if isinstance(self.scorefxn, str):
                    self.root.set('scorefxn', self.scorefxn)
                else:
                    self.root.set('scorefxn', self.scorefxn.name)

    class atomicDistance:

        def __init__(self, name='atomicDistance', residue1=None, atomname1=None,
                     atomtype1=None, residue2=None, atomname2=None,
                     atomtype2=None, distance=4.0, confidence=1.0):

            self.type = 'filter'
            self.name = name
            self.residue1 = residue1
            self.atomname1 = atomname1
            self.atomtype1 = atomtype1
            self.residue2 = residue2
            self.atomname2 = atomname2
            self.atomtype2 = atomtype2
            self.distance = distance
            self.confidence = confidence

            if not residue1:
                raise ValueError('You need to specify the residue1 parameter!')
            if not residue2:
                raise ValueError('You need to specify the residue2 parameter!')

            if atomtype1 != None and atomname1 != None:
                raise ValueError('Only atomname1 or atomtype1 should be given not both!')

            if atomtype2 != None and atomname2 != None:
                raise ValueError('Only atomname2 or atomtype2 should be given not both!')

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('AtomicDistance')
            self.root.set('name', str(self.name))
            self.root.set('residue1', self.residue1)
            if self.atomname1:
                self.root.set('atomname1', str(self.atomname1))
            elif self.atomtype1:
                self.root.set('atomtype1', str(self.atomtype1))
            self.root.set('residue2', self.residue2)
            if self.atomname2:
                self.root.set('atomname2', str(self.atomname2))
            if self.atomtype2:
                self.root.set('atomtype2', str(self.atomtype2))
            self.root.set('confidence', str(self.confidence))
            if self.distance != None:
                self.root.set('distance', str(self.distance))

    class torsion:

        def __init__(self, name='torsion', torsion=None, lower=0, upper=0, resnum=None,
                     task_operations=None, confidence=1.0):

            self.type = 'filter'
            self.name = name
            self.lower = lower
            self.upper = upper
            self.resnum = resnum
            self.torsion = torsion
            self.task_operations = task_operations
            self.confidence = confidence

        def generateXml(self):

            self.xml = ElementTree
            self.root = self.xml.Element('Torsion')
            self.root.set('name', self.name)
            self.root.set('lower', str(self.lower))
            self.root.set('upper', str(self.upper))
            self.root.set('confidence', str(self.confidence))
            if self.resnum != None:
                self.root.set('resnum', str(self.resnum))
            if self.torsion != None:
                self.root.set('torsion', self.torsion)
            if self.task_operations != None:
                self.root.set('task_operations', self.task_operations)
