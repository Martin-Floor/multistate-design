#!/usr/bin/env python
# coding: utf-8

import multistate_design
import os
import argparse

# ## Define input variables
parser = argparse.ArgumentParser()

parser.add_argument('job_folder', help="Path to folder where the job's outputs will be stored")
parser.add_argument('--iterations', default=100, help='Number of iterations to run the MSD genetic algorithm.')
parser.add_argument('--objectives', default='total_score', help='A comma separated list of objectives to optimize.')
parser.add_argument('--population_size', default=100, help='Size of the population of the MSD genetic algorithm.')
parser.add_argument('--relax_cycles', default=5, help='Number of relax cycles to apply for each optimization.')
parser.add_argument('--max_mutations', default=None, help='Maximum number of allowed mutations.')
parser.add_argument('--params_folder', default=None, help='Folder containing the params files to use.')
parser.add_argument('--neighbour_distance', default=12.0, help='Distance from the ligand to include residues in the optimization.')
parser.add_argument('--bias_type', default='max_energy', help='Type of to apply in the non-dominated rank selection.')
parser.add_argument('--msa_restricted', action='store_true', help='Restrict simulation to the MSA sequence space.')
parser.add_argument('--cpus', default=48, help='Number of cpus to use for rosetta optimizations.')
parser.add_argument('--parallelization', default='slurm', help='Type of parallelization to use: slurm or mpirun.')
args=parser.parse_args()

job_folder = args.job_folder
population_size = int(args.population_size)
iterations = int(args.iterations)
objectives = list(args.objectives.split(','))
relax_cycles = int(args.relax_cycles)
max_mutations = args.max_mutations
if max_mutations != None:
    max_mutations = int(max_mutations)
params_folder = args.params_folder
neighbour_distance = float(args.neighbour_distance)
bias_type = args.bias_type
msa_restricted = args.msa_restricted
cpus = int(args.cpus)
parallelization = args.parallelization

# ### Get params files if folder is given
params = None
if params_folder != None:
    params = []
    for f in os.listdir('params/'):
        if f.endswith('.params'):
            params.append('params/'+f)

# ### Create MSD and add target states
msd = multistate_design.msd()
msd.addStateFromPDB('relax_models/mFMO_20-NAD-2-98-0_NTA-oriented.pdb', params_files=params, label='NTA-oriented')
msd.addStateFromPDB('relax_models/mFMO_20-NAD-3-91-4_ADE-oriented.pdb', params_files=params, label='ADE-oriented', negative_state=True)
msd.addStateSequence(1)

if msa_restricted:
    ## Add sequence restrictions here ##
    mutatable_positions = {65: ['S', 'A', 'G', 'C'],
                           67: ['Y', 'I'],
                           70: ['L', 'M'],
                           72: ['S', 'I', 'T', 'A', 'L', 'C'],
                           73: ['N', 'I', 'S'],
                           74: ['G', 'A', 'N', 'V', 'L', 'Y', 'T', 'S'],
                           75: ['P', 'L', 'G', 'Q', 'A'],
                           78: ['C', 'G', 'V', 'A', 'T', 'L', 'M', 'I', 'S', 'F'],
                           79: ['L', 'M', 'I', 'V', 'N', 'C', 'A', 'F', 'S', 'T', 'H', 'G'],
                           165: ['F', 'Y', 'H'],
                           185: ['H'],
                           186: ['A', 'S', 'T', 'G'],
                           204: ['G', 'V'],
                           206: ['S', 'A', 'R', 'K', 'G'],
                           207: ['Y', 'F', 'L', 'D', 'S', 'H', 'V', 'I', 'N', 'P'],
                           208: ['S', 'T'],
                           209: ['A', 'G', 'V', 'S'],
                           210: ['E', 'Q', 'D', 'I', 'V'],
                           211: ['D'],
                           212: ['I', 'L', 'V', 'S', 'M'],
                           214: ['S', 'T', 'L', 'M', 'V', 'I', 'A', 'C'],
                           215: ['Q', 'H', 'E', 'M'],
                           237: ['W', 'F', 'L', 'M'],
                           271: ['C', 'A', 'S', 'T', 'G'],
                           273: ['G'],
                           274: ['Y', 'F'],
                           291: ['N', 'E', 'L', 'T', 'R', 'S', 'A', 'K', 'H', 'D'],
                           317: ['D', 'Q', 'A', 'K', 'N', 'S', 'R', 'V', 'M', 'H', 'T', 'E'],
                           318: ['Q', 'L', 'F', 'E', 'V', 'S', 'M', 'Y', 'H', 'P'],
                           319: ['W', 'Y', 'L', 'F', 'I', 'H', 'A', 'C', 'V', 'T', 'G', 'N'],
                           320: ['Y', 'F', 'L', 'H'],
                           321: ['S', 'T', 'K', 'A', 'G', 'P', 'Q', 'V'],
                           397: ['F', 'L', 'W', 'Y', 'G', 'I', 'Q', 'M', 'T', 'V', 'A'],
                           400: ['W', 'M', 'G', 'Y', 'F', 'C', 'S', 'V', 'L', 'N', 'I', 'E', 'R'],
                           404: ['K', 'R', 'D', 'F', 'S', 'A'],
                           408: ['I', 'V', 'L', 'F', 'D', 'M', 'Y', 'T', 'P'],
                           409: ['M', 'L', 'R', 'V', 'I', 'T', 'S', 'A', 'F'],
                           411: ['F', 'Y', 'S', 'L', 'V', 'H', 'C'],
                           412: ['R', 'C', 'K', 'S', 'I', 'T']}
    ## ############################## ##

    # Remove positions that should be conserved
    mutatable_positions.pop(207)
    mutatable_positions.pop(317)

else:
    mutatable_positions = [65, 67, 70, 72, 73, 74, 75, 78, 79, 165, 185, 186, 204, 206, 207, 208, 209, 210, 211, 212, 214, 215, 237, 271, 273, 274, 291, 317, 318, 319, 320, 321, 397, 400, 404, 408, 409, 411, 412]

    # Remove positions that should be conserved
    mutatable_positions.pop(mutatable_positions.index(207))
    mutatable_positions.pop(mutatable_positions.index(317))

mutatable_positions = msd.setMutatablePositions(mutatable_positions, 'A')

# ### Add initial sequences from EDesign mutations

# Define mutants based on the state 1 sequence
mutants = [[(73, 'G'), (205, 'G'), (206, 'G'), (230, 'Y')],
           [(73, 'G'), (205, 'G'), (206, 'G')],
           [(205, 'G'), (206, 'G'), (230, 'Y')],
           [(67, 'M'), (73, 'G'), (79, 'M'), (165, 'L'), (319, 'F'), (321, 'G')],
           [(73, 'G'), (79, 'A'), (165, 'L'), (319, 'F'), (321, 'G'), (397, 'L'), (400, 'A'), (408, 'V')],
           [(67, 'M'), (73, 'G'), (79, 'M'), (165, 'L'), (291, 'A'), (319, 'F'), (321, 'G')],
           [(73, 'A'), (79, 'A'), (165, 'L'), (291, 'G'), (319, 'F'), (321, 'G'), (400, 'A')],
           [(67, 'M'), (79, 'A'), (165, 'L'), (291, 'M'), (319, 'F'), (321, 'G'), (397, 'L'), (400, 'A')],
           [(67, 'M'), (79, 'M'), (165, 'A'), (208, 'M'), (274, 'F'), (291, 'G'), (319, 'M'), (321, 'G'), (397, 'L'), (400, 'A'), (408, 'V')],
           [(67, 'M'), (73, 'G'), (78, 'A'), (79, 'M'), (165, 'L'), (291, 'G'), (319, 'F'), (400, 'A'), (408, 'V')],
           [(67, 'M'), (73, 'G'), (79, 'A'), (165, 'A'), (291, 'G'), (319, 'F'), (321, 'G'), (397, 'L')],
           [(67, 'M'), (73, 'G'), (79, 'M'), (165, 'A'), (291, 'A'), (319, 'F'), (397, 'L'), (400, 'A'), (408, 'V')],
           [(67, 'M'), (79, 'M'), (165, 'A'), (274, 'F'), (291, 'G'), (319, 'F'), (400, 'A')],
           [(67, 'M'), (73, 'G'), (79, 'A'), (165, 'A'), (274, 'F'), (291, 'G'), (319, 'A'), (321, 'G')],
           [(67, 'M'), (79, 'M'), (165, 'A'), (291, 'A'), (319, 'A'), (400, 'A'), (408, 'V')],
           [(65, 'A'), (67, 'M'), (73, 'G'), (79, 'A'), (165, 'L'), (208, 'A'), (319, 'F'), (321, 'G'), (400, 'A')],
           [(65, 'A'), (67, 'M'), (73, 'G'), (79, 'A'), (165, 'L'), (208, 'A'), (291, 'A'), (319, 'F'), (321, 'G'), (400, 'A')],
           [(67, 'M'), (73, 'G'), (79, 'M'), (165, 'A'), (319, 'F'), (400, 'A')],
           [(73, 'G'), (79, 'M'), (165, 'A'), (291, 'G'), (319, 'F'), (400, 'M'), (408, 'V')],
           [(79, 'M'), (208, 'M'), (319, 'A'), (400, 'A')],
           [(67, 'A'), (79, 'M'), (165, 'A'), (291, 'G'), (319, 'F'), (400, 'M'), (408, 'V')],
           [(73, 'G'), (79, 'M'), (165, 'A'), (208, 'M'), (318, 'G'), (319, 'M'), (400, 'A')],
           [(67, 'M'), (79, 'M'), (165, 'L'), (291, 'G'), (319, 'F')],
           [(67, 'M'), (79, 'A'), (165, 'L'), (208, 'A'), (291, 'G'), (319, 'A'), (321, 'G'), (400, 'A')],
           [(79, 'M'), (165, 'L'), (208, 'M'), (291, 'G'), (318, 'G'), (319, 'A'), (400, 'A')],
           [(79, 'M'), (165, 'L'), (206, 'G'), (208, 'F'), (291, 'G'), (319, 'F')],
           [(67, 'M'), (79, 'M'), (165, 'A'), (291, 'A'), (319, 'F'), (397, 'M'), (400, 'F')],
           [(73, 'G'), (79, 'M'), (165, 'L'), (319, 'F')],
           [(79, 'A'), (165, 'L'), (291, 'G'), (319, 'F'), (400, 'M')],
           [(79, 'M'), (165, 'A'), (291, 'G'), (319, 'F'), (321, 'G')],
           [(79, 'M'), (319, 'A'), (400, 'A')],
           [(67, 'M'), (73, 'G'), (79, 'M'), (165, 'A'), (291, 'G'), (319, 'F'), (400, 'A')],
           [(73, 'G'), (79, 'M'), (291, 'G'), (319, 'F'), (321, 'G')],
           [(79, 'M'), (291, 'G'), (319, 'M')],
           [(67, 'A'), (73, 'G'), (79, 'M'), (291, 'G'), (319, 'M'), (321, 'G'), (400, 'A')],
           [(73, 'G'), (79, 'M'), (291, 'A'), (319, 'F'), (321, 'G'), (400, 'A')],
           [(79, 'A'), (291, 'G'), (319, 'F'), (400, 'M')],
           [(73, 'G'), (79, 'A'), (291, 'G'), (319, 'F')],
           [(79, 'A'), (165, 'L'), (291, 'G'), (319, 'F')],
           [(165, 'A'), (319, 'F'), (321, 'G')],
           [(73, 'G'), (79, 'A'), (165, 'A'), (291, 'G'), (319, 'F')],
           [(67, 'A'), (79, 'A'), (165, 'A'), (319, 'F'), (321, 'G')],
           [(67, 'A'), (73, 'G'), (79, 'M'), (291, 'A'), (319, 'F'), (400, 'A')],
           [(73, 'G'), (165, 'L'), (319, 'F'), (321, 'G')],
           [(291, 'A'), (319, 'F'), (321, 'G'), (400, 'A')],
           [(73, 'G'), (79, 'M'), (291, 'A'), (321, 'G'), (400, 'A')],
           [(79, 'M')],
           [(79, 'M'), (291, 'G'), (319, 'F')],
           [(79, 'M'), (165, 'A'), (291, 'G'), (319, 'M')],
           [(67, 'A'), (73, 'G'), (79, 'M'), (319, 'A')],
           [(79, 'M'), (319, 'M'), (400, 'A')],
           [(79, 'M'), (165, 'A'), (318, 'G'), (319, 'M')],
           [(67, 'A'), (73, 'G'), (79, 'M'), (291, 'G'), (319, 'F')],
           [(319, 'F')],
           [(165, 'A'), (319, 'F')],
           [(319, 'M'), (400, 'A')],
           [(73, 'G'), (165, 'A'), (319, 'M'), (400, 'A')],
           [(291, 'G'), (319, 'F')],
           [(67, 'A'), (165, 'A')],
           [(65, 'G'), (67, 'A'), (165, 'A')],
           [(291, 'G'), (319, 'A'), (400, 'A')],
           [(291, 'G'), (319, 'M'), (321, 'G')],
           [(67, 'A'), (165, 'G'), (291, 'G'), (319, 'M')]]

# Add sequences to the MSD based on a list of mutations
sequences = msd.addSequencesFromMutations(mutants, 'A')

# Define catalytic distance
pose = msd.states[1].pose
for r in range(1, pose.total_residue()+1):
    residue = pose.residue(r)
    resid, chain = pose.pdb_info().pose2pdb(r).split()
    if residue.name() == 'FAD':
        at1 = (chain, resid, 'N5')
    elif residue.name() == 'NAD':
        at2 = (chain, resid, 'H25')

# ### Define the XML protocol to optimize sequence evaluations
xml = multistate_design.xmlProtocols.relaxAroundLigand('L', 'A', distances=[(at1, at2)], neighbour_distance=neighbour_distance, relax_cycles=relax_cycles)

# ### Define and run the Genetic algorithm
ga = multistate_design.geneticAlgorithm(msd, objectives=objectives, job_folder=job_folder, population_size=population_size,
                                        xml_protocol=xml, iterations=iterations, max_mutations=max_mutations, bias_type=bias_type)
ga.runGeneticAlgorithm(cpus=cpus, parallelization=parallelization)
