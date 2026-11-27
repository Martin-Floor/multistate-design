import os
import shutil
import random
import sys

def setUpMSD(job_folder, msd_script, input_pdb=None, objectives='total_score', population_size=100,
             replicas=10, iterations=200, cpus=48, relax_cycles=5, neighbour_distance=12.0, params_folder=None,
             parallelization='mpirun', max_mutations=None, bias_type='max_energy', full_relax=False,
             n_attempts=1, additional_folders=None, msa_restricted=False, seed=None, not_native_aa=False,
             interfaces=None, fixed_chains=None, sugars=False, msd_version=None, input_files_folder=None,
             design_residues=None, null_mover=False, design_library=None, index_offset=None, not_dev_null=False,
             potts_fields=None, potts_couplings=None, potts_alignment=None):
    """ 
    Set up MSD calculations using a custom script. The script should have implemented the options
    listed in this function. If any keyword is missing it should be added as an optional argument,
    this is equal to None.

    Parameters
    ==========
    job_folder: str
        Path to the working folder
    msd_script: str
        Path to the msd script
    input_pdb : str
        Path to the input_pdb
    objectives: list, tuple or str
        Objectives to optimize
    population_size: int
        Max population size, default 100
    replicas: int
        Number of replicas to make
    iterations: int
        Number of iterations for the genetica algorithm
    cpus: int
        Number of cpus
    relax_cycles: int
        Relax cycles for the rosetta optimitzation
    neighbour_distance: float
        Neighbour_distance for the rosetta optimitzation
    params_folder : str
        Path to the folder containing param and or patches files
    parallelization: str
        Parallelization program to use, mpi or slurm
    max_mutations: int
        Constrain for maximum mutations for a sequence, if not given, set max mutation constraints to the length of mutatable positions
    bias_type: str
        Type of the bias for the selection of the parents
    additional_folders: str
        Path to the additional folders if necessary
    msa_restricted: bool
        Flag for the restriccions of mutations to the residues obtained from msa
    seed: int
        Seed for the random number generator
    not_native_aa: bool
        Flag for the not native aminoacids
    fixed_chains : list
        Chains to fix during relax.
    sugars : bool
        Use Rosetta carbohydrate implementation?
    full_relax : bool
        Only write flags relevant to full relax XML protocol.
    msd_version : str
        Version of the MSD conda environment, e.g., msd_version='test'
    input_files_folder : str
        Path to the folder containing the input files.
    design_residues : str
        Path to a json file defining the list of design residues.
    null_mover : bool
        Whether to skip the relax step at the optimization (debug only)
    design_library : str
        Path to a json file containing the mutational scheme.
    index_offset : int
        Index to match an offset in the reisdue numbering.
    not_dev_null : bool
        Print standard output.
    interfaces : Ruite??

    Returns
    =======
    jobs: list
        List of string with the commands to lunch
    """

    if isinstance(objectives, str):
        objectives = [objectives]
    if not isinstance(objectives, list):
        raise ValueError('Objectives must be a single objective as a string or a list of them.')

    if isinstance(replicas, int):
        replicas = [r for r in range(1, replicas + 1)]
    if not isinstance(replicas, list):
        raise ValueError('Replicas must be given as a single integer for a range or as a list of replicas integers')

    # Create job folder
    if not os.path.exists(job_folder):
        os.mkdir(job_folder)

    if input_files_folder:
        if os.path.exists(job_folder+'/'+input_files_folder):
            shutil.rmtree(job_folder+'/'+input_files_folder)
        shutil.copytree(input_files_folder, job_folder+'/'+input_files_folder)

    # Copy params folder
    if params_folder:
        if not additional_folders:
            additional_folders = [params_folder]
        else:
            additional_folders.append(params_folder)

    # Copy additional folders to job folder
    if additional_folders is not None:

        if isinstance(additional_folders, str):
            additional_folders = [additional_folders]

        for folder in additional_folders:

            # Get the folder name
            if '/' in folder:
                folder_name = folder.split('/')[-1]
                if folder_name == '':
                    folder_name = folder.split('/')[-2]
            else:
                folder_name = folder

            # Copy folder to job folder
            if not os.path.exists(job_folder + '/' + folder_name):
                shutil.copytree(folder, job_folder + '/' + folder_name)

    # Get the script name
    if '/' in msd_script:
        script_name = msd_script.split('/')[-1]
        if script_name == '':
            script_name = msd_script.split('/')[-2]
    else:
        script_name = msd_script

    # Copy script to job folder
    shutil.copyfile(msd_script, job_folder + '/' + script_name)

    if seed is not None:
        seed = int(seed)
    else:
        seed = random.randrange(10000000)

    # Create replica folders
    jobs = []
    for r in replicas:
        command = 'cd ' + job_folder + '\n'
        for a in range(n_attempts):
            if msd_version == 'local':
                command += 'python ' + msd_script + ' '
            elif msd_version == None:
                command += 'python ' + msd_script + ' '
            else:
                command += 'python ' + msd_script + ' '
            command += str(r).zfill(len(str(max(replicas)))) + ' '  # Job folder
            if input_pdb:
                command += '--input_pdb '+input_pdb+' '
            command += '--population_size ' + str(population_size) + ' '
            command += '--objectives ' + ','.join(objectives) + ' '
            command += '--iterations ' + str(iterations) + ' '
            command += '--relax_cycles ' + str(relax_cycles) + ' '
            if design_library:
                command += '--design_library '+design_library+' '
            if max_mutations is not None:
                command += '--max_mutations ' + str(max_mutations) + ' '
            if not full_relax and neighbour_distance:
                command += '--neighbour_distance ' + str(neighbour_distance)+' '
            if params_folder:
                if params_folder.endswith('/'):
                    params_folder = params_folder[:-1]
                command += '--params_folder ' + str(params_folder.split('/')[-1])+' '
            if interfaces:
                command += f'--interfaces {" ".join(interfaces)} '
            if design_residues:
                command += '--design_residues '+design_residues+' '
            if fixed_chains:
                command += f'--fixed_chains {" ".join(fixed_chains)} '
            command += '--bias_type ' + bias_type + ' '
            if msa_restricted:
                command += '--msa_restricted '
            if index_offset:
                command += '--index_offset '+str(index_offset)+' '
            command += '--cpus ' + str(cpus) + ' '
            command += '--parallelization ' + str(parallelization) + ' '
            if null_mover:
                command += '--null_mover '
            command += '--seed ' + str(seed + r) + ' '
            command += '--rosetta_seed ' + str(seed) + ' '
            if not_native_aa:
                command += '--not_native_aa '
            if sugars:
                command += '--sugars '
            if not_dev_null:
                command += '--not_dev_null '
            if potts_fields and potts_couplings and potts_alignment:
                command += f'--potts_field {potts_fields} --potts_coupling {potts_couplings} --potts_aligned {potts_alignment} '
            command += '\n'
        command += 'cd ' + '../' * len(job_folder.split('/')) + '\n'
        jobs.append(command)

    return jobs
