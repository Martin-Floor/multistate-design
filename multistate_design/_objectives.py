import os
import pandas as pd
import numpy as np
import time
from ._silentfile import silent
import io
import itertools
from ._resources import open_packaged_script

class compute:
    """
    Class for calculating metrics with external programs.
    """

    class netsolp:
        """
        Calculates NetsolP solubility or usability predictions for a set of input sequences.
        """

        def __init__(self, iteration_folder, chain, sequences, netsolp_path, model='ESM1b', prediction='SU',):
            """
            Initialises the NetsolP computation class.

            Parameters
            ==========
            sequences : dict
                Dictionary containing the input sequences
            iteration_folder : str
                Path to the current iteration folder
            """

            models = ['ESM12', 'ESM1b', 'Distilled', 'Both']
            if model not in models:
                raise ValueError('The given model type is not recognised. It should be %s' % str(models))

            predicitons = ['S', 'U', 'SU']
            if prediction not in predicitons:
                raise ValueError('The given prediction type is not recognised. It should be %s' % str(predicitons))

            self.chain = chain
            self.sequences = sequences
            self.job_folder = iteration_folder+'/netsolp'
            self.netsolp_path = netsolp_path
            self.netsolp_script = netsolp_path+'/predict.py'
            self.models_path = netsolp_path+'/models'
            self.model = model
            self.prediction = prediction

        def setUpIterationInputs(self):
            """
            Set up the inputs for the netsolp calculation.
            """

            # Create job folders
            if not os.path.exists(self.job_folder):
                os.mkdir(self.job_folder)

            # Create input folder
            self.input_folder = self.job_folder+'/input_files'
            if not os.path.exists(self.input_folder):
                os.mkdir(self.input_folder)

            # Create output folder
            self.output_folder = self.job_folder+'/output_files'
            if not os.path.exists(self.output_folder):
                os.mkdir(self.output_folder)

            self.output_csv = self.output_folder+'/'+self.chain+'_'+'prediction.csv'

            # Generate input files
            _writeFastaFile(self.sequences, self.input_folder+'/'+self.chain+'_'+'sequences.fasta')

            # Create execution script
            with open(self.input_folder+'/predict.sh', 'w') as bash:
                bash.write('python ')
                bash.write(self.netsolp_script+' ')
                bash.write('--FASTA_PATH '+self.input_folder+'/'+self.chain+'_'+'sequences.fasta ')
                bash.write('--OUTPUT_PATH '+self.output_csv+' ')
                bash.write('--MODEL_TYPE '+self.model+' ')
                bash.write('--PREDICTION_TYPE '+self.prediction+' ')
                bash.write('--MODELS_PATH '+self.models_path+' ')
                bash.write('\n')

        def compute(self):
            """
            Compute NetsolP predictions.
            """
            command = 'bash '+self.input_folder+'/predict.sh\n'
            command += 'cd ../\n' # Check that it correctly goes back
            os.system(command)

        def readResults(self):
            """
            Read NetsolP predicitons.
            """
            predictions = {}
            predictions['Chain'] = []
            predictions['Index'] = []

            if not os.path.exists(self.output_csv):
                raise ValueError('Something went wrong! NetsolP calculation failed.')

            # Read predicition data
            data = pd.read_csv(self.output_csv)

            # Store predicted values
            predictions['Chain'] += [self.chain]*data.shape[0]
            predictions['Index'] += data['sid'].tolist()

            if 'predicted_solubility' in data:
                predictions.setdefault('Solubility',[])
                predictions['Solubility'] += data['predicted_solubility'].tolist()
            if 'predicted_usability' in data:
                predictions.setdefault('Usability',[])
                predictions['Usability'] += data['predicted_usability'].tolist()

            # Convert to dataframe
            predictions = pd.DataFrame(predictions).set_index(['Chain', 'Index'])
            predictions.to_csv(self.output_csv)

            return predictions

    class pottsEnergy:
        """
        Compute the Potts energy of the given sequences using the provided fields and coupling terms.
        """
        def __init__(self, iteration_folder, chain, sequences, fields, couplings, indexes):

            self.chain = chain
            self.sequences = sequences
            self.job_folder = iteration_folder+'/potts'
            self.fields = fields
            self.couplings = couplings
            self.indexes = indexes

            # Define alphabet indexes
            self.aa_to_index = {'-': 0, 'A': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5, 'G': 6,
                                'H': 7, 'I': 8, 'K': 9, 'L': 10, 'M': 11, 'N': 12, 'P': 13,
                                'Q': 14, 'R': 15, 'S': 16, 'T': 17, 'V': 18, 'W': 19, 'Y': 20}

        def setUpIterationInputs(self):

            # Create job folders
            if not os.path.exists(self.job_folder):
                os.mkdir(self.job_folder)

            self.output_csv = self.job_folder+'/'+self.chain+'_'+'energies.csv'

        def compute(self):

            H = self.fields
            E = self.couplings
            N = self.fields.shape[0]

            potts_energy = {}
            potts_energy['Index'] = []
            potts_energy['Chain'] = []
            potts_energy['Potts Energy'] = []
            potts_energy['Fields Energy'] = []
            potts_energy['Couplings Energy'] = []

            for sequence_id in self.sequences:

                sequence = self.sequences[sequence_id]
                sequence = ''.join(sequence[i] if isinstance(i, int) else i for i in self.indexes)

                i_to_aa = {i:aa for i,aa in enumerate(sequence)}

                # Get field scores for each sequence
                h_scores = np.array([H[(self.aa_to_index[aa], i)] for i,aa in i_to_aa.items()])

                # Get coupling scores for each sequence
                e_scores = np.array([E[(i, j, self.aa_to_index[i_to_aa[i]], self.aa_to_index[i_to_aa[j]])]\
                                       for i,j in itertools.combinations(list(i_to_aa.keys()), 2)])

                # Compute total energy
                h_energy = -np.sum(h_scores)
                e_energy = -np.sum(e_scores)
                energy = e_energy+h_energy

                potts_energy['Index'].append(sequence_id)
                potts_energy['Chain'].append(self.chain)
                potts_energy['Potts Energy'].append(energy)
                potts_energy['Fields Energy'].append(h_energy)
                potts_energy['Couplings Energy'].append(e_energy)

            potts_energy = pd.DataFrame(potts_energy).set_index(['Chain', 'Index'])
            potts_energy.to_csv(self.output_csv)

    class sitemap:
        """
        Calculates sitemap scores for a given residue selection.
        """

        def __init__(self, iteration_folder, state, residue_selection, params=None):
            """
            Parameters
            ==========
            iteration_folder : str
                Path to the iteration folder.
            state : int
                The state for which the calculation will be carried out.
            residue_selection : list
                A list of the residues as tuples (residue_index, chain_id) defining
                where to look for the pocket.
            params : list
                A list of params files for reading the silent files from the state
                optimization outputs.
            """

            self.state = state
            self.iteration_folder = iteration_folder
            if isinstance(residue_selection, tuple):
                residue_selection = [residue_selection]
            self.residue_selection = residue_selection
            self.params = params

            self.job_folder = iteration_folder+'/sitemap'

            self.prepwizard_path = self.job_folder+'/prepwizard'
            self.prepwizard_state_folder = self.prepwizard_path+'/state_'+str(self.state).zfill(2)
            self.prepwizard_input_folder = self.prepwizard_state_folder+'/input_files'
            self.prepwizard_output_folder = self.prepwizard_state_folder+'/output_files'

            self.sitemap_path = self.job_folder+'/sitemap'
            self.sitemap_state_folder = self.sitemap_path+'/state_'+str(self.state).zfill(2)
            self.sitemap_input_folder = self.sitemap_state_folder+'/input_files'
            self.sitemap_output_folder = self.sitemap_state_folder+'/output_files'

        def setUpIterationInputs(self):
            """
            Set up input folders for the given state optimized poses for prepwizard
            and sitemap calculations.
            """

            # Create job folders
            if not os.path.exists(self.job_folder):
                os.mkdir(self.job_folder)

            # Create calculation folders
            if not os.path.exists(self.prepwizard_path):
                os.mkdir(self.prepwizard_path)

            if not os.path.exists(self.sitemap_path):
                os.mkdir(self.sitemap_path)

            # Create state folders
            if not os.path.exists(self.prepwizard_state_folder):
                os.mkdir(self.prepwizard_state_folder)

            if not os.path.exists(self.sitemap_state_folder):
                os.mkdir(self.sitemap_state_folder)

            # Create input folders
            if not os.path.exists(self.prepwizard_input_folder):
                os.mkdir(self.prepwizard_input_folder)

            if not os.path.exists(self.sitemap_input_folder):
                os.mkdir(self.sitemap_input_folder)

            # Create output folders
            if not os.path.exists(self.prepwizard_output_folder):
                os.mkdir(self.prepwizard_output_folder)

            if not os.path.exists(self.sitemap_output_folder):
                os.mkdir(self.sitemap_output_folder)

            # Write input PDB files for prepwizard
            state_silent_file = self.iteration_folder+'/output_files/'+str(self.state).zfill(2)+'_population.out'
            if not os.path.exists(state_silent_file):
                raise ValueError(f'No optimization output was found for state {self.state} at {self.iteration_folder}/output_files/')

            silent_object = silent(state_silent_file, params=self.params)
            silent_object.extractPoses(self.prepwizard_input_folder)

        def computePrepwizard(self, cpus=1):
            """
            Execute prepwizard calculations.
            """

            def _checkLog(log_file):
                success = False
                with open(log_file) as log:
                    for l in log:
                        if 'successfully' in l:
                            success = True
                return success

            def _isFinished(self):

                finished = {}
                for f in os.listdir(self.prepwizard_input_folder):
                    if not f.endswith('.pdb'):
                        continue
                    finished[f.replace('.pdb', '.log')] = False

                for m in finished:
                    if os.path.exists(self.prepwizard_output_folder+'/'+m):
                        finished[m] = _checkLog(self.prepwizard_output_folder+'/'+m)
                    else:
                        return False

                if all([finished[s] for s in finished]):
                    return True
                else:
                    return False

            jobs = []
            for f in sorted(os.listdir(self.prepwizard_input_folder)):

                if not f.endswith('.pdb'):
                    continue

                command = 'cd '+self.prepwizard_output_folder+'\n'
                command += '"${SCHRODINGER}/utilities/prepwizard" '
                command += '../input_files/'+f+' '
                command += f+' '
                command += '-f 2005 '
                command += '-rmsd 0.3 '
                command += '-JOBNAME '+f.replace('.pdb','')+' '
                command += '-HOST localhost:1 '
                command += '-WAIT\n'
                command += 'cd '+'../'*6+'\n'

                jobs.append(command)

            _parallel(jobs, cpus=cpus, folder=self.prepwizard_state_folder)
            os.system('bash '+self.prepwizard_state_folder+'/commands')

            while not _isFinished(self):
                time.sleep(2)

        def computeSitemap(self, cpus=1, site_box=10, resolution='fine', reportsize=100,
                           sidechain=True):
            """
            Execute sitemap calculations.
            """

            def _checkLog(log_file):
                success = False
                with open(log_file) as log:
                    for l in log:
                        if 'successfully' in l:
                            success = True
                return success

            def _isFinished(self):

                finished = {}
                for f in os.listdir(self.sitemap_input_folder):
                    if not f.endswith('.mae'):
                        continue
                    finished[f.replace('_protein.mae', '.log')] = False

                for m in finished:
                    if os.path.exists(self.sitemap_output_folder+'/'+m):
                        finished[m] = _checkLog(self.sitemap_output_folder+'/'+m)
                    else:
                        return False

                if all([finished[s] for s in finished]):
                    return True
                else:
                    return False

            jobs = []
            for f in sorted(os.listdir(self.prepwizard_output_folder)):

                if not f.endswith('.pdb'):
                    continue

                # Convert prepwizard output to sitemap MAE
                _copyScriptFile(self.sitemap_state_folder, 'prepareForSiteMap.py')
                script_path = self.sitemap_state_folder+'/._prepareForSiteMap.py'
                sequence_name = f.replace('.pdb', '')

                input_mae = self.sitemap_input_folder+'/'+sequence_name+'_protein.mae'
                if not os.path.exists(input_mae):
                    command = '"${SCHRODINGER}/run" '+script_path+' '
                    command += self.prepwizard_output_folder+'/'+f+' '
                    command += self.sitemap_input_folder+' '
                    command += '--protein_only '
                    os.system(command)

                command = 'cd '+self.sitemap_output_folder+'\n'
                command += '"${SCHRODINGER}/sitemap" '
                command += '-j '+sequence_name+' '
                command += '-prot ../input_files/'+sequence_name+'_protein.mae '
                command += '-sitebox '+str(site_box)+' '
                command += '-resolution '+str(resolution)+' '
                command += '-keepvolpts yes '
                command += '-keeplogs yes '
                command += '-reportsize '+str(reportsize)+' '

                # For chain and residue index
                for r in self.residue_selection:
                    if isinstance(r, tuple) and len(r) == 2:
                        command += '-siteasl \"chain.name '+str(r[1])+' and res.num {'+str(r[0])+'} '
                    else:
                        raise ValueError('Incorrect residue definition!')

                    if sidechain:
                        command += 'and not (atom.pt ca,c,n,h,o)'
                    command += '\" '
                command += '-HOST localhost:1 '
                command += '-TMPLAUNCHDIR '
                command += '-WAIT\n'
                command += 'cd '+'../'*6+'\n'

                jobs.append(command)

            _parallel(jobs, cpus=cpus, folder=self.sitemap_state_folder)
            os.system('bash '+self.sitemap_state_folder+'/commands')

            while not _isFinished(self):
                time.sleep(2)

        def readResults(self):

            predictions = {}
            predictions['Index'] = []

            for f in sorted(os.listdir(self.sitemap_output_folder)):

                if not f.endswith('.log'):
                    continue

                sequence_name = f.replace('.log', '')
                cond = False
                with open(self.sitemap_output_folder+'/'+f) as lf:
                    for l in lf:
                        if l.startswith('SiteScore'):
                            scores = l.split()
                            cond = True
                            continue
                        if cond:
                            for s,v in zip(scores, l.split()):
                                predictions.setdefault(s,[])
                                predictions[s].append(float(v))
                            predictions['Index'].append(sequence_name)
                            cond = False

            predictions = pd.DataFrame(predictions).set_index('Index')

            predictions.to_csv(self.job_folder+'/'+'sitemap_'+str(self.state).zfill(2)+'.csv')

            return predictions

def _writeFastaFile(sequences, output_file):
    """
    Write sequences to a fasta file.

    Parameters
    ----------
    sequences : dict
        Dictionary containing as values the strings representing the sequences
        of the proteins to align and their identifiers as keys.

    output_file : str
        Path to the output fasta file
    """

    # Write fasta file containing the sequences
    with open(output_file, 'w') as of:
        for name in sequences:
            of.write('>'+name+'\n')
            of.write(sequences[name]+'\n')

def _parallel(jobs, cpus=None, script_name='commands', folder='.'):
    """
    Generates scripts to run jobs simultaneously in N Cpus in a local computer,
    i.e., without a job manager. The input jobs must be a list representing each
    job to execute as a string and the list order will be prioritized upon execution.

    Two different scripts are written to execute the jobs in bash language. For
    example, if the script_name variable is set to commands and the cpus to 4, five
    scripts will be written:

    - commands
    - commands_0
    - commands_1
    - commands_2
    - commands_3
    ...

    The jobs to execute are distributed into the numbered scripts. Each numbered
    script contains a sub set of jobs that will be executed in a sequential manner.
    The numberless script execute all the numbered scripts in the background, using
    the nohup command, and redirecting the output to different files for each numbered
    script. To execute the jobs is only necessary to execute:

    'bash commands'

    Parameters
    ----------
    jobs : list
        List of strings containing the commands to execute jobs.
    cpus : int
        Number of CPUs to use in the execution.
    script_name : str
        Name of the output scripts to execute the jobs.
    """
    # Write parallel execution scheme #

    if cpus == None:
        cpus = min([len(jobs), 10])
        print(f'Number of CPU not given, using {cpus} by default.')

    if len(jobs) < cpus:
        print('The number of jobs is less than the number of CPU.')
        cpu = len(jobs)
        print('Using %s CPU' % cpu)

    # Open script files
    zf = len(str(cpus))
    scripts = {}
    for c in range(cpus):
        scripts[c] = open(folder+'/'+script_name+'_'+str(c).zfill(zf),'w')
        scripts[c].write('#!/bin/sh\n')

    # Write jobs with list-order prioritization
    for i in range(len(jobs)):
        scripts[i%cpus].write(jobs[i])

    # Close script files
    for c in range(cpus):
        scripts[c].close()

    # Write script to execute them all in background
    with open(folder+'/'+script_name,'w') as sf:
        sf.write('#!/bin/sh\n')
        sf.write('for script in '+folder+'/'+script_name+'_'+'?'*zf+'; do nohup bash $script &> ${script%.*}.nohup& done\n')

def _copyScriptFile(output_folder, script_name, no_py=False, subfolder=None, hidden=True):
    """
    Copy a script file from the multistate_design package.

    Parameters
    ==========

    """
    # Get script
    path = "multistate_design/scripts"
    if subfolder != None:
        path = path+'/'+subfolder

    script_file = open_packaged_script(path.replace("/", "."), script_name)
    script_file = io.TextIOWrapper(script_file)

    # Write control script to output folder
    if no_py == True:
        script_name = script_name.replace('.py', '')

    if hidden:
        output_path = output_folder+'/._'+script_name
    else:
        output_path = output_folder+'/'+script_name

    with open(output_path, 'w') as sof:
        for l in script_file:
            sof.write(l)
