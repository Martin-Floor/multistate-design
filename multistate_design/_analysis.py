import ast
import io
import os
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
from ._resources import open_packaged_script

from ._scorefiles import readScoreFile  # re-exported: see _scorefiles
from ._silentfile import silent


class analyseGeneticAlgorithm:

    def __init__(self, folders, native_sequence_index=None, zfill=None):

        if isinstance(folders, str):
            folders = [folders]

        if not isinstance(folders, list):
            raise ValueError("The folders input must be a string or a list.")

        self.folders = folders
        self.scores = None
        self.states = {}
        self.iterations = {}
        self.native_sequence_index = native_sequence_index
        if zfill is None:  # iter = 6, seq = 8
            self.zfill = {}
            self.zfill["Iteration"] = 3
            self.zfill["Sequence"] = 5
        else:
            self.zfill = {}
            self.zfill["Iteration"] = zfill["Iteration"]
            self.zfill["Sequence"] = zfill["Sequence"]

        self._checkInputFolders()

    def setTargetState(self, state, positive_state):
        """
        Set if state is a negative or a positive target state for design.
        """

        self.states[state] = positive_state

    def readScores(
        self,
        native_sequence_index=None,
        output_file="msd_scores.csv",
        debug=False,
        overwrite=False,
        omit_failed=False,
    ):
        """
        Gather all scores from all iterations to a single DataFrame.

        Analysis supports the GA's single active chain A. Match saved sequences,
        bound/apo records and sequence-level scores by identity, independently
        of file row order. Missing, repeated or inconsistent identities raise
        ValueError, including when omit_failed=True. Equal score values belonging
        to distinct sequences are retained.

        If output_file already exists and overwrite=False, load that cached CSV
        unchanged. Use a new output path or overwrite=True to rebuild the table
        from the saved iteration inputs and scores.
        """

        self.native_sequence_index = native_sequence_index

        if not os.path.exists(output_file) or overwrite:

            self.scores = {}
            self.scores["Folder"] = []
            self.scores["Iteration"] = []
            self.scores["Sequence"] = []
            self.scores["State"] = []
            data = {}

            # Skip iterations with incomplete files
            skip_iterations = {}
            skip_directories = {}
            n_states = None
            for folder in self.folders:
                data[folder] = {}
                skip_iterations[folder] = []
                skip_directories[folder] = []
                for iteration in sorted(os.listdir(folder)):

                    # Skip files inside folder
                    if not os.path.isdir(folder + "/" + iteration):
                        skip_directories[folder].append(iteration)
                        continue

                    # Skip non iteartion folders inside GA folder
                    try:
                        int(iteration)
                    except:
                        skip_directories[folder].append(iteration)
                        continue

                    data[folder][iteration] = {}
                    entries_count = {}
                    states_counts = 0
                    iteration_output = folder + "/" + iteration + "/output_files"
                    if (
                        not os.path.exists(iteration_output)
                        or len(os.listdir(iteration_output)) == 0
                    ):
                        print("Directory %s is empty." % iteration_output)
                        print("Skipping iteration %s" % iteration)
                        skip_iterations[folder].append(iteration)
                    files = os.listdir(iteration_output)
                    if "ROSETTA_CRASH.log" in files:
                        print(f"Rosetta crash log in {iteration_output}")
                        print(f"Skipping iteration {iteration}")
                        skip_iterations[folder].append(iteration)
                    for f in os.listdir(iteration_output):
                        if f.endswith(".out") and "apo" not in f:
                            state = int(f.split("_")[0])
                            score_file = folder + "/" + iteration + "/output_files/" + f
                            if os.path.getsize(score_file) == 0:
                                print("File %s is empty." % score_file)
                                print("Skipping iteration %s" % iteration)
                                skip_iterations[folder].append(iteration)
                                continue
                            else:
                                entries_count[state] = readScoreFile(
                                    score_file, count_entries=True
                                )
                                for s in entries_count:
                                    if entries_count[s] != entries_count[state]:
                                        raise ValueError(
                                            "Bound score files have different record counts "
                                            "in %s at iteration %s: %s"
                                            % (folder, iteration, entries_count)
                                        )
                            states_counts += 1

                    if iteration not in skip_iterations[folder]:
                        if n_states == None:
                            n_states = states_counts
                        elif n_states > states_counts:
                            print(
                                "Missing state files in folder %s at iteration %s"
                                % (folder, iteration)
                            )
                            print("Skipping iteration %s" % iteration)
                            skip_iterations[folder].append(iteration)

                skip_iterations[folder] = list(set(skip_iterations[folder]))

            apo_output = False
            first_print = True
            for folder in self.folders:
                data[folder] = {}
                self.iterations[folder] = []
                for iteration in sorted(os.listdir(folder)):
                    if (
                        iteration in skip_iterations[folder]
                    ):  # Skip incomplete iterations
                        continue
                    elif (
                        iteration in skip_directories[folder]
                    ):  # Skip non iteration folders
                        continue

                    # Read iteration data
                    iteration_file = folder + "/" + iteration + "/iteration_data.csv"
                    iteration_data = self._analysisRowsByIndex(
                        pd.read_csv(iteration_file), iteration_file
                    )
                    if "Sequence" not in iteration_data:
                        raise ValueError("%s has no Sequence column" % iteration_file)
                    if not all(isinstance(value, str) and value
                               for value in iteration_data["Sequence"]):
                        raise ValueError("%s has a missing or invalid amino-acid sequence"
                                         % iteration_file)
                    sequence_labels = None

                    self.iterations[folder].append(int(iteration))
                    data[folder][iteration] = {}
                    for f in os.listdir(folder + "/" + iteration + "/output_files"):
                        if f.endswith(".out") and "apo" not in f:
                            state = int(f.split("_")[0])
                            score_file = folder + "/" + iteration + "/output_files/" + f
                            if state in data[folder][iteration]:
                                raise ValueError("More than one bound score file for state %s "
                                                 "in %s" % (state, iteration_file))
                            scores = readScoreFile(score_file, keep_duplicate_rows=True,
                                                   normalise_total_score=True)
                            indexes = self._analysisScoreIndexes(
                                scores, iteration_data.index, score_file
                            )
                            labels = dict(zip(indexes,
                                              [tag.rsplit("_", 1)[0] for tag in scores.index]))
                            if sequence_labels is None:
                                sequence_labels = labels
                            elif labels != sequence_labels:
                                raise ValueError("Sequence labels differ between bound states "
                                                 "in %s" % iteration_file)
                            scores["AA"] = iteration_data.loc[indexes, "Sequence"].to_list()
                            data[folder][iteration][state] = scores

                    if not data[folder][iteration]:
                        raise ValueError("No bound score records found for %s" % iteration_file)

                    # Read apo scores
                    apo_states = set()
                    for f in os.listdir(folder + "/" + iteration + "/output_files"):
                        if f.endswith(".out") and "apo" in f:
                            state = int(f.split("_")[0])
                            apo_output = True
                            score_file = folder + "/" + iteration + "/output_files/" + f
                            skip_columns = [
                                "score",
                                "time",
                                "total_energy",
                                "native_rmsd",
                            ]
                            apo_scores = readScoreFile(
                                score_file,
                                remove=skip_columns,
                                remove_last_tag_index=True,
                                keep_duplicate_rows=True,
                                normalise_total_score=True,
                            )

                            if state not in data[folder][iteration]:
                                raise ValueError("Apo score file %s has no bound state" % score_file)
                            if state in apo_states:
                                raise ValueError("More than one apo score file for state %s "
                                                 "in %s" % (state, iteration_file))
                            apo_states.add(state)
                            self._analysisScoreIndexes(
                                apo_scores, iteration_data.index, score_file
                            )
                            bound_scores = data[folder][iteration][state]
                            if set(apo_scores.index) != set(bound_scores.index):
                                raise ValueError("Apo and bound model identities differ for %s"
                                                 % score_file)
                            apo_scores = apo_scores.reindex(bound_scores.index)
                            if debug and first_print:
                                print("Apo and bound score identities match.")
                                first_print = False
                            for term in apo_scores:
                                bound_scores["apo_" + term] = apo_scores[term]

                    # Once apo data is present, every bound state must have a partner.
                    if apo_output and iteration not in skip_iterations[folder]:
                        missing_apo = set(data[folder][iteration]) - apo_states
                        if missing_apo:
                            raise ValueError("Missing apo score file for state(s) %s in %s"
                                             % (sorted(missing_apo), iteration_file))

                    # Sequence-level scores are shared by every structural state
                    # of that sequence; CSV row order does not establish identity.
                    objective_folders = (
                        ("NetSolP", folder + "/" + iteration + "/netsolp/output_files"),
                        ("Potts", folder + "/" + iteration + "/potts"),
                    )
                    for label, objective_folder in objective_folders:
                        if not os.path.isdir(objective_folder):
                            continue
                        for filename in sorted(os.listdir(objective_folder)):
                            if not filename.endswith(".csv"):
                                continue
                            if filename.split("_")[0] != "A":
                                raise ValueError("%s file %s is not for active chain A"
                                                 % (label, filename))
                            objective_file = objective_folder + "/" + filename
                            values = self._analysisRowsByIndex(
                                pd.read_csv(objective_file), objective_file
                            )
                            self._analysisRequireKeys(
                                values.index, iteration_data.index, objective_file
                            )
                            for term in values.columns:
                                if term == "Chain":
                                    continue
                                if (not pd.api.types.is_numeric_dtype(values[term])
                                        or pd.api.types.is_bool_dtype(values[term])
                                        or not np.isfinite(values[term].to_numpy()).all()):
                                    raise ValueError("%s column %r must contain finite numeric values"
                                                     % (objective_file, term))
                                column = "A_" + term
                                for state, state_scores in data[folder][iteration].items():
                                    if column in state_scores:
                                        raise ValueError("Repeated sequence-level column %r for %s"
                                                         % (column, objective_file))
                                    indexes = self._analysisScoreIndexes(
                                        state_scores, iteration_data.index, objective_file
                                    )
                                    state_scores[column] = values.loc[indexes, term].to_list()

                    ### Read sitemap values if found
                    sitemap_data = {}
                    if os.path.exists(folder + "/" + iteration + "/sitemap"):
                        for f in os.listdir(folder + "/" + iteration + "/sitemap/"):
                            if f.endswith(".csv"):
                                _, state = f.split(".")[0].split("_")
                                state = int(state)
                                sitemap_data[state] = pd.read_csv(
                                    folder + "/" + iteration + "/sitemap/" + f
                                )
                                for k in sitemap_data[state]:
                                    data[folder][iteration][state][k] = sitemap_data[
                                        state
                                    ][k].to_list()

            for folder in data:
                for iteration in data[folder]:
                    for state in data[folder][iteration]:
                        # Get the sequence names from the data[folder] indexes
                        sequences = [
                            "_".join(x.split("_")[:-1])
                            for x in data[folder][iteration][state].index
                        ]
                        population_size = len(sequences)
                        self.scores["Folder"] += [folder] * population_size
                        self.scores["Iteration"] += [int(iteration)] * population_size
                        self.scores["Sequence"] += sequences
                        self.scores["State"] += [state] * population_size
                        for term in data[folder][iteration][state]:
                            if term == "AA":
                                continue
                            self.scores.setdefault(term, [])
                            self.scores[term] += data[folder][iteration][state][
                                term
                            ].tolist()
                        self.scores.setdefault("AA", [])
                        self.scores["AA"] += data[folder][iteration][state]["AA"].to_list()

            # for k in self.scores:
            #     print(k, len(self.scores[k]))

            self.scores = pd.DataFrame(self.scores)
            self.scores.set_index(
                ["Folder", "Iteration", "Sequence", "State"], inplace=True
            )
            self.scores.sort_index(inplace=True)

            # Add mutations if native_sequence_index is given
            if self.native_sequence_index:
                self._getMutations(self.native_sequence_index)

            # Save dataframe
            self.scores.to_csv(output_file)

        else:
            self.scores = pd.read_csv(output_file)
            self.scores.set_index(
                ["Folder", "Iteration", "Sequence", "State"], inplace=True
            )
            self.scores.sort_index(inplace=True)

            # Convert mutations into list objects
            if "Mutations" in self.scores:
                mutations = []
                for m in self.scores["Mutations"]:
                    mutations.append(ast.literal_eval(m))
                self.scores["Mutations"] = mutations

            # Get list of iterations for each folder
            for folder in self.scores.index.levels[0]:
                folder_data = self.scores[
                    self.scores.index.get_level_values("Folder") == folder
                ]
                self.iterations[folder] = list(
                    set(folder_data.index.get_level_values("Iteration"))
                )

        return self.scores

    @staticmethod
    def _analysisRequireKeys(actual, expected, source):
        """Require the same sequence identities before associating saved values."""
        actual, expected = set(actual), set(expected)
        if actual != expected:
            raise ValueError(
                "%s has inconsistent sequence identities; missing %s, unexpected %s"
                % (source, sorted(expected - actual), sorted(actual - expected))
            )

    @staticmethod
    def _analysisRowsByIndex(frame, source):
        """Validate one chain-A table and return rows keyed by integral Index."""
        for column in ("Chain", "Index"):
            if column not in frame:
                raise ValueError("%s has no %s identity column" % (source, column))
        if frame.empty:
            raise ValueError("%s contains no sequence identities" % source)
        if not (frame["Chain"] == "A").all():
            raise ValueError("%s must contain only active chain A" % source)
        indexes = []
        for value in frame["Index"]:
            try:
                numeric = float(value)
                if (isinstance(value, (bool, np.bool_)) or not np.isfinite(numeric)
                        or numeric <= 0 or not numeric.is_integer()):
                    raise ValueError
                indexes.append(int(numeric))
            except (TypeError, ValueError, OverflowError):
                raise ValueError("%s has invalid sequence Index %r" % (source, value))
        if len(indexes) != len(set(indexes)):
            raise ValueError("%s has repeated sequence identities" % source)
        result = frame.copy()
        result["Index"] = indexes
        return result.set_index("Index")

    @classmethod
    def _analysisScoreIndexes(cls, scores, expected, source):
        """Validate one model per sequence and return its numeric sequence keys."""
        if scores is None:
            raise ValueError("%s has no SCORE description header" % source)
        indexes = []
        for tag in scores.index:
            fields = str(tag).split("_")
            if (len(fields) != 3 or fields[0] != "sequence"
                    or not fields[1].isdigit() or int(fields[1]) <= 0
                    or not fields[2].isdigit()):
                raise ValueError("%s has invalid sequence/model tag %r" % (source, tag))
            indexes.append(int(fields[1]))
        if len(indexes) != len(set(indexes)):
            raise ValueError("%s has repeated sequence identities or multiple models "
                             "for one sequence" % source)
        cls._analysisRequireKeys(indexes, expected, source)
        return indexes

    def getScores(self, dataset=None, folders=None, iterations=None, sequences=None,
                  states=None, copy=False):
        """
        Get scores filtered by their index values. The method filters the scores
        by each index type. If a list of the corresponding index is given it filters
        them by including all rows containing any index in the list.

        Optionally, an already filtered dataset can be given for consecutive filtering.

        Parameters
        ==========
        data : data
            An optional scores DataFrame to filter.

        """

        if isinstance(dataset, type(None)):
            dataset = self.scores

        if isinstance(dataset, type(None)):
            raise ValueError(
                "No scores were found. Did you run the readScores() function?"
            )

        # Fix inputs for generalizability of selections
        if iterations != None:
            if isinstance(iterations, str) or isinstance(iterations, int):
                iterations = [iterations]
            new_values = []
            for x in iterations:
                new_values.append(x)
            iterations = new_values

        # Fix inputs for generalizability of selections
        if sequences != None:
            if isinstance(sequences, str) or isinstance(sequences, int):
                sequences = [sequences]
            new_values = []
            for x in sequences:
                if isinstance(x, int):
                    new_values.append(
                        "sequence_" + str(x).zfill(self.zfill["Sequence"])
                    )
                else:
                    new_values.append(x)
            sequences = new_values

        # Generate a copy or a reference of the scores DF.
        if copy:
            filtered_scores = dataset.copy()
        else:
            filtered_scores = dataset

        # Filter scores by the given indexes
        filtered_scores = self._filterByIndex(filtered_scores, folders, 0)
        filtered_scores = self._filterByIndex(filtered_scores, iterations, 1)
        filtered_scores = self._filterByIndex(filtered_scores, sequences, 2)
        filtered_scores = self._filterByIndex(filtered_scores, states, 3)

        return filtered_scores

    def getObjectivesScores(self, objectives, data=None):
        """
        Get each objective and state combination as separate columns in a dataframe
        """

        # Get all scores data if not data was given
        if isinstance(data, type(None)):
            data = self.scores

        # Create data frame containing all the objectives' values for each sequence
        objectives_data = {}
        ref_state = list(self.states.keys())[
            0
        ]  # First positive state as reference to get sequences (as good as any)
        state_data = data[data.index.get_level_values("State") == ref_state]
        objectives_data["Folder"] = state_data.index.get_level_values("Folder")
        objectives_data["Iteration"] = state_data.index.get_level_values("Iteration")
        objectives_data["Sequence"] = state_data.index.get_level_values("Sequence")

        # Create a combined data frame for filtering
        for state in self.states:
            for o in objectives:
                objectives_data[str(state) + "_" + o] = data[
                    data.index.get_level_values("State") == state
                ][o].to_numpy()

        objectives_data = pd.DataFrame(objectives_data)
        objectives_data.set_index(["Folder", "Iteration", "Sequence"], inplace=True)

        return objectives_data

    def extractStructures(
        self,
        data,
        output_folder,
        download=False,
        host=None,
        host_folder=None,
        models_states=None,
        overwrite=False,
        sugars=False,
        separate_replicas=True,
        suffix="",
    ):
        """
        From a dataframe object extract all pose structures
        """

        # If not specified, extract first state models only
        if models_states == None:
            models_states = [1]

        # Get all silent files paths and the tags of the models to extract
        silent_files = {}
        params = {}
        patches = {}

        for index in data.index:
            folder = index[0]
            iteration = str(index[1]).zfill(self.zfill["Iteration"])
            tag = index[2]

            states = []
            for f in os.listdir(folder + "/" + iteration + "/output_files/"):
                #! May have to change to ".out" as score files not supported anymore
                if f.endswith(".sc"):
                    states.append(f.split("_")[0])

            for state in states:

                # If state not found in models_states
                if int(state) not in models_states:
                    continue

                silent_path = (
                    folder
                    + "/"
                    + iteration
                    + "/output_files/"
                    + str(state).zfill(2)
                    + "_population.out"
                )
                silent_files.setdefault(silent_path, [])
                if tag not in silent_files[silent_path]:
                    silent_files[silent_path].append(tag)

                # Get params files
                params.setdefault(silent_path, [])
                patches.setdefault(silent_path, [])

                if os.path.exists(folder + "/" + iteration + "/input_files/params"):
                    for d in os.listdir(
                        folder + "/" + iteration + "/input_files/params"
                    ):
                        pfp = folder + "/" + iteration + "/input_files/params/" + d
                        if pfp not in params[silent_path]:
                            params[silent_path].append(pfp)

                if os.path.exists(folder + "/" + iteration + "/input_files/patches"):
                    for d in os.listdir(
                        folder + "/" + iteration + "/input_files/patches"
                    ):
                        pfp = folder + "/" + iteration + "/input_files/patches/" + d
                        if pfp not in params[silent_path]:
                            patches[silent_path].append(pfp)

        # Create output folder
        if not os.path.exists(output_folder):
            os.mkdir(output_folder)

        # Read each silent file and extract the models
        skip = {}
        for s in silent_files:
            # Create subfolder to contain the models
            if separate_replicas:
                subfolder = "/".join([x for x in s.split("/")[:-3] if x != ""])
            else:
                subfolder = "/".join([x for x in s.split("/")[:-4] if x != ""])
                replica_folder = s.split("/")[-4]

            os.makedirs(output_folder + "/" + subfolder, exist_ok=True)

            # Silent file state
            state = s.split("/")[-1].split("_")[0]

            # Skip if silent file does not exists #
            if download and not os.path.exists(s):
                if host == None:
                    message = "The HPC host nam has not been defined. Set the host "
                    message += "keyword first."
                    raise ValueError(message)
                if host_folder == None:
                    message = "The MSD folder in the remote host must be given with "
                    message += "host_folder."
                    raise ValueError(message)

                host_folder_path = host_folder + "/" + s
                destination_folder = s
                downloadFile(host, host_folder_path, destination_folder)

            if not os.path.exists(s):
                print("Silent file %s do not exists!" % s)
                continue

            # Get models to skip because they were already extracted
            skip[state] = []
            for tag in silent_files[s]:
                if separate_replicas:
                    output_path = (
                        output_folder + "/" + subfolder + "/" + tag + "_" + state
                    )
                else:
                    output_path = (
                        output_folder
                        + "/"
                        + subfolder
                        + "/"
                        + replica_folder
                        + "_"
                        + tag
                        + "_"
                        + state
                    )
                if suffix:
                    output_path = output_path + "_" + suffix
                if os.path.exists(output_path) and not overwrite:
                    print("PDB file for model %s already exists" % tag)
                    skip[state].append(tag)

            # If all models were already extracted skip before reading the silent file
            if len(skip[state]) == len(silent_files[s]):
                continue

            # read silent file
            silent_object = silent(
                s, params=params[s], patches=patches[s], sugars=sugars
            )

            # Extract models from the silent file
            for tag in silent_files[s]:
                if tag not in skip[state]:
                    if separate_replicas:
                        output_path = (
                            output_folder + "/" + subfolder + "/" + tag + "_" + state
                        )
                    else:
                        output_path = (
                            output_folder
                            + "/"
                            + subfolder
                            + "/"
                            + replica_folder
                            + "_"
                            + tag
                            + "_"
                            + state
                        )
                    if suffix:
                        output_path = output_path + "_" + suffix
                    output_path = output_path + ".pdb"

                    print(
                        "\nExtracting %s from silent file %s\n"
                        % (tag, silent_object.silent_file_path)
                    )
                    pose = silent_object.getPoseFromTag(tag + "_0001")
                    pose.dump_pdb(output_path)

    def writeSequencesToFasta(self, data, output_file):
        """
        Output all sequences in the dataframe to a fasta file.

        Parameters
        ==========
        data : pandas.DataFrame
            Scores dataframe from the analysis class.
        output_file : str
            Path to the output fasta file.
        """
        # Get sequences from dataframe
        sequences = {}
        for index, values in data.iterrows():
            name = f"{index[0]}-{index[1]}-{index[2]}"
            # sequences[index[2]] = values['AA']
            sequences[name] = values["AA"]

        # Write fasta file containing the sequences
        with open(output_file, "w") as of:
            for name in sequences:
                of.write(">" + name + "\n")
                of.write(sequences[name] + "\n")

    def setUpSitemapCalculations(
        self,
        residue_selection,
        params=None,
        keepvolpts=False,
        site_box=10,
        resolution="fine",
        reportsize=100,
        sidechain=True,
    ):
        """
        Set up sitemap calculations for each pose in the multistate_design folders.
        """

        jobs = []
        for folder in self.folders:

            # Get the number of states:
            states = []
            for f in os.listdir(folder + "/input_states"):
                states.append(f.split(".")[0].split("_")[1])

            for iteration in sorted(os.listdir(folder)):

                # Skip not iteration folders
                try:
                    int(iteration)
                except:
                    continue

                # Create calculation folders
                i_folder = folder + "/" + iteration
                sm_folder = i_folder + "/sitemap"

                if not os.path.exists(sm_folder):
                    os.mkdir(sm_folder)

                pw_sm_folder = sm_folder + "/prepwizard"
                sm_sm_folder = sm_folder + "/sitemap"

                if not os.path.exists(pw_sm_folder):
                    os.mkdir(pw_sm_folder)

                if not os.path.exists(sm_sm_folder):
                    os.mkdir(sm_sm_folder)

                for state in states:

                    pw_st_folder = pw_sm_folder + "/state_" + state
                    if not os.path.exists(pw_st_folder):
                        os.mkdir(pw_st_folder)

                    pw_i_folder = pw_st_folder + "/input_files"
                    if not os.path.exists(pw_i_folder):
                        os.mkdir(pw_i_folder)

                    pw_o_folder = pw_st_folder + "/output_files"
                    if not os.path.exists(pw_o_folder):
                        os.mkdir(pw_o_folder)

                    sm_st_folder = sm_sm_folder + "/state_" + state
                    if not os.path.exists(sm_st_folder):
                        os.mkdir(sm_st_folder)

                    sm_i_folder = sm_st_folder + "/input_files"
                    if not os.path.exists(sm_i_folder):
                        os.mkdir(sm_i_folder)

                    sm_o_folder = sm_st_folder + "/output_files"
                    if not os.path.exists(sm_o_folder):
                        os.mkdir(sm_o_folder)

                    # Extract poses
                    state_silent = silent(
                        i_folder + "/output_files/" + state + "_population.out",
                        params=params,
                    )
                    state_silent.extractPoses(pw_i_folder)

                    # Create command
                    for f in sorted(os.listdir(pw_i_folder)):

                        if not f.endswith(".pdb"):
                            continue

                        # Convert prepwizard output to sitemap MAE
                        _copyScriptFile(sm_st_folder, "prepareForSiteMap.py")
                        script_path = sm_st_folder + "/._prepareForSiteMap.py"
                        sequence_name = f.replace(".pdb", "")

                        command = "cd " + pw_o_folder + "\n"
                        command += '"${SCHRODINGER}/utilities/prepwizard" '
                        command += "../input_files/" + f + " "
                        command += f + " "
                        command += "-f 2005 "
                        command += "-rmsd 0.3 "
                        command += "-JOBNAME " + f.replace(".pdb", "") + " "
                        command += "-HOST localhost:1 "
                        command += "-WAIT\n"
                        command += "cd " + "../" * len(pw_o_folder.split("/")) + "\n"

                        input_mae = sm_i_folder + "/" + sequence_name + "_protein.mae"
                        if not os.path.exists(input_mae):
                            command += '"${SCHRODINGER}/run" ' + script_path + " "
                            command += pw_o_folder + "/" + f + " "
                            command += sm_i_folder + " "
                            command += "--protein_only\n"

                        command += "cd " + sm_o_folder + "\n"
                        command += '"${SCHRODINGER}/sitemap" '
                        command += "-j " + sequence_name + " "
                        command += (
                            "-prot ../input_files/" + sequence_name + "_protein.mae "
                        )
                        command += "-sitebox " + str(site_box) + " "
                        command += "-resolution " + str(resolution) + " "
                        if keepvolpts:
                            command += "-keepvolpts yes "
                        command += "-keeplogs yes "
                        command += "-reportsize " + str(reportsize) + " "

                        # For chain and residue index
                        for r in residue_selection:
                            if isinstance(r, tuple) and len(r) == 2:
                                command += (
                                    '-siteasl "chain.name '
                                    + str(r[0])
                                    + " and res.num {"
                                    + str(r[1])
                                    + "} "
                                )
                            else:
                                raise ValueError("Incorrect residue definition!")

                            if sidechain:
                                command += "and not (atom.pt ca,c,n,h,o)"
                            command += '" '
                        command += "-HOST localhost:1 "
                        command += "-TMPLAUNCHDIR "
                        command += "-WAIT\n"
                        command += "cd " + "../" * len(sm_o_folder.split("/")) + "\n"

                        jobs.append(command)

        return jobs

    def readSiteMapCalculations(self):
        """
        Read sitemap calculations into CSV files.
        """

        for folder in self.folders:

            # Get the number of states:
            states = []
            for f in os.listdir(folder + "/input_states"):
                states.append(f.split(".")[0].split("_")[1])

            for iteration in sorted(os.listdir(folder)):

                # Skip not iteration folders
                try:
                    int(iteration)
                except:
                    continue

                for state in states:

                    predictions = {}
                    predictions["Index"] = []

                    sm_o_folder = (
                        folder
                        + "/"
                        + iteration
                        + "/sitemap/sitemap/state_"
                        + state
                        + "/output_files"
                    )

                    for f in sorted(os.listdir(sm_o_folder)):

                        if not f.endswith(".log"):
                            continue

                        sequence_name = f.replace(".log", "")
                        cond = False

                        with open(sm_o_folder + "/" + f) as lf:
                            for l in lf:
                                if "SITEMAP FATAL ERROR" in l:
                                    log_name = f.replace(".log", "")
                                    print(f"Sitemap failed for model {log_name}")
                                    continue

                                if l.startswith("SiteScore"):
                                    scores = l.split()
                                    cond = True
                                    continue

                                if cond:
                                    for s, v in zip(scores, l.split()):
                                        predictions.setdefault(s, [])
                                        predictions[s].append(float(v))
                                    predictions["Index"].append(sequence_name)
                                    cond = False

                    predictions = pd.DataFrame(predictions).set_index("Index")
                    if not predictions.empty:
                        predictions.to_csv(
                            folder
                            + "/"
                            + iteration
                            + "/sitemap/"
                            + "sitemap_"
                            + state
                            + ".csv"
                        )

    def _filterByIndex(self, values, elements, level):
        if elements != None:
            if isinstance(elements, str) or isinstance(elements, int):
                elements = [elements]
            if not isinstance(elements, list):
                raise ValueError(
                    "Indexes must be given as a list, string, or int not as %s"
                    % type(elements)
                )
            for x in elements:
                if x not in self.scores.index.levels[level]:
                    raise ValueError("Index %s not found in scores data" % x)
            values = values[values.index.isin(elements, level=level)]
        return values

    def _getMutations(self, native_sequence_index):

        # Get native sequence for each folder
        sequences = self.getScores(sequences=native_sequence_index, states=1)
        native_sequence = {}
        for index, sequence in sequences.iterrows():
            native_sequence[index[0]] = sequence["AA"]

        # Calculate mutations regarding the native sequence
        mutations = []
        for index, data in self.scores.iterrows():
            reference = native_sequence[index[0]]
            target = data["AA"]
            ml = []
            for i, (r, s) in enumerate(zip(reference, target)):
                if r != s:
                    ml.append((r, i + 1, s))
            mutations.append(ml)

        # Add mutations to dataframe
        self.scores["Mutations"] = mutations

    def _checkInputFolders(self):
        """
        Check if input folders contain the correct MSD genetic algorithm format.
        """

        for folder in self.folders:
            found = False
            csv = False
            input = False
            output = False
            for d in os.listdir(folder):
                try:
                    int(d)  # Check folders containing iteration information.
                    found = True
                except:
                    continue
                if os.path.isdir(folder + "/" + d):
                    for sd in os.listdir(folder + "/" + d):
                        if sd == "iteration_data.csv":
                            csv = True
                        elif sd == "input_files":
                            input = True
                        elif sd == "output_files":
                            output = True

                if not csv or not input or not output:
                    print("Problem found with GA folder %s:" % folder)
                if not csv:
                    raise ValueError(
                        "\tFolder %s at iteration %s do not contain the iteration_data.csv file."
                        % (folder, int(d))
                    )
                elif not input:
                    raise ValueError(
                        "\tFolder %s at iteration %s do not contain the input_files folder."
                        % (folder, int(d))
                    )
                elif not output:
                    raise ValueError(
                        "\tFolder %s at iteration %s do not contain the output_files folder."
                        % (folder, int(d))
                    )

            if not found:
                raise ValueError(
                    "The input folder %s do not contain any iteration data." % folder
                )


def assignNonDominatedRanks(
    data,
    objectives,
    max_rank=1,
    min_sequences=None,
    inplace=False,
    by_index_column="Folder",
    output_file=None,
    cpus=None,
    overwrite=False,
):
    """
    Assign non dominated ranks to a dataframe using multiple columns.
    max_rank defines how many ranks will be assigned to the dataframe;
    entries in higher ranks than max_rank are given a rank of -1. If
    min_sequences is given, the ranks will be assigned until at least
    this number of sequences have a rank assigned.

    Parameters
    ==========
    data : pd.DataFrame
        Dataframe to assign the non-dominated ranks
    objectives : list
        The objectives to employ.
    max_rank : int
        The maximum number of rank to assign.
    min_sequences : int
        The minimum number of sequences to be assigned a rank.
    inplace : bool
        Modify the input dataframe.
    by_index_column : str
        Iterate the assignment for index matching the entries in the given index column.
    output_file : str
        Path to a CSV file to store the currently assigned ranks.
    cpus : str
        Number of CPUs to use to assign ND ranks.
    overwrite : bool
        Overwrite output file.
    Returns
    =======
    data : pd.DataFrame
        A copy of the given dataframe with an 'ND Ranks' column with the assigned ranks.
    """

    ranks = {}  # For storing rank values for each sequence
    assigned = []  # For storing already assigned ranks

    if min_sequences == None:
        min_sequences = 0

    if not inplace:
        data = data.copy()

    # Check if output_file exists
    if output_file and os.path.exists(output_file) and not overwrite:

        # Check file data to match the input data
        file_data = pd.read_csv(output_file)
        file_data.set_index(data.index.names, inplace=True)
        add = 0
        if file_data.shape != data.shape and "ND Ranks" not in data:
            add += 1
        if file_data.shape != (data.shape[0], data.shape[1] + add):
            raise ValueError(
                f"The given dataframe do not match the data in {output_file}"
            )
        data = file_data.astype({"ND Ranks": int})  # assign if they match

    # Assing ranks based on the combination of each state objectives
    if by_index_column:

        column_index = data.index.names.index(by_index_column)

        if cpus == None:
            cpus = min(len(data.index.levels[column_index]), cpu_count())
        pool = Pool(cpus)

        jobs = []
        for index in data.index.levels[column_index]:
            index_data = data[data.index.get_level_values(by_index_column) == index]

            # Check which ranks were previously assigned
            if "ND Ranks" in index_data:
                if index_data["ND Ranks"].max() == -1:
                    rank_count = 1
                else:
                    rank_count = index_data["ND Ranks"].max() + 1
            else:
                rank_count = 1

            # Fill ranks with previously assigned indexes
            if rank_count > 1:
                for index, v in index_data.iterrows():
                    if v["ND Ranks"] != -1:
                        ranks[index] = v["ND Ranks"]

            # Collect jobs
            if rank_count <= max_rank:
                jobs.append(
                    [index_data, objectives, rank_count, max_rank, min_sequences, ranks]
                )

        # Run rank assigments in parallel
        if jobs != []:
            results = pool.map(_assignRank, jobs)
            for r in results:
                for index in r:
                    ranks[index] = r[index]

    # Assign ranks to dataframe
    sequences_ranks = []
    for index in data.index:
        if index in ranks:
            sequence_index = ranks[index]
        else:
            sequence_index = -1
        sequences_ranks.append(sequence_index)
    data["ND Ranks"] = sequences_ranks

    # Store data frame
    if output_file:
        data.to_csv(output_file)
    data = data.astype(
        {"ND Ranks": int}
    )  # Recover column as integer after saving (pandas bug?)

    return data


def _assignRank(arguments):
    """
    Function to assign ranks to dataframe called by
    """
    data, objectives, rank_count, max_rank, min_sequences, ranks = arguments

    filtered_data = data[~data.index.isin(ranks)]
    assigned = {}
    while rank_count <= max_rank or len(ranks) < min_sequences:
        for index, value in filtered_data.iterrows():
            filtered = filtered_data
            for o in objectives:
                filtered = filtered[filtered[o] < value[o]]
            if filtered.shape[0] == 0:
                assigned[index] = rank_count
        filtered_data = filtered_data[~filtered_data.index.isin(assigned)]
        rank_count += 1

    return assigned


def downloadFile(host, file_path, destination):
    """
    Retrieves a file from an HPC cluster.
    """
    print("Downloading file %s from %s" % (file_path, host))
    print("scp -r " + host + ":" + file_path + " " + destination)
    os.system("scp -r " + host + ":" + file_path + " " + destination)


def _copyScriptFile(
    output_folder, script_name, no_py=False, subfolder=None, hidden=True
):
    """
    Copy a script file from the multistate_design package.

    Parameters
    ==========

    """
    # Get script
    path = "multistate_design/scripts"
    if subfolder != None:
        path = path + "/" + subfolder

    script_file = open_packaged_script(path.replace("/", "."), script_name)
    script_file = io.TextIOWrapper(script_file)

    # Write control script to output folder
    if no_py == True:
        script_name = script_name.replace(".py", "")

    if hidden:
        output_path = output_folder + "/._" + script_name
    else:
        output_path = output_folder + "/" + script_name

    with open(output_path, "w") as sof:
        for l in script_file:
            sof.write(l)
