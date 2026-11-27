"""Launcher selection and argument validation for structural calculations.

The supported modes construct these command prefixes:

    slurm   -> "srun "
    mpirun  -> "mpirun -np <cpus> --host localhost:<cpus> "
    serial  -> "" (run the executable directly)

See docs/INSTALL.md for the execution settings. This module validates arguments
and builds command strings without importing or invoking the structural engine.
"""

import os
import shlex

#: Accepted launcher modes, in the order they are documented.
MODES = ("slurm", "mpirun", "serial")


def quote_path(path):
    """Quote a library-owned path for the generated shell command.

    The generated command is run through a shell, so a job folder containing a
    space used to split into two words and the command failed, or worse, acted
    on the wrong directory. Only paths the library itself builds go through
    here; a user-supplied executable is left alone, because it is legitimately a
    multi-word command such as "singularity exec image.sif rosetta_scripts".
    """
    return shlex.quote(str(path))


def validate_output_directory(path, iteration=None):
    """Check that a generation's output directory exists and is usable.

    Raises before any command is generated, rather than letting the shell's cd
    fail inside a chained command where the cause is hard to read.
    """
    where = "" if iteration is None else " for iteration %s" % (iteration,)
    if not os.path.isdir(path):
        raise ValueError(
            "the output directory%s does not exist: %s. Create the job folder's "
            "parent directory first, and use a relative job directory as the "
            "documentation describes." % (where, path))
    if not os.access(path, os.W_OK | os.X_OK):
        raise ValueError(
            "the output directory%s is not writable: %s" % (where, path))
    return path


def launcher_prefix(parallelization, cpus=1):
    """Return the command prefix for a launcher mode, including its trailing space.

    parallelization is one of MODES. cpus is the process count the launcher is
    asked for; it is only used by mpirun, and must be a positive integer for
    every mode so that an unusable value is rejected where it is supplied
    rather than inside a generated shell line.
    """
    if parallelization not in MODES:
        raise ValueError(
            "parallelization must be one of %s; got %r. Use 'serial' to run the "
            "executable directly with no launcher."
            % (", ".join(repr(m) for m in MODES), parallelization))

    if isinstance(cpus, bool) or not isinstance(cpus, int):
        raise ValueError("cpus must be an integer, got %r" % (cpus,))
    if cpus < 1:
        raise ValueError("cpus must be at least 1, got %r" % (cpus,))
    if parallelization == "serial" and cpus != 1:
        raise ValueError(
            "the serial launcher runs one process; got cpus=%r. Use 'mpirun' or "
            "'slurm' to distribute the calculation." % (cpus,))

    if parallelization == "slurm":
        return "srun "
    if parallelization == "mpirun":
        return "mpirun -np %s --host localhost:%s " % (cpus, cpus)
    return ""


#: The historic MareNostrum cluster command. It was the hard-coded default of
#: runGeneticAlgorithm and setUpIterationInputs, which meant a caller who gave no
#: executable silently ran a BSC-specific container command. It is kept ONLY as a
#: legacy fallback for the cluster launchers, so existing no-argument callers keep
#: working, and is documented as an example in docs/INSTALL.md. The portable serial
#: path does not inherit it.
LEGACY_CLUSTER_EXECUTABLE = (
    "bsc_singularity exec rosetta-v3.14.sif rosetta_scripts.mpi.linuxgccrelease")


def resolve_executable(executable, parallelization):
    """Return the Rosetta command to run, or explain why one is required.

    An explicit executable is always used as given. When none is supplied the
    cluster launchers fall back to the historic command, narrowly, so that
    existing callers are not broken by this change; the serial path refuses,
    because inheriting a MareNostrum container command on an arbitrary host
    would fail in a way that is hard to read.
    """
    if executable is not None:
        if not isinstance(executable, str) or not executable.strip():
            raise ValueError("executable must be a non-empty command string")
        return executable
    if parallelization == "serial":
        raise ValueError(
            "the serial launcher needs an explicit executable: there is no sensible "
            "default for running Rosetta directly on this host. Pass the Rosetta "
            "command, for example executable='rosetta_scripts.linuxgccrelease', or "
            "--executable on the example drivers. See docs/INSTALL.md.")
    return LEGACY_CLUSTER_EXECUTABLE
