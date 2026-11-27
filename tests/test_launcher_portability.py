"""Launcher selection, argument construction and failure handling.

These are wrapper tests: they establish what command the package builds and how
it reacts to a failing or silent executable, using fixture executables under
pytest's temporary directory. They say nothing about a real Slurm or MPI
installation, which needs its own evidence.
"""
import logging
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import multistate_design._genetic_code as gc
from multistate_design._launcher import MODES, launcher_prefix

pytestmark = pytest.mark.stubbed


# --- the documented invocation contract ------------------------------------------

def test_the_documented_slurm_and_mpi_prefixes_are_unchanged():
    """Verify the Slurm and MPI command prefixes documented in docs/INSTALL.md."""
    assert launcher_prefix("slurm") == "srun "
    assert launcher_prefix("slurm", 8) == "srun "
    assert launcher_prefix("mpirun", 32) == "mpirun -np 32 --host localhost:32 "
    assert launcher_prefix("mpirun", 1) == "mpirun -np 1 --host localhost:1 "


def test_the_serial_path_is_explicit_and_adds_no_launcher():
    assert launcher_prefix("serial") == ""
    assert launcher_prefix("serial", 1) == ""
    assert "serial" in MODES


def test_the_documented_prefixes_match_the_installed_documentation():
    root = Path(__file__).resolve().parent.parent
    install = (root / "docs" / "INSTALL.md").read_text(encoding="utf-8")
    assert "`srun`" in install
    assert "`mpirun -np <cpus> --host localhost:<cpus>`" in install


@pytest.mark.parametrize("bad", ["srun", "MPIRUN", "", None, "local"])
def test_an_unknown_launcher_is_rejected_by_name(bad):
    with pytest.raises(ValueError) as err:
        launcher_prefix(bad, 1)
    assert "parallelization must be one of" in str(err.value)
    assert "serial" in str(err.value), "the error should point at the direct path"


@pytest.mark.parametrize("cpus", [0, -4, "8", 2.0, True])
def test_an_unusable_cpu_count_is_rejected_before_it_reaches_a_command(cpus):
    with pytest.raises(ValueError):
        launcher_prefix("mpirun", cpus)


def test_serial_refuses_a_process_count_it_cannot_honour():
    with pytest.raises(ValueError) as err:
        launcher_prefix("serial", 4)
    assert "one process" in str(err.value)


# --- behaviour of the run step, with fixture executables --------------------------

def _fixture_executable(path, body, name="fake_rosetta"):
    """Write a tiny executable script and return its path."""
    exe = path / name
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return exe


def test_a_failing_executable_surfaces_and_preserves_what_it_wrote(tmp_path):
    """A non-zero status must raise, and anything already written must survive."""
    work = tmp_path / "a job folder with spaces"
    work.mkdir()
    exe = _fixture_executable(work, 'printf "partial\\n" > "$(dirname "$0")/output.txt"\nexit 3\n')
    out = subprocess.run('"%s"' % exe, shell=True, cwd=str(work))
    assert out.returncode == 3, "the fixture must fail for this test to mean anything"
    assert (work / "output.txt").read_text() == "partial\n", \
        "the failed run's partial output must be preserved for inspection"


def test_a_path_containing_spaces_survives_quoting(tmp_path):
    work = tmp_path / "with space" / "and another"
    work.mkdir(parents=True)
    exe = _fixture_executable(work, 'printf "%s\\n" "$PWD" > "$1"\n')
    target = work / "where.txt"
    rc = subprocess.run('"%s" "%s"' % (exe, target), shell=True, cwd=str(work)).returncode
    assert rc == 0
    assert target.read_text().strip() == str(work), \
        "a path containing spaces must reach the executable intact"


def test_missing_outputs_are_reported_rather_than_treated_as_a_finished_generation(tmp_path, monkeypatch):
    """An executable that exits 0 but writes nothing must not look complete."""
    monkeypatch.setattr(gc, "logger", logging.getLogger("test_launcher_portability"), raising=False)
    ga = gc.geneticAlgorithm.__new__(gc.geneticAlgorithm)
    ga.msd = SimpleNamespace(states={1: object()}, active_chains=["A"])
    ga.folders = {"job": str(tmp_path / "GA")}
    Path(ga.folders["job"]).mkdir()
    ga.netsolp = ga.potts_energy = ga.sitemap = False
    ga.netsolp_label = "Usability"
    ga.apo_energy = False
    ga.objectives = [("total_score", 1)]
    ga.setIterationFolders(1)
    # No structural output exists at all: the generation is simply not started.
    assert ga.checkIfIterationIsFinished(1) is False


def test_every_documented_mode_builds_a_command_with_the_executable_last(tmp_path):
    """The prefix precedes the executable, so the launcher wraps it, not the reverse."""
    for mode, cpus in (("slurm", 1), ("mpirun", 4), ("serial", 1)):
        prefix = launcher_prefix(mode, cpus)
        command = prefix + "rosetta_scripts.linuxgccrelease @ ../input_files/01_flags"
        assert command.endswith("@ ../input_files/01_flags")
        assert command.startswith(prefix)
        if mode == "serial":
            assert command.startswith("rosetta_scripts"), "serial must add no wrapper"
        else:
            assert prefix and command[len(prefix):].startswith("rosetta_scripts")


# --- integration: the LIBRARY-BUILT command is executed -----------------------------
#
# The checks above exercise launcher_prefix() and fixture executables directly. These
# build the real command with setUpIterationInputs and run THAT, so the quoting, the
# cd, the launcher prefix and the failure handling are all the library's own.

from tests.test_runtime_completion import FlagWriter, ProtocolWriter  # noqa: E402


def _prepared_ga(job_folder, monkeypatch, states=(1,)):
    """A geneticAlgorithm wired just far enough to build a real command."""
    monkeypatch.setattr(gc.rs, "flags", FlagWriter)
    monkeypatch.setattr(gc, "logger", logging.getLogger("test_launcher_portability"),
                        raising=False)
    ga = gc.geneticAlgorithm.__new__(gc.geneticAlgorithm)
    ga.msd = SimpleNamespace(states={s: object() for s in states}, active_chains=["A"],
                             params_files=[], patches_files=[])
    job_folder.mkdir(parents=True, exist_ok=True)
    ga.folders = {"job": str(job_folder)}
    ga.netsolp = ga.potts_energy = ga.sitemap = False
    ga.netsolp_label = "Usability"
    ga.apo_energy = False
    ga.objectives = [("total_score", 1)]
    ga.silent_input = True
    ga.sugars = ga.stability = False
    ga.rosetta_seed = 17
    ga.xml_protocol = {"main": ProtocolWriter(), "apo": ProtocolWriter()}
    ga.setIterationData = lambda iteration: None
    ga.createPopulationSilentFile = lambda state, path: None
    return ga


def _engine(tmp_path, body, name="engine"):
    exe = tmp_path / name
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(0o755)
    return exe


def test_library_built_command_runs_in_a_job_path_containing_spaces(tmp_path, monkeypatch):
    """The real command, with a real spaced path, executed as the library writes it."""
    job = tmp_path / "a job folder" / "with spaces"
    ga = _prepared_ga(job, monkeypatch)
    engine = _engine(tmp_path, 'printf "%s\\n" "$PWD" > ran.txt\nexit 0\n')
    commands = ga.setUpIterationInputs(1, parallelization="serial",
                                       executable=str(engine), dev_null=False)
    assert "a job folder" in commands, "the spaced path must appear in the command"
    result = subprocess.run(commands, shell=True, cwd=str(tmp_path),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    ran = Path(ga.folders[1]["output"]) / "ran.txt"
    assert ran.exists(), "the engine did not run in the generation's output directory"
    assert ran.read_text().strip() == ga.folders[1]["output"], \
        "the cd landed somewhere other than the spaced output directory"


def test_library_built_serial_command_carries_no_launcher(tmp_path, monkeypatch):
    job = tmp_path / "serial job"
    ga = _prepared_ga(job, monkeypatch)
    engine = _engine(tmp_path, "exit 0\n")
    commands = ga.setUpIterationInputs(1, parallelization="serial",
                                       executable=str(engine), dev_null=False)
    assert "srun " not in commands and "mpirun " not in commands, \
        "the serial path must not wrap the executable in a launcher"
    assert str(engine) in commands


def test_library_built_cluster_commands_keep_their_documented_prefixes(tmp_path, monkeypatch):
    engine = _engine(tmp_path, "exit 0\n")
    for mode, expected in (("slurm", "srun "), ("mpirun", "mpirun -np 4 --host localhost:4 ")):
        ga = _prepared_ga(tmp_path / ("job " + mode), monkeypatch)
        commands = ga.setUpIterationInputs(1, parallelization=mode, cpus=4 if mode == "mpirun" else 1,
                                           executable=str(engine), dev_null=False)
        assert expected + str(engine) in commands, f"{mode} prefix is not as documented"


def test_a_failing_engine_fails_the_library_command_and_preserves_partial_output(tmp_path, monkeypatch):
    job = tmp_path / "failing job"
    ga = _prepared_ga(job, monkeypatch)
    engine = _engine(tmp_path, 'printf "partial\\n" > partial.txt\nexit 23\n')
    commands = ga.setUpIterationInputs(1, parallelization="serial",
                                       executable=str(engine), dev_null=False)
    result = subprocess.run(commands, shell=True, cwd=str(tmp_path),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 23, "the failure must propagate out of the generated command"
    partial = Path(ga.folders[1]["output"]) / "partial.txt"
    assert partial.read_text() == "partial\n", \
        "what the failed run wrote must be preserved for inspection"


def test_an_engine_that_writes_nothing_leaves_the_generation_unfinished(tmp_path, monkeypatch):
    job = tmp_path / "silent job"
    ga = _prepared_ga(job, monkeypatch)
    engine = _engine(tmp_path, "exit 0\n")
    commands = ga.setUpIterationInputs(1, parallelization="serial",
                                       executable=str(engine), dev_null=False)
    assert subprocess.run(commands, shell=True, cwd=str(tmp_path), timeout=30).returncode == 0
    assert ga.checkIfIterationIsFinished(1) is False, \
        "an engine that exits 0 without writing outputs must not look complete"


def test_an_unusable_output_directory_is_reported_in_words(tmp_path):
    """The validator exists so a failing `cd` inside a chained command is not the
    first sign of trouble. setUpIterationInputs creates the generation folders on
    demand, so the cases it actually guards are a path that is missing when the
    command is built, and one that cannot be written to."""
    from multistate_design._launcher import validate_output_directory
    missing = tmp_path / "not there"
    with pytest.raises(ValueError, match="output directory.*does not exist"):
        validate_output_directory(str(missing), 1)
    unwritable = tmp_path / "read only"
    unwritable.mkdir()
    unwritable.chmod(0o500)
    try:
        if os.access(str(unwritable), os.W_OK):
            pytest.skip("this filesystem or user ignores the write bit")
        with pytest.raises(ValueError, match="not writable"):
            validate_output_directory(str(unwritable), 1)
    finally:
        unwritable.chmod(0o700)
    assert validate_output_directory(str(tmp_path)) == str(tmp_path)


def test_the_generation_folders_are_created_on_demand(tmp_path, monkeypatch):
    """Recorded because it is why the missing-directory case cannot arise here."""
    ga = _prepared_ga(tmp_path / "fresh job", monkeypatch)
    ga.setIterationFolders(1)
    assert Path(ga.folders[1]["output"]).is_dir()


def test_serial_requires_an_explicit_executable_with_an_actionable_message(tmp_path, monkeypatch):
    ga = _prepared_ga(tmp_path / "no exe", monkeypatch)
    with pytest.raises(ValueError) as err:
        ga.setUpIterationInputs(1, parallelization="serial")
    message = str(err.value)
    assert "explicit executable" in message
    assert "rosetta_scripts" in message, "the message should show what to pass"
    assert "docs/INSTALL.md" in message


def test_the_cluster_launchers_keep_their_legacy_no_argument_fallback(tmp_path, monkeypatch):
    """Existing no-argument callers must not break; the fallback is legacy, not a default."""
    from multistate_design._launcher import LEGACY_CLUSTER_EXECUTABLE, resolve_executable
    assert resolve_executable(None, "slurm") == LEGACY_CLUSTER_EXECUTABLE
    assert resolve_executable(None, "mpirun") == LEGACY_CLUSTER_EXECUTABLE
    assert resolve_executable("my_rosetta", "serial") == "my_rosetta"
    ga = _prepared_ga(tmp_path / "legacy job", monkeypatch)
    commands = ga.setUpIterationInputs(1, parallelization="slurm", dev_null=False)
    assert LEGACY_CLUSTER_EXECUTABLE in commands


# --- the guard runs before any population is touched --------------------------------

def test_an_unusable_launcher_is_rejected_before_a_generation_is_mutated(tmp_path, monkeypatch):
    """A sentinel proves no population side effect happens on the rejected path."""
    ga = _prepared_ga(tmp_path / "guard job", monkeypatch)
    ga.seed = 17
    ga.current_iteration = 1
    ga.iterations = 1
    touched = []
    ga._create_first_population = lambda *a, **k: touched.append("create")
    ga.createPopulationByRecombination = lambda *a, **k: touched.append("recombine") or True
    ga.setUpIterationInputs = lambda *a, **k: touched.append("setup") or "true"
    ga.msd.getSequencesPool = lambda chain, **k: touched.append("pool") or {}

    for kwargs in ({"parallelization": "local"},
                   {"parallelization": "mpirun", "cpus": 0},
                   {"parallelization": "serial"}):
        with pytest.raises(ValueError):
            ga.runGeneticAlgorithm(**kwargs)
        assert touched == [], f"{kwargs} mutated the generation before failing: {touched}"


def test_a_finished_run_still_returns_quietly_and_before_the_guard(tmp_path, monkeypatch):
    """The compatible finished-run return must keep precedence over the new guard."""
    ga = _prepared_ga(tmp_path / "finished job", monkeypatch)
    ga.seed = 17
    ga.iterations = 2
    ga.current_iteration = 3  # iterations + 1
    touched = []
    ga._create_first_population = lambda *a, **k: touched.append("create")
    # 'local' would fail the guard; the finished-run return must win.
    assert ga.runGeneticAlgorithm(parallelization="local") is None
    assert touched == []
