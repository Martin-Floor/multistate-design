"""Launcher argument and export-boundary regressions; no engine calls."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "examples" / "fixtures" / "ala6.pdb"


@pytest.mark.parametrize("driver", ["run_minimal_design.py", "run_study_style_design.py"])
@pytest.mark.parametrize("cpus, executable, valid", [(1, "rosetta_scripts", True), (2, "rosetta_scripts", False), (1, "", False), (1, "   ", False)])
def test_serial_cli_preflight_matches_library(driver, cpus, executable, valid, tmp_path):
    args = [sys.executable, str(ROOT / "examples" / driver), "--dry-run",
            "--parallelization", "serial", "--cpus", str(cpus),
            "--executable", executable, "--seed", "1234", "--rosetta-seed", "5678"]
    if driver == "run_study_style_design.py":
        args += ["--positive-state", str(FIXTURE), "--negative-state", str(FIXTURE),
                 "--job-folder", str(tmp_path / "job"), "--protocol", "relax-around-residues",
                 "--target-residues", "3,5", "--no-apo-energy"]
    result = subprocess.run(args, cwd=str(tmp_path), capture_output=True, text=True, timeout=30)
    assert (result.returncode == 0) == valid, (result.stdout, result.stderr)
    if valid:
        assert "dry run: inputs validated" in result.stdout
    else:
        assert "dry run: inputs validated" not in result.stdout
        assert ("--cpus 1" if cpus != 1 else "non-empty command") in result.stdout + result.stderr


def test_executable_validation():
    from multistate_design._launcher import resolve_executable, LEGACY_CLUSTER_EXECUTABLE
    for mode in ("serial", "slurm", "mpirun"):
        for bad in ("", "  ", 1):
            with pytest.raises(ValueError, match="non-empty command"):
                resolve_executable(bad, mode)
        assert resolve_executable("a command", mode) == "a command"
    assert resolve_executable(None, "slurm") == LEGACY_CLUSTER_EXECUTABLE
    assert resolve_executable(None, "mpirun") == LEGACY_CLUSTER_EXECUTABLE


def test_launcher_helpers_are_not_new_package_exports():
    import multistate_design as package
    forbidden = {"launcher_prefix", "quote_path", "resolve_executable", "validate_output_directory"}
    assert forbidden.isdisjoint(package.__all__)
    assert "readScoreFile" in package.__all__
