"""Fixtures for the automated software tests.

When PyRosetta is unavailable, a stand-in provides the import-time names required
by the package. When setuptools does not provide pkg_resources, a test shim supplies
the required interfaces. Tests marked stubbed exercise the package's Python logic;
engine-marked tests require a genuine licensed runtime. The structural calculation
is run separately using the command in examples/README.md. The automated tests do
not validate Rosetta execution or a fresh dependency installation.
"""
import sys
import types

import pytest


def _real_pyrosetta_available():
    """Check for a genuine PyRosetta module rather than an import placeholder."""
    mod = sys.modules.get("pyrosetta")
    if mod is not None:
        return getattr(mod, "_is_test_stub", False) is False and hasattr(mod, "version")
    try:
        import importlib
        real = importlib.import_module("pyrosetta")
        return not getattr(real, "_is_test_stub", False)
    except Exception:
        return False


def _install_pyrosetta_stub():
    """Minimal stand-in for the PyRosetta names the package imports at module level.

    Returns True when a stub was installed, False when a real PyRosetta is present and
    left alone.
    """
    if _real_pyrosetta_available():
        return False
    sys.modules.pop("pyrosetta", None)

    def _unavailable(*_a, **_k):
        raise RuntimeError(
            "PyRosetta is not installed; this is the test stub. Any test reaching this "
            "call is attempting real structural work and must be marked 'engine'.")

    pr = types.ModuleType("pyrosetta")
    pr._is_test_stub = True          # so this stub can never be mistaken for the engine
    for name in ("init", "pose_from_file", "Pose", "Vector1", "rosetta",
                 "get_fa_scorefxn", "create_score_function", "standard_packer_task",
                 "pose_from_sequence", "pose_from_pdb"):
        setattr(pr, name, _unavailable)
    pr.rosetta = types.SimpleNamespace()
    # `from pyrosetta import *` must not fail on a missing __all__
    pr.__all__ = [n for n in dir(pr) if not n.startswith("_")]
    sys.modules["pyrosetta"] = pr

    for sub in ("pyrosetta.rosetta", "pyrosetta.toolbox",
                "pyrosetta.rosetta.core", "pyrosetta.rosetta.protocols"):
        m = types.ModuleType(sub)
        m.__getattr__ = lambda _n: _unavailable  # type: ignore[attr-defined]
        sys.modules[sub] = m
    return True


def _install_pkg_resources_shim():
    """Provide the test-only interfaces needed when pkg_resources is absent (setuptools 82 and later)."""
    try:
        import pkg_resources  # noqa: F401
        return False
    except Exception:
        pass
    m = types.ModuleType("pkg_resources")

    class Requirement:
        @staticmethod
        def parse(spec):
            return spec

    def resource_stream(*_a, **_k):
        raise RuntimeError("pkg_resources shim: no packaged resource available in tests")

    def resource_listdir(*_a, **_k):
        return []

    m.Requirement = Requirement
    m.resource_stream = resource_stream
    m.resource_listdir = resource_listdir
    sys.modules["pkg_resources"] = m
    return True


STUBBED_PYROSETTA = _install_pyrosetta_stub()
SHIMMED_PKG_RESOURCES = _install_pkg_resources_shim()


def pytest_report_header(config):
    return [
        f"multistate_design tests: pyrosetta stubbed={STUBBED_PYROSETTA}, "
        f"pkg_resources shimmed={SHIMMED_PKG_RESOURCES}",
        "stubbed tests exercise real package code with the structural engine replaced; "
        "they are not end-to-end evidence",
    ]


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "stubbed: real package code, licensed engine replaced by a stub")
    config.addinivalue_line(
        "markers", "engine: needs a real licensed PyRosetta/Rosetta runtime")
    config.addinivalue_line(
        "markers", "legacy: pins behaviour that is deliberately retained, such as "
                   "the fixed Boltzmann KT")


def pyrosetta_is_real():
    """Whether a genuine licensed PyRosetta is in use, not merely some module."""
    return _real_pyrosetta_available()


requires_engine = pytest.mark.skipif(
    STUBBED_PYROSETTA, reason="no licensed PyRosetta runtime available")
