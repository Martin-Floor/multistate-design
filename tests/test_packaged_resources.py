"""Packaged helper scripts are readable without pkg_resources, under current setuptools.

Packaged scripts are accessed through importlib.resources. Two independent call
sites copy a packaged helper: multistate_design._analysis._copyScriptFile and
multistate_design._objectives._copyScriptFile. Both are exercised here, and both
must reproduce the packaged script byte for byte.

Nothing here executes a helper: the copy path opens it for reading only, so
SiteMap and its dependencies are never required. The PyRosetta import stand-in
from conftest is used only because _analysis and _objectives import the engine
modules at module level; it plays no part in the copy itself.
"""
import hashlib
import importlib
import os
import sys

import pytest

pytestmark = pytest.mark.stubbed

HELPER = "prepareForSiteMap.py"
PACKAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "multistate_design")


def packaged_bytes():
    with open(os.path.join(PACKAGE_DIR, "scripts", HELPER), "rb") as fh:
        return fh.read()


def test_setuptools_in_this_environment_is_current_and_may_lack_pkg_resources():
    """Record the setuptools actually in use, so the claim is about a real version."""
    import setuptools
    assert setuptools.__version__, "setuptools version is not reported"
    # Whether pkg_resources exists here is incidental now; the package must not need it.
    import ast
    import multistate_design._resources as resources
    tree = ast.parse(open(resources.__file__, encoding="utf-8").read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "pkg_resources" not in imported, \
        f"_resources imports pkg_resources: {sorted(imported)}"
    assert "importlib" in imported, f"_resources does not use importlib: {sorted(imported)}"


@pytest.mark.parametrize("module_name", ["multistate_design._analysis",
                                         "multistate_design._objectives"])
def test_both_copy_consumers_reproduce_the_helper_byte_for_byte(module_name, tmp_path):
    module = importlib.import_module(module_name)
    before = set(sys.modules)

    module._copyScriptFile(str(tmp_path), HELPER, hidden=False)

    written = tmp_path / HELPER
    assert written.exists(), f"{module_name} did not write {HELPER}"
    expected = packaged_bytes()
    actual = written.read_bytes()
    assert hashlib.sha256(actual).hexdigest() == hashlib.sha256(expected).hexdigest(), (
        f"{module_name} copy differs from the packaged script: "
        f"{len(actual)} bytes written, {len(expected)} packaged")
    assert actual == expected

    # The helper is read, never imported or run.
    new_modules = set(sys.modules) - before
    assert not [m for m in new_modules if "prepareForSiteMap" in m], (
        f"{module_name} imported the helper instead of reading it: {sorted(new_modules)}")


def test_the_hidden_default_and_no_py_naming_are_unchanged(tmp_path):
    """The copy path's output naming is behaviour, not packaging, and must not drift."""
    from multistate_design._objectives import _copyScriptFile
    _copyScriptFile(str(tmp_path), HELPER)
    assert (tmp_path / ("._" + HELPER)).exists(), "the hidden default name changed"
    _copyScriptFile(str(tmp_path), HELPER, no_py=True, hidden=False)
    assert (tmp_path / HELPER.replace(".py", "")).exists(), "the no_py name changed"


def test_both_consumers_agree_with_each_other(tmp_path):
    """Two call sites, one packaged helper: their outputs must be identical."""
    from multistate_design._analysis import _copyScriptFile as copy_a
    from multistate_design._objectives import _copyScriptFile as copy_b
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    copy_a(str(a), HELPER, hidden=False)
    copy_b(str(b), HELPER, hidden=False)
    assert (a / HELPER).read_bytes() == (b / HELPER).read_bytes()
