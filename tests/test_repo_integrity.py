"""Static checks for source integrity, package metadata and repository contents."""
import hashlib
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(ROOT, "tests", "baseline", "frozen_core_sha256.txt")


def read_baseline():
    out = {}
    with open(BASELINE) as fh:
        for line in fh:
            line = line.strip()
            if line:
                digest, path = line.split(None, 1)
                out[path.strip()] = digest
    return out


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


# --- Source integrity -----------------------------------------------------------

def test_baseline_covers_the_whole_package():
    baseline = read_baseline()
    assert len(baseline) == 28, "the frozen reference has 28 files under multistate_design/"
    added, _ = read_active_registry()
    present = set()
    for dirpath, _dirs, files in os.walk(os.path.join(ROOT, "multistate_design")):
        for f in files:
            if f.endswith(".py"):
                present.add(os.path.relpath(os.path.join(dirpath, f), ROOT))
    expected = set(baseline) | set(added)
    assert present == expected, (
        f"package files differ from the frozen list plus the registered additions:\n"
        f"  unregistered: {sorted(present - expected)}\n"
        f"  missing:      {sorted(expected - present)}")


ALLOWED_DELTA = os.path.join(ROOT, "tests", "baseline", "replacement_core_sha256.txt")
ACTIVE_REGISTRY = os.path.join(ROOT, "tests", "baseline", "repair_active_registry.txt")


def read_active_registry():
    """Read the registered additions and current replacement digests for package files.

    The original reference manifest is immutable. The active registry supplements
    it and the earlier replacement-digest register; unregistered paths or digest
    mismatches fail the integrity checks.
    """
    added, changed = {}, {}
    if not os.path.exists(ACTIVE_REGISTRY):
        return added, changed
    with open(ACTIVE_REGISTRY) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            kind, digest, path = line.split(None, 2)
            target = added if kind == "ADDED" else changed
            assert kind in ("ADDED", "CHANGED"), f"unknown registry kind {kind!r}"
            target[path.strip()] = digest
    return added, changed


def read_allowed_delta():
    """Read the earlier replacement digests relative to the reference manifest."""
    out = {}
    with open(ALLOWED_DELTA) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                digest, path = line.split(None, 1)
                out[path.strip()] = digest
    return out


def test_only_the_authorised_core_files_differ_from_the_frozen_sha():
    """Compare each package file against its reference or recorded replacement digest."""
    frozen = read_baseline()
    allowed = read_allowed_delta()
    assert set(allowed) <= set(frozen), \
        f"allowed-delta names files not in the package: {sorted(set(allowed) - set(frozen))}"

    added, changed = read_active_registry()
    assert set(changed) <= set(frozen), \
        f"registry changes name files not in the package: {sorted(set(changed) - set(frozen))}"
    assert not (set(added) & set(frozen)), \
        f"registry lists an existing file as added: {sorted(set(added) & set(frozen))}"
    # An active registry entry takes precedence over an earlier replacement digest.
    allowed = dict(allowed)
    allowed.update(changed)

    unexpected, wrong_authorised = [], []
    for path, frozen_digest in sorted(frozen.items()):
        actual = sha256_of(os.path.join(ROOT, path))
        if path in allowed:
            if actual != allowed[path]:
                wrong_authorised.append(
                    f"{path}: expected {allowed[path][:16]}..., got {actual[:16]}...")
        elif actual != frozen_digest:
            unexpected.append(path)

    assert unexpected == [], (
        "unregistered changes to package files: "
        f"{unexpected}")
    for path, digest in sorted(added.items()):
        full = os.path.join(ROOT, path)
        assert os.path.exists(full), f"registered addition is missing: {path}"
        actual = sha256_of(full)
        if actual != digest:
            wrong_authorised.append(
                f"{path}: expected {digest[:16]}..., got {actual[:16]}...")

    assert unexpected == [], (
        "unregistered changes to package files: "
        f"{unexpected}")
    assert wrong_authorised == [], (
        "an authorised core file does not match its recorded hash, so it carries an "
        f"unreviewed edit: {wrong_authorised}")


def test_the_reference_replacement_register_contains_the_expected_paths():
    """Guards the allowlist itself against quietly growing."""
    assert sorted(read_allowed_delta()) == [
        "multistate_design/_analysis.py",
        "multistate_design/_genetic_code.py",
        "multistate_design/_msd.py",
        "multistate_design/_sequence.py",
        "multistate_design/_state.py",
        "multistate_design/_xml_protocols.py",
    ]


def test_the_active_registry_contains_the_expected_paths():
    """Check that the active registry contains exactly the expected paths."""
    added, changed = read_active_registry()
    assert sorted(added) == [
        "multistate_design/_launcher.py",
        "multistate_design/_resources.py",
        "multistate_design/_scorefiles.py",
    ]
    assert sorted(changed) == [
        "multistate_design/__init__.py",
        "multistate_design/_analysis.py",
        "multistate_design/_genetic_code.py",
        "multistate_design/_objectives.py",
        "multistate_design/analyse_rosetta.py",
    ]


def test_legacy_behaviour_is_retained_in_the_source():
    """Preserve the fixed KT=1.2 bias calculation in the selection procedure."""
    src = open(os.path.join(ROOT, "multistate_design", "_genetic_code.py"),
               encoding="utf-8").read()
    assert "self.assingBoltzmannBias(rank_data, ('total_score', 1))" in src, \
        "the boltzmann bias call changed; the fixed KT=1.2 selection bias must be retained"
    assert "def assingBoltzmannBias(self, data, objective, KT=1.2):" in src, \
        "the bias signature changed; the legacy default KT must stay 1.2"


def test_historical_example_script_is_preserved():
    """Preserve the historical study-associated driver as a source reference."""
    original = os.path.join(ROOT, "multistate_design", "scripts", "runMSD_example.py")
    assert os.path.exists(original)
    assert sha256_of(original) == read_baseline()["multistate_design/scripts/runMSD_example.py"]


# --- Release metadata and integrity ----------------------------------------------------------

def test_licence_file_is_the_unmodified_gpl3_text():
    lic = os.path.join(ROOT, "LICENSE")
    text = open(lic, encoding="utf-8").read()
    assert "GNU GENERAL PUBLIC LICENSE" in text
    assert "Version 3, 29 June 2007" in text
    assert len(text.splitlines()) == 674, "the GPL-3.0 text must be preserved verbatim"


def test_setup_metadata_does_not_declare_a_licence_it_does_not_ship():
    """The declared licence must be GPL-3.0-only, with nothing contradicting it.

    The repository ships the full GPL v3 text and carries no per-file licence notice,
    so setup.py, CITATION.cff and README.md are the only statements of the licence.
    The defect this guards is metadata naming a licence that is absent from, or
    contradicted by, the shipped LICENSE text; the MIT classifier that once sat beside
    a GPL LICENSE file is the concrete case, and it must stay gone.
    """
    setup = open(os.path.join(ROOT, "setup.py"), encoding="utf-8").read()
    citation = open(os.path.join(ROOT, "CITATION.cff"), encoding="utf-8").read()
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    licence_text = open(os.path.join(ROOT, "LICENSE"), encoding="utf-8").read()

    # Check the declared metadata, not the prose: setup.py may explain in a comment why
    # a classifier was removed, and that explanation must not trip this test.
    code_lines = [ln.split("#", 1)[0] for ln in setup.splitlines()]
    declared = [ln for ln in code_lines if "OSI Approved" in ln or "license=" in ln]
    for other in ("MIT", "BSD", "Apache", "MPL", "LGPL"):
        hits = [ln.strip() for ln in declared if other in ln]
        assert hits == [], \
            f"setup.py declares {other} alongside a GPL LICENSE: {hits}"

    m = re.search(r'license\s*=\s*["\']([^"\']*)["\']', setup)
    assert m and m.group(1) == "GPL-3.0-only", \
        f"setup.py must declare GPL-3.0-only, found {m.group(1) if m else None!r}"
    assert "License :: OSI Approved :: GNU General Public License v3 (GPLv3)" in setup

    c = re.search(r'^license:\s*(\S+)\s*$', citation, re.MULTILINE)
    assert c and c.group(1) == "GPL-3.0-only", \
        f"CITATION.cff must declare GPL-3.0-only, found {c.group(1) if c else None!r}"

    assert "GPL-3.0-only" in readme, "README.md does not state the licence identifier"
    assert "GNU GENERAL PUBLIC LICENSE" in licence_text.upper(), \
        "the shipped LICENSE is not the GPL the metadata declares"
    assert "Version 3" in licence_text


def test_setup_declares_its_real_dependencies():
    """install_requires must list what the package actually imports at import time."""
    setup = open(os.path.join(ROOT, "setup.py"), encoding="utf-8").read()
    for dep in ("numpy", "pandas", "scipy", "biopython"):
        assert dep in setup, f"{dep} is imported by the package but not declared"


def test_setuptools_is_no_longer_a_runtime_dependency():
    """Packaged scripts use importlib.resources rather than pkg_resources.

    The installed package does not require setuptools at runtime. Check that the
    former runtime dependency has not been reintroduced and that package modules
    do not import pkg_resources.
    """
    setup = open(os.path.join(ROOT, "setup.py"), encoding="utf-8").read()
    # setup.py imports setuptools to build; what must be gone is the RUNTIME
    # requirement, so look inside install_requires only.
    requires = re.search(r"install_requires\s*=\s*\[(.*?)\]", setup, re.S)
    assert requires, "install_requires not found in setup.py"
    assert "setuptools" not in requires.group(1), \
        "setuptools is no longer needed at runtime; the cap must not return"
    offenders = []
    for dirpath, _dirs, files in os.walk(os.path.join(ROOT, "multistate_design")):
        for f in files:
            if not f.endswith(".py"):
                continue
            full = os.path.join(dirpath, f)
            body = open(full, encoding="utf-8").read()
            rel = os.path.relpath(full, ROOT)
            if rel == "multistate_design/_resources.py":
                continue  # names it only in the docstring that explains the move
            if "pkg_resources" in body:
                offenders.append(rel)
    assert offenders == [], \
        f"these modules still use pkg_resources, so the cap would be needed: {offenders}"


def test_setup_records_the_repository_url():
    setup = open(os.path.join(ROOT, "setup.py"), encoding="utf-8").read()
    m = re.search(r'url\s*=\s*["\']([^"\']*)["\']', setup)
    assert m and m.group(1).strip(), "the repository URL is still empty"
    assert "github.com/Martin-Floor/multistate-design" in m.group(1)


def test_no_private_filesystem_paths_in_new_release_material():
    """Documentation, examples and tests must not carry machine-specific paths."""
    offenders = []
    for rel in ("README.md", "setup.py", "CITATION.cff", "docs", "examples", "tests"):
        target = os.path.join(ROOT, rel)
        paths = ([target] if os.path.isfile(target)
                 else [os.path.join(d, f) for d, _, fs in os.walk(target) for f in fs]
                 if os.path.isdir(target) else [])
        for p in paths:
            if os.path.basename(p).startswith(".") or p.endswith((".pdb", ".png")):
                continue
            # this file and the audit script necessarily contain the patterns they scan for
            if os.path.basename(p) in ("test_repo_integrity.py",):
                continue
            try:
                text = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, FileNotFoundError):
                continue
            for pat in ("/home/", "/gpfs/", "/scratch/", "C:\\\\"):
                if pat in text:
                    offenders.append(f"{os.path.relpath(p, ROOT)}: {pat}")
    assert offenders == [], f"machine-specific paths found: {offenders}"


def test_no_credential_like_material_in_the_tracked_tree():
    """A coarse guard against the obvious shapes. The full audit is a separate report."""
    patterns = [
        re.compile(r"ghp_[A-Za-z0-9]{36}"),
        re.compile(r"github_pat_[A-Za-z0-9_]{50,}"),
        re.compile(r"AKIA[0-9A-Z]{16}"),
        re.compile(r"-----BEGIN (RSA |OPENSSH |EC )?PRIVATE KEY-----"),
        re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key|token)\s*[:=]\s*"
                   r"['\"][^'\"\s]{8,}['\"]"),
    ]
    hits = []
    for dirpath, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "build", "dist")]
        for f in files:
            p = os.path.join(dirpath, f)
            if f == "LICENSE" or f.endswith((".pyc", ".pdb")):
                continue
            try:
                text = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
                continue
            for pat in patterns:
                if pat.search(text):
                    hits.append(os.path.relpath(p, ROOT))
                    break
    assert hits == [], f"credential-shaped strings found in: {sorted(set(hits))}"


def test_tests_are_included_in_the_distribution_rules():
    """Ensure the test suite and its fixtures are not excluded by .gitignore."""
    gi = open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read().splitlines()
    bad = [ln for ln in gi if ln.strip() in ("tests", "/tests", "tests/", "/tests/")]
    assert bad == [], f".gitignore would exclude the test suite: {bad}"
