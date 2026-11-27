"""Regression tests for example arguments, input checks and launcher configuration.

The drivers are run as subprocesses in dry-run mode. Separate source-level checks
cover the package's launcher validation and execution command handling.
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MINIMAL = os.path.join(ROOT, "examples", "run_minimal_design.py")
STUDY = os.path.join(ROOT, "examples", "run_study_style_design.py")
FIXTURE = os.path.join(ROOT, "examples", "fixtures", "ala6.pdb")


def run(script, *args):
    """Run an example script from a working directory OUTSIDE the repository.

    Running from elsewhere is deliberate: it catches a script that only works because
    the current directory happens to be the checkout.
    """
    return subprocess.run([sys.executable, script, *args], capture_output=True,
                          text=True, timeout=120, cwd=os.path.dirname(ROOT))


# --- the fixture itself ------------------------------------------------------------

def test_fixture_exists_and_is_small_and_synthetic():
    assert os.path.isfile(FIXTURE)
    text = open(FIXTURE).read()
    assert os.path.getsize(FIXTURE) < 8192, "the fixture must stay small"
    assert "SYNTHETIC FIXTURE" in text, "the fixture must say what it is"
    # 6 residues x (N, CA, C, O, CB) + a terminal OXT. The backbone O is required:
    # without it Rosetta's pose_from_file cannot rebuild the backbone.
    assert text.count("\nATOM  ") == 31
    assert text.count(" O   ALA") == 6, "every residue needs a carbonyl oxygen"
    assert " OXT ALA" in text, "the C-terminus needs its terminal oxygen"
    assert "END" in text


def test_fixture_uses_the_fixed_pdb_columns():
    """Verify the fixed PDB columns used by structural parsers.

      13-16 name   17 altLoc   18-20 resName   22 chain   23-26 resSeq   77-78 element
    """
    records = [ln.rstrip("\n") for ln in open(FIXTURE) if ln.startswith("ATOM")]
    assert records, "the fixture must contain ATOM records"
    seen_names, seen_residues = set(), set()
    for line in records:
        assert len(line) >= 78, f"record too short for the element column: {line!r}"
        name = line[12:16]
        alt_loc = line[16]
        res_name = line[17:20]
        chain = line[21]
        res_seq = line[22:26]
        element = line[76:78]
        assert alt_loc == " ", f"altLoc column is not blank: {alt_loc!r} in {line!r}"
        assert res_name == "ALA", f"resName column reads {res_name!r} in {line!r}"
        assert chain == "A", f"chainID column reads {chain!r} in {line!r}"
        assert res_seq.strip().isdigit(), f"resSeq column reads {res_seq!r}"
        assert element.strip() == name.strip()[0], \
            f"element {element!r} does not match atom name {name!r}"
        for span, label in (((30, 38), "x"), ((38, 46), "y"), ((46, 54), "z")):
            float(line[span[0]:span[1]])        # raises if misaligned
        seen_names.add(name.strip())
        seen_residues.add(int(res_seq))
    assert seen_residues == set(range(1, 7)), f"residues found: {sorted(seen_residues)}"
    assert {"N", "CA", "C", "O", "CB"} <= seen_names, \
        f"backbone incomplete: {sorted(seen_names)}"
    assert "OXT" in seen_names, "the C-terminus needs its terminal oxygen"


def test_fixture_is_reproducible_from_its_generator(tmp_path):
    """Regenerating the fixture must give the same bytes, so it is auditable."""
    gen = os.path.join(ROOT, "examples", "fixtures", "make_fixture.py")
    out = subprocess.run([sys.executable, gen], capture_output=True, text=True,
                         timeout=120, cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr
    # the generator writes beside itself, so compare the committed file to a fresh build
    import hashlib
    before = hashlib.sha256(open(FIXTURE, "rb").read()).hexdigest()
    subprocess.run([sys.executable, gen], capture_output=True, timeout=120)
    after = hashlib.sha256(open(FIXTURE, "rb").read()).hexdigest()
    assert before == after


# --- minimal example CLI ----------------------------------------------------------

def test_minimal_help_works():
    r = run(MINIMAL, "--help")
    assert r.returncode == 0
    assert "--rosetta-seed" in r.stdout and "--executable" in r.stdout


def test_minimal_requires_both_seeds():
    r = run(MINIMAL, "--dry-run", "--executable", "rosetta_scripts")
    assert r.returncode != 0
    assert "--seed" in r.stderr and "--rosetta-seed" in r.stderr


def test_minimal_requires_an_explicit_executable():
    """No cluster-specific default may be relied on."""
    r = run(MINIMAL, "--dry-run", "--seed", "1", "--rosetta-seed", "2")
    assert r.returncode != 0
    assert "--executable" in r.stderr


def test_minimal_dry_run_succeeds_from_outside_the_repository():
    r = run(MINIMAL, "--dry-run", "--seed", "1234", "--rosetta-seed", "5678",
            "--executable", "rosetta_scripts.linuxgccrelease")
    assert r.returncode == 0, r.stderr
    assert "dry run: inputs validated" in r.stdout


def test_minimal_reports_the_seeds_and_the_jran_flag():
    r = run(MINIMAL, "--dry-run", "--seed", "1234", "--rosetta-seed", "5678",
            "--executable", "rosetta_scripts.linuxgccrelease")
    assert "GA seed             : 1234" in r.stdout
    assert "-constant_seed true -jran 5678" in r.stdout


def test_minimal_reports_the_executable_it_was_given():
    r = run(MINIMAL, "--dry-run", "--seed", "1", "--rosetta-seed", "2",
            "--executable", "/opt/rosetta/bin/rosetta_scripts.static.linuxgccrelease")
    assert "/opt/rosetta/bin/rosetta_scripts.static.linuxgccrelease" in r.stdout


def test_minimal_rejects_a_missing_state_file_by_name():
    r = run(MINIMAL, "--dry-run", "--seed", "1", "--rosetta-seed", "2",
            "--executable", "x", "--state", "does_not_exist.pdb")
    assert r.returncode == 2
    assert "state PDB not found: does_not_exist.pdb" in r.stderr


def test_minimal_rejects_a_nonsense_cpu_count():
    r = run(MINIMAL, "--dry-run", "--seed", "1", "--rosetta-seed", "2",
            "--executable", "x", "--cpus", "0")
    assert r.returncode == 2 and "--cpus must be at least 1" in r.stderr


def test_minimal_rejects_an_unsupported_launcher():
    """The driver rejects launcher names outside the supported modes."""
    r = run(MINIMAL, "--dry-run", "--seed", "1", "--rosetta-seed", "2",
            "--executable", "x", "--parallelization", "local")
    assert r.returncode != 0, "an unknown launcher must be refused"


def test_minimal_accepts_the_serial_launcher():
    """The minimal driver accepts direct serial execution."""
    r = run(MINIMAL, "--dry-run", "--seed", "1", "--rosetta-seed", "2",
            "--executable", "rosetta_scripts.linuxgccrelease",
            "--parallelization", "serial", "--cpus", "1")
    assert r.returncode == 0, r.stderr
    assert "serial" in r.stdout
    assert "dry run: inputs validated, engine not invoked." in r.stdout


# --- study-style example CLI ------------------------------------------------------

def test_study_requires_both_states_and_both_seeds():
    r = run(STUDY, "--dry-run", "--executable", "x", "--job-folder", "o")
    assert r.returncode != 0
    for flag in ("--positive-state", "--negative-state", "--seed", "--rosetta-seed"):
        assert flag in r.stderr


def test_study_dry_run_reports_the_state_directions():
    r = run(STUDY, "--dry-run", "--positive-state", FIXTURE, "--negative-state", FIXTURE,
            "--executable", "x", "--seed", "1", "--rosetta-seed", "2",
            "--job-folder", "o", "--ligand-chain", "B")
    assert r.returncode == 0, r.stderr
    assert "positive state (minimised)" in r.stdout
    assert "negative state (maximised)" in r.stdout


def test_study_reads_the_params_folder_it_is_given(tmp_path):
    """The historical script ignored --params_folder and listed a literal 'params/'."""
    folder = tmp_path / "my_params"
    folder.mkdir()
    (folder / "LIG.params").write_text("NAME LIG\n")
    r = run(STUDY, "--dry-run", "--positive-state", FIXTURE, "--negative-state", FIXTURE,
            "--executable", "x", "--seed", "1", "--rosetta-seed", "2",
            "--job-folder", "o", "--ligand-chain", "B",
            "--params-folder", str(folder))
    assert r.returncode == 0, r.stderr
    assert "LIG.params" in r.stdout
    assert str(folder) in r.stdout, "the folder actually passed must be the one read"


def test_study_rejects_an_empty_params_folder(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    r = run(STUDY, "--dry-run", "--positive-state", FIXTURE, "--negative-state", FIXTURE,
            "--executable", "x", "--seed", "1", "--rosetta-seed", "2",
            "--job-folder", "o", "--ligand-chain", "B",
            "--params-folder", str(folder))
    assert r.returncode == 2 and "no .params files" in r.stderr


def test_study_validates_the_mutable_positions_file(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"3": ["AA", "S"]}))
    r = run(STUDY, "--dry-run", "--positive-state", FIXTURE, "--negative-state", FIXTURE,
            "--executable", "x", "--seed", "1", "--rosetta-seed", "2",
            "--job-folder", "o", "--ligand-chain", "B",
            "--mutable-positions", str(bad))
    assert r.returncode == 2 and "not canonical" in r.stderr

    good = tmp_path / "good.json"
    good.write_text(json.dumps({"3": ["A", "S", "T"], "5": ["A", "D"]}))
    r = run(STUDY, "--dry-run", "--positive-state", FIXTURE, "--negative-state", FIXTURE,
            "--executable", "x", "--seed", "1", "--rosetta-seed", "2",
            "--job-folder", "o", "--ligand-chain", "B",
            "--mutable-positions", str(good))
    assert r.returncode == 0, r.stderr
    assert "mutable positions          : 2" in r.stdout


# --- the library's own launcher gate ----------------------------------------------

@pytest.mark.stubbed
def test_library_rejects_an_unknown_launcher_before_doing_anything_else():
    """The library rejects unsupported launcher names before generating a command."""
    from multistate_design._genetic_code import geneticAlgorithm
    ga = geneticAlgorithm.__new__(geneticAlgorithm)
    for bad in ("srun", "local", "", None):
        with pytest.raises(ValueError, match="parallelization must be one of"):
            ga.setUpIterationInputs(1, parallelization=bad)


def test_library_accepts_the_three_documented_launchers():
    """The three supported modes construct their documented command prefixes."""
    from multistate_design._launcher import MODES, launcher_prefix
    assert MODES == ("slurm", "mpirun", "serial")
    assert launcher_prefix("slurm") == "srun "
    assert launcher_prefix("mpirun", 4) == "mpirun -np 4 --host localhost:4 "
    assert launcher_prefix("serial") == ""


# --- the XML protocol the library requires ----------------------------------------

def test_study_requires_a_ligand_chain_for_the_ligand_protocol():
    r = run(STUDY, "--dry-run", "--positive-state", FIXTURE, "--negative-state", FIXTURE,
            "--executable", "x", "--seed", "1", "--rosetta-seed", "2",
            "--job-folder", "o")
    assert r.returncode == 2
    assert "--ligand-chain is required" in r.stderr


def test_study_requires_target_residues_for_the_residue_protocol():
    r = run(STUDY, "--dry-run", "--positive-state", FIXTURE, "--negative-state", FIXTURE,
            "--executable", "x", "--seed", "1", "--rosetta-seed", "2",
            "--job-folder", "o", "--protocol", "relax-around-residues")
    assert r.returncode == 2
    assert "--target-residues is required" in r.stderr


# The library requires `xml_protocol['main']` at the first generation, and an 'apo'
# script too unless the apo energy is disabled (_genetic_code.py lines 886-891). Driving
# `setUpIterationInputs` far enough to observe that needs most of a constructed msd
# object graph, which would make the test mostly scaffolding; it is therefore recorded as
# recorded as a source-level finding rather than asserted here. What IS asserted
# is the part that matters for a user: both example drivers build a protocol and keep the
# apo setting consistent with it.

def test_both_example_drivers_build_an_xml_protocol():
    """Neither driver may construct geneticAlgorithm without an xml_protocol."""
    for script in (MINIMAL, STUDY):
        src = open(script, encoding="utf-8").read()
        assert "xmlProtocols." in src, f"{os.path.basename(script)} builds no protocol"
        assert "xml_protocol=protocol" in src, \
            f"{os.path.basename(script)} does not pass the protocol it builds"


def test_both_example_drivers_keep_the_apo_setting_consistent():
    """A protocol built without an apo script must be paired with the apo energy off."""
    minimal = open(MINIMAL, encoding="utf-8").read()
    assert "calculate_apo_energy=False" in minimal, \
        "the minimal driver builds a main-only protocol, so it must disable apo energy"
    assert minimal.count("calculate_apo_energy=False") >= 2, \
        "both the protocol call and the geneticAlgorithm call must agree"

    study = open(STUDY, encoding="utf-8").read()
    assert "apo = not args.no_apo_energy" in study, \
        "the study driver must derive one apo flag and use it for both calls"
    assert "calculate_apo_energy=apo" in study and "xml_protocol=protocol" in study


@pytest.mark.stubbed
def test_relax_around_residues_builds_both_scripts_when_asked():
    import multistate_design as msd
    assert sorted(msd.xmlProtocols.relaxAroundResidues(
        [3, 5], ["A"], relax_cycles=1, calculate_apo_energy=False)) == ["main"]
    assert sorted(msd.xmlProtocols.relaxAroundResidues(
        [3, 5], ["A"], relax_cycles=1, calculate_apo_energy=True)) == ["apo", "main"]


@pytest.mark.stubbed
def test_fullRelax_works_without_fixed_chains():
    """Build a fullRelax protocol with no fixed-chain move-map factory."""
    import multistate_design as msd
    assert sorted(msd.xmlProtocols.fullRelax(
        ["A"], relax_cycles=1, calculate_apo_energy=False)) == ["main"]


@pytest.mark.stubbed
def test_both_paths_serialise_to_real_xml(tmp_path):
    """Serialise the actual protocol for both paths, not a patched mock.

    The no-fixed-chains script must contain a FastRelax mover and no MoveMapFactory;
    the fixed-chains script must contain both. Written to disk and read back.
    """
    import multistate_design as msd

    free = msd.xmlProtocols.fullRelax(["A"], relax_cycles=1,
                                      calculate_apo_energy=False)["main"]
    fixed = msd.xmlProtocols.fullRelax(["A"], relax_cycles=1, calculate_apo_energy=False,
                                       fixed_chains=["A"])["main"]
    free_path = tmp_path / "free.xml"
    fixed_path = tmp_path / "fixed.xml"
    free.write_xml(str(free_path))
    fixed.write_xml(str(fixed_path))

    free_xml = free_path.read_text()
    fixed_xml = fixed_path.read_text()
    assert "FastRelax" in free_xml, "the relax mover must survive on the ligand-free path"
    assert "MoveMapFactory" not in free_xml, \
        "no move-map factory should be declared when no chain is fixed"
    assert "FastRelax" in fixed_xml and "MoveMapFactory" in fixed_xml
    assert "relax_mm" in fixed_xml, "the named factory must appear when a chain is fixed"

    # both must be well-formed XML
    import xml.etree.ElementTree as ET
    ET.parse(str(free_path)); ET.parse(str(fixed_path))


@pytest.mark.stubbed
def test_existing_protocols_are_unaffected():
    """relaxAroundLigand and relaxAroundResidues keep working as before."""
    import multistate_design as msd
    assert sorted(msd.xmlProtocols.relaxAroundResidues(
        [3, 5], ["A"], relax_cycles=1, calculate_apo_energy=True)) == ["apo", "main"]
    assert sorted(msd.xmlProtocols.relaxAroundLigand(
        "B", ["A"], relax_cycles=1, calculate_apo_energy=True)) == ["apo", "main"]


# --- Section 3: the driver must not claim success without artefacts ---------------

def test_verify_outputs_rejects_a_missing_generation(tmp_path):
    """The artefact check is what stops a failed engine being reported as success."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("minimal_driver", MINIMAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    job = tmp_path / "GA"
    job.mkdir()
    problems = mod.verify_outputs(str(job))
    assert problems, "an empty job folder must be reported as a problem"
    assert any("prepared states" in p for p in problems)
    assert any("generation directory" in p for p in problems)


def test_verify_outputs_rejects_empty_and_contentless_score_files(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("minimal_driver", MINIMAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    job = tmp_path / "GA"
    (job / "input_states").mkdir(parents=True)
    (job / "input_states" / "state_01.pdb").write_text("ATOM\n")
    gen = job / "001"
    (gen / "input_files").mkdir(parents=True)
    (gen / "input_files" / "protocol.xml").write_text("<ROSETTASCRIPTS/>\n")
    (gen / "input_files" / "state_01_flags").write_text("-in:file:s x\n")
    (gen / "output_files").mkdir(parents=True)

    # no score file at all
    assert any("no population score output" in p
               for p in mod.verify_outputs(str(job)))

    # present but empty
    (gen / "output_files" / "01_population.out").write_text("")
    assert any("empty" in p for p in mod.verify_outputs(str(job)))

    # present, non-empty, but carrying no SCORE header
    (gen / "output_files" / "01_population.out").write_text("not a score file\n")
    assert any("no SCORE header" in p for p in mod.verify_outputs(str(job)))

    # a header but no rows
    (gen / "output_files" / "01_population.out").write_text(
        "SCORE: total_score description\n")
    assert any("no score rows" in p for p in mod.verify_outputs(str(job)))

    # a non-finite score term
    (gen / "output_files" / "01_population.out").write_text(
        "SCORE: total_score description\nSCORE: nan sequence_00001_0001\n")
    assert any("non-finite" in p for p in mod.verify_outputs(str(job)))

    # the wrong number of rows for the declared population
    (gen / "output_files" / "01_population.out").write_text(
        "SCORE: total_score description\nSCORE: -1.000 sequence_00001_0001\n")
    assert any("expected 4" in p
               for p in mod.verify_outputs(str(job), expected_rows=4))

    # complete
    (gen / "output_files" / "01_population.out").write_text(
        "SCORE: total_score description\nSCORE: -1.000 sequence_00001_0001\n")
    assert mod.verify_outputs(str(job)) == []


def test_verify_outputs_rejects_a_missing_protocol_xml(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("minimal_driver", MINIMAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    job = tmp_path / "GA"
    (job / "input_states").mkdir(parents=True)
    (job / "input_states" / "s.pdb").write_text("ATOM\n")
    gen = job / "001"
    (gen / "input_files").mkdir(parents=True)
    (gen / "output_files").mkdir(parents=True)
    (gen / "output_files" / "01_population.out").write_text(
        "SCORE: total_score description\nSCORE: -1.000 sequence_00001_0001\n")
    problems = mod.verify_outputs(str(job))
    assert any("protocol XML" in p for p in problems)
    assert any("state_NN_flags" in p for p in problems), \
        "the check must name the flags file the library actually writes"


def test_the_engine_command_status_is_checked_in_the_source():
    """Check in the source that a non-zero engine-command status is reported as a failure."""
    src = open(os.path.join(ROOT, "multistate_design", "_genetic_code.py"),
               encoding="utf-8").read()
    # Compare whole lines: the substring "subprocess.run(commands, shell=True)" also
    # occurs inside the NEW assigned form, so a substring test passes vacuously. An
    # earlier version of this assertion did exactly that and failed on its own fix.
    bare = [ln for ln in src.splitlines()
            if ln.strip() == "subprocess.run(commands, shell=True)"]
    assert bare == [], "the engine command status is still being discarded"
    assert "_completed = subprocess.run(commands, shell=True)" in src
    assert "if _completed.returncode != 0:" in src
    assert "did not complete" in src, "the error must say the generation did not complete"


def test_study_driver_rejects_noncanonical_residues(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"3": ["A", "X"]}))
    r = run(STUDY, "--dry-run", "--positive-state", FIXTURE, "--negative-state", FIXTURE,
            "--executable", "x", "--seed", "1", "--rosetta-seed", "2",
            "--job-folder", "o", "--ligand-chain", "B",
            "--mutable-positions", str(bad))
    assert r.returncode == 2
    assert "not canonical" in r.stderr


def test_study_driver_rejects_nonpositive_positions(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"0": ["A", "S"]}))
    r = run(STUDY, "--dry-run", "--positive-state", FIXTURE, "--negative-state", FIXTURE,
            "--executable", "x", "--seed", "1", "--rosetta-seed", "2",
            "--job-folder", "o", "--ligand-chain", "B",
            "--mutable-positions", str(bad))
    assert r.returncode == 2 and "not a positive PDB index" in r.stderr


def test_study_driver_rejects_repeated_residues(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"3": ["A", "A", "S"]}))
    r = run(STUDY, "--dry-run", "--positive-state", FIXTURE, "--negative-state", FIXTURE,
            "--executable", "x", "--seed", "1", "--rosetta-seed", "2",
            "--job-folder", "o", "--ligand-chain", "B",
            "--mutable-positions", str(bad))
    assert r.returncode == 2 and "repeats a residue" in r.stderr


def test_study_driver_rejects_nonpositive_iterations():
    r = run(STUDY, "--dry-run", "--positive-state", FIXTURE, "--negative-state", FIXTURE,
            "--executable", "x", "--seed", "1", "--rosetta-seed", "2",
            "--job-folder", "o", "--ligand-chain", "B", "--iterations", "0")
    assert r.returncode == 2 and "--iterations must be at least 1" in r.stderr


def test_drivers_get_past_the_package_import_when_run_as_scripts():
    """Verify that the checkout can be found when a driver is run as a script, and distinguish a missing PyRosetta dependency."""
    import os as _os
    env = dict(_os.environ)
    env.pop("PYTHONPATH", None)          # no inherited path can mask the problem
    for script in (MINIMAL, STUDY):
        args = ["--seed", "1", "--rosetta-seed", "2", "--executable", "x"]
        if script == STUDY:
            args += ["--positive-state", FIXTURE, "--negative-state", FIXTURE,
                     "--job-folder", "o", "--ligand-chain", "B"]
        r = subprocess.run([sys.executable, script, *args], capture_output=True,
                           text=True, timeout=120, cwd=os.path.dirname(ROOT), env=env)
        combined = r.stdout + r.stderr
        assert "No module named 'multistate_design'" not in combined, (
            f"{os.path.basename(script)} cannot import the package when run as a "
            f"script:\n{combined[-500:]}")
        assert "pyrosetta" in combined.lower(), (
            "locally the import should get as far as PyRosetta, which is absent; "
            f"got:\n{combined[-500:]}")


def test_drivers_declare_active_chains():
    """`chains` is required by addStateFromPose, so every caller must pass it.

    Omitting it raises "Please define at least one active chain" at the first state, as
    cluster job 49437628 did. The dry-run path never reaches that call, so this is a
    source-level check on the drivers and the documented snippet.
    """
    for script in (MINIMAL, STUDY):
        src = open(script, encoding="utf-8").read()
        adds = src.count("addStateFromPDB(")
        chains = src.count("chains=")
        assert adds >= 1, f"{os.path.basename(script)} adds no state"
        assert chains >= adds, (
            f"{os.path.basename(script)} calls addStateFromPDB {adds} time(s) but "
            f"passes chains= only {chains} time(s)")

    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    snippet = readme.split("```python", 1)[1].split("```", 1)[0]
    assert snippet.count("addStateFromPDB(") == snippet.count("chains=["), \
        "the documented snippet must pass chains= on every addStateFromPDB call"
