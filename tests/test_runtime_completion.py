"""Generation lifecycle guards, using real Python code and no licensed engine.

The stand-ins provide only Rosetta's silent-file tag inventory and XML/flag
writing. Score parsing, generated shell execution and completion checks use
the package implementations. All files belong to pytest's temporary directory.
"""
from pathlib import Path
import logging
import os
import subprocess
from types import SimpleNamespace

import pytest
import pandas as pd
import multistate_design._genetic_code as gc

pytestmark = pytest.mark.stubbed


def write_scores(path, tags, values=None):
    if values is None:
        values = [-3] * len(tags)
    Path(path).write_text('SCORE: total_score description\n' + ''.join(
        f'SCORE: {value} {tag}\n' for value, tag in zip(values, tags)))


class TagReader:
    def __init__(self, path):
        self.tags = [line.split()[-1] for line in Path(path).read_text().splitlines()
                     if line.startswith('SCORE:') and not line.endswith('description')]


@pytest.fixture
def generation(tmp_path, monkeypatch):
    monkeypatch.setattr(gc, 'silent', TagReader)
    monkeypatch.setattr(gc, 'logger', logging.getLogger('test_runtime_completion'), raising=False)
    ga = gc.geneticAlgorithm.__new__(gc.geneticAlgorithm)
    ga.msd = SimpleNamespace(states={1: object(), 2: object()}, active_chains=['A'])
    ga.folders = {'job': str(tmp_path / 'GA')}
    Path(ga.folders['job']).mkdir()
    ga.netsolp = ga.potts_energy = ga.sitemap = False
    ga.netsolp_label = 'Usability'
    ga.apo_energy = True
    ga.objectives = [('total_score', 1), ('total_score', 2)]
    ga.setIterationFolders(1)
    inputs = Path(ga.folders[1]['input'])
    outputs = Path(ga.folders[1]['output'])
    for state in ga.msd.states:
        prefix = f'{state:02d}'
        tags = ['sequence_00001', 'sequence_00002']
        write_scores(inputs / f'{prefix}_population.out', tags)
        bound_tags = [tag + '_0001' for tag in tags]
        write_scores(outputs / f'{prefix}_population.out', bound_tags)
        write_scores(outputs / f'{prefix}_apo_scores.out', [tag + '_0001' for tag in bound_tags])
    return ga, inputs, outputs


def inventory(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_equal_vectors_keep_distinct_models_and_all_files(generation):
    ga, _, outputs = generation
    before = inventory(outputs.parent)
    assert ga.checkIfIterationIsFinished(1) is True
    assert inventory(outputs.parent) == before


def test_no_structural_outputs_means_not_started(generation):
    ga, _, outputs = generation
    for p in outputs.iterdir():
        p.unlink()
    assert ga.checkIfIterationIsFinished(1) is False


@pytest.mark.parametrize('name', ['01_population.out', '02_population.out', '01_apo_scores.out', '02_apo_scores.out'])
def test_existing_partial_generation_raises_and_preserves_every_file(generation, name):
    ga, _, outputs = generation
    (outputs / name).unlink()
    before = inventory(outputs.parent)
    with pytest.raises(ValueError, match='preserved'):
        ga.checkIfIterationIsFinished(1)
    assert inventory(outputs.parent) == before


@pytest.mark.parametrize('name,suffix', [('01_population.out', '_0001'), ('02_population.out', '_0001'),
                                        ('01_apo_scores.out', '_0001_0001'), ('02_apo_scores.out', '_0001_0001')])
@pytest.mark.parametrize('problem', ['wrong_identity', 'duplicate_identity', 'missing_row', 'extra_row', 'nan', 'text', 'empty'])
def test_bad_score_records_raise_without_deleting_or_rewriting(generation, name, suffix, problem):
    ga, _, outputs = generation
    tags = ['sequence_00001' + suffix, 'sequence_00002' + suffix]
    values = [-3, -2]
    if problem == 'wrong_identity':
        tags[-1] = 'sequence_99999' + suffix
    elif problem == 'duplicate_identity':
        tags[-1] = tags[0]
    elif problem == 'missing_row':
        tags, values = tags[:1], values[:1]
    elif problem == 'extra_row':
        tags.append('sequence_00003' + suffix)
        values.append(-1)
    elif problem == 'nan':
        values[-1] = 'nan'
    elif problem == 'text':
        values[-1] = 'invalid'
    write_scores(outputs / name, tags, values)
    if problem == 'empty':
        (outputs / name).write_text('')
    before = inventory(outputs.parent)
    with pytest.raises(ValueError, match='preserved'):
        ga.checkIfIterationIsFinished(1)
    assert inventory(outputs.parent) == before


def test_silent_model_inventory_must_match_scores(generation, monkeypatch):
    ga, _, outputs = generation
    class MissingModelReader(TagReader):
        def __init__(self, path):
            super().__init__(path)
            if '/output_files/' in str(path):
                self.tags = self.tags[:1]
    monkeypatch.setattr(gc, 'silent', MissingModelReader)
    before = inventory(outputs.parent)
    with pytest.raises(ValueError, match='silent models and score records disagree'):
        ga.checkIfIterationIsFinished(1)
    assert inventory(outputs.parent) == before


def test_disabled_apo_does_not_require_apo_files(generation):
    ga, _, outputs = generation
    ga.apo_energy = False
    for p in outputs.glob('*apo*'):
        p.unlink()
    assert ga.checkIfIterationIsFinished(1) is True


def prepare_sequence_objective(generation, objective):
    ga, _, outputs = generation
    ga.msd.states = {1: ga.msd.states[1]}
    for path in outputs.glob('02_*.out'):
        path.unlink()
    ga.objectives = [('total_score', 1), objective]
    ga.netsolp = objective == 'netsolp'
    ga.potts_energy = objective == 'potts_energy'
    key = 'netsolp' if ga.netsolp else 'potts'
    relative = 'output_files/A_prediction.csv' if ga.netsolp else 'A_energies.csv'
    column = 'Usability' if ga.netsolp else 'Potts Energy'
    result_base = outputs.parent / key
    ga.folders[1][key] = str(result_base)
    path = result_base / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    return ga, outputs, path, column


@pytest.mark.parametrize('objective', ['netsolp', 'potts_energy'])
def test_required_sequence_result_must_cover_all_expected_identities(generation, objective):
    ga, outputs, path, column = prepare_sequence_objective(generation, objective)
    with pytest.raises(ValueError, match='missing or empty'):
        ga.checkIfIterationIsFinished(1)
    path.write_text(f'Chain,Index,{column}\nA,1,1\n')
    before = inventory(outputs.parent)
    with pytest.raises(ValueError, match='preserved'):
        ga.checkIfIterationIsFinished(1)
    assert inventory(outputs.parent) == before
    path.write_text(f'Chain,Index,{column}\nA,2,2\nA,1,1\n')
    assert ga.checkIfIterationIsFinished(1) is True


@pytest.mark.parametrize('objective', ['netsolp', 'potts_energy'])
@pytest.mark.parametrize('rows', ['A,1,1\nA,3,2\n', 'A,1,1\nA,1,2\n', 'A,1,1\nB,2,2\n',
                                  'A,1,1\nA,2,nan\n', 'A,1,1\nA,2,invalid\n'])
def test_invalid_sequence_results_cannot_complete_final_generation(generation, objective, rows):
    ga, outputs, path, column = prepare_sequence_objective(generation, objective)
    path.write_text(f'Chain,Index,{column}\n' + rows)
    before = inventory(outputs.parent)
    with pytest.raises(ValueError, match='preserved'):
        ga.checkIfIterationIsFinished(1)
    assert inventory(outputs.parent) == before


@pytest.mark.parametrize('value', ['nan', 'invalid', None])
def test_configured_structural_objective_must_be_present_and_finite(generation, value):
    ga, _, outputs = generation
    ga.objectives = [('total_score', 1), ('required_score', 1)]
    if value is not None:
        for state in ga.msd.states:
            (outputs / f'{state:02d}_population.out').write_text(
                'SCORE: total_score required_score description\n'
                f'SCORE: -3 {value} sequence_00001_0001\n'
                'SCORE: -3 2 sequence_00002_0001\n')
    before = inventory(outputs.parent)
    with pytest.raises(ValueError, match='preserved'):
        ga.checkIfIterationIsFinished(1)
    assert inventory(outputs.parent) == before


class FlagWriter:
    def __init__(self, *args, **kwargs):
        pass
    def add_relax_options(self):
        pass
    def write_flags(self, path):
        Path(path).write_text('# fixture\n')


class ProtocolWriter:
    def write_xml(self, path):
        Path(path).write_text('<ROSETTASCRIPTS/>\n')


@pytest.mark.parametrize('failing_flags', ['state_01_flags', '01_apo_flags', 'state_02_flags', '02_apo_flags'])
def test_each_engine_failure_stops_generated_command_sequence(generation, monkeypatch, tmp_path, failing_flags):
    ga, _, _ = generation
    monkeypatch.setattr(gc.rs, 'flags', FlagWriter)
    ga.msd.params_files = ga.msd.patches_files = []
    ga.silent_input = True
    ga.sugars = ga.stability = False
    ga.rosetta_seed = 17
    ga.xml_protocol = {'main': ProtocolWriter(), 'apo': ProtocolWriter()}
    ga.setIterationData = lambda iteration: None
    ga.createPopulationSilentFile = lambda state, path: None
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    srun = bindir / 'srun'
    srun.write_text('#!/bin/sh\nexec "$@"\n')
    srun.chmod(0o755)
    engine = tmp_path / 'engine'
    engine.write_text('#!/bin/sh\nname="${2##*/}"\necho "$name" >> "$CALL_LOG"\n'
                      'if [ "$name" = "$FAIL_FLAGS" ]; then exit 23; fi\nexit 0\n')
    engine.chmod(0o755)
    calls = tmp_path / 'calls.txt'
    commands = ga.setUpIterationInputs(1, parallelization='slurm', executable=str(engine), dev_null=False)
    result = subprocess.run(commands, shell=True, cwd=tmp_path, capture_output=True, text=True, timeout=10,
                            env={**os.environ, 'PATH': str(bindir) + os.pathsep + os.environ['PATH'],
                                 'CALL_LOG': str(calls), 'FAIL_FLAGS': failing_flags})
    assert result.returncode == 23, result.stderr
    order = ['state_01_flags', '01_apo_flags', 'state_02_flags', '02_apo_flags']
    assert calls.read_text().splitlines() == order[:order.index(failing_flags) + 1]


def test_final_generation_still_checks_completion(generation):
    ga, _, outputs = generation
    (outputs / '02_apo_scores.out').unlink()
    ga.seed = 17
    ga.current_iteration = ga.iterations = 1
    ga.population_size = 2
    ga.max_mutations = {'A': 2}
    ga.msd.mutatable_positions = {'A': {1: ['A', 'V'], 2: ['A', 'V']}}
    ga.msd.sequences = {'A': {1: object(), 2: object()}}
    ga.msd.getSequencesPool = lambda chain, **kwargs: ga.msd.sequences[chain]
    ga._create_first_population = lambda *args: None
    ga.createPopulationByRecombination = lambda: True
    ga.setUpIterationInputs = lambda *args, **kwargs: 'true'
    ga.selectParentsByNonDominatedRank = lambda *args, **kwargs: pytest.fail('final generation must not select parents')
    before = inventory(outputs.parent)
    with pytest.raises(ValueError, match='missing required output'):
        ga.runGeneticAlgorithm()
    assert inventory(outputs.parent) == before


def test_resume_energy_binding_preserves_distinct_tied_records(generation):
    from multistate_design._msd import msd
    from multistate_design._sequence import msdSequence
    ga, _, outputs = generation
    design = msd.__new__(msd)
    design.states = {1: 'fixture'}
    design.sequences = {'A': {i: msdSequence('AA' if i == 1 else 'VA', 'A', i,
                                           label=f'sequence_{i:05d}', native_sequence='AA')
                                for i in [1, 2]}}
    ga.msd = design
    ga.addStateEnergyToSequences(1, str(outputs / '01_population.out'))
    assert [seq.states_energy for seq in design.sequences['A'].values()] == [{1: -3}, {1: -3}]


@pytest.mark.parametrize('tags', [['sequence_00001_0001', 'sequence_00001_0002'],
                                 ['sequence_00001_0001', 'sequence_99999_0001']])
def test_resume_rejects_bad_identities_before_assigning_any_energy(generation, tags):
    from multistate_design._msd import msd
    from multistate_design._sequence import msdSequence
    ga, _, outputs = generation
    design = msd.__new__(msd)
    design.states = {1: 'fixture'}
    design.sequences = {'A': {i: msdSequence('AA' if i == 1 else 'VA', 'A', i,
                                           label=f'sequence_{i:05d}', native_sequence='AA')
                                for i in [1, 2]}}
    ga.msd = design
    path = outputs / '01_population.out'
    write_scores(path, tags)
    before = path.read_bytes()
    with pytest.raises(ValueError, match='were not assigned'):
        ga.addStateEnergyToSequences(1, str(path))
    assert all(not seq.states_energy for seq in design.sequences['A'].values())
    assert path.read_bytes() == before


def test_complex_objectives_do_not_satisfy_real_number_contract(generation):
    ga, _, _ = generation
    frame = pd.DataFrame({'Iteration': [1, 1], 'Sequence': ['sequence_00001', 'sequence_00002'],
                          'State': [1, 1], 'total_score': [1 + 2j, 2 + 0j]}).set_index(
                              ['Iteration', 'Sequence', 'State'])
    with pytest.raises(ValueError, match='real numbers'):
        ga.getObjectivesData(frame, [('total_score', 1)])


# Rosetta total-score header compatibility. Values and identity checks remain
# identical whichever supported header supplied the total score.
def write_named_total(path, tags, totals, header='score', raw_scores=None):
    if raw_scores is None:
        path.write_text(f'SCORE: {header} fa_atr description\n' + ''.join(
            f'SCORE: {value} -5 {tag}\n' for value, tag in zip(totals, tags)))
    else:
        path.write_text('SCORE: score total_score fa_atr description\n' + ''.join(
            f'SCORE: {raw} {value} -5 {tag}\n'
            for raw, value, tag in zip(raw_scores, totals, tags)))


def test_score_only_completion_and_objectives_match_explicit_total_score(generation):
    ga, _, outputs = generation
    tags = ['sequence_00001_0001', 'sequence_00002_0001']
    for state in ga.msd.states:
        prefix = f'{state:02d}'
        write_named_total(outputs / f'{prefix}_population.out', tags, [state, state + 1], 'total_score')
        write_named_total(outputs / f'{prefix}_apo_scores.out', [t + '_0001' for t in tags], [state + 5, state + 6], 'total_score')
    assert ga.checkIfIterationIsFinished(1)
    expected = ga.getObjectivesData(ga.readIterationScores(1), ga.objectives)
    # Mix schemas between bound states and apo files. The scores retain the
    # same canonical identity and values.
    write_named_total(outputs / '01_population.out', tags, [1, 2])
    write_named_total(outputs / '02_apo_scores.out', [t + '_0001' for t in tags], [7, 8])
    before = inventory(outputs.parent)
    assert ga.checkIfIterationIsFinished(1)
    pd.testing.assert_frame_equal(ga.getObjectivesData(ga.readIterationScores(1), ga.objectives), expected)
    assert inventory(outputs.parent) == before


def test_retained_smoke_score_header_and_reported_values(generation):
    """Synthetic text reproduction of the four retained genuine output totals.

    The actual licensed silent-file compatibility check is separate.
    """
    ga, inputs, outputs = generation
    ga.msd.states = {1: ga.msd.states[1]}
    ga.apo_energy = False
    ga.objectives = [('total_score', 1)]
    for p in outputs.glob('02_*.out'):
        p.unlink()
    for p in outputs.glob('*apo*'):
        p.unlink()
    inputs_tags = [f'sequence_{i:05d}' for i in range(1, 5)]
    totals = [25.420, 27.219, 32.870, 20.470]
    write_scores(inputs / '01_population.out', inputs_tags)
    write_named_total(outputs / '01_population.out', [t + '_0001' for t in inputs_tags], totals)
    before = inventory(outputs.parent)
    assert ga.checkIfIterationIsFinished(1)
    assert ga.scores['total_score'].tolist() == totals
    assert inventory(outputs.parent) == before


@pytest.mark.parametrize('name,suffix', [('01_population.out', '_0001'),
                                        ('01_apo_scores.out', '_0001_0001')])
@pytest.mark.parametrize('value', ['nan', 'inf', '-inf', 'invalid'])
@pytest.mark.parametrize('explicit', [False, True])
def test_invalid_total_score_never_falls_back_to_another_value(generation, name, suffix, value, explicit):
    ga, _, outputs = generation
    tags = ['sequence_00001' + suffix, 'sequence_00002' + suffix]
    write_named_total(outputs / name, tags, [-3, value], raw_scores=[-3, -2] if explicit else None)
    before = inventory(outputs.parent)
    with pytest.raises(ValueError, match='invalid total_score.*preserved'):
        ga.checkIfIterationIsFinished(1)
    assert inventory(outputs.parent) == before


@pytest.mark.parametrize('name,suffix', [('01_population.out', '_0001'),
                                        ('01_apo_scores.out', '_0001_0001')])
def test_missing_both_total_score_names_does_not_complete(generation, name, suffix):
    ga, _, outputs = generation
    tags = ['sequence_00001' + suffix, 'sequence_00002' + suffix]
    path = outputs / name
    path.write_text('SCORE: fa_atr description\n' + ''.join(f'SCORE: -5 {t}\n' for t in tags))
    before = inventory(outputs.parent)
    with pytest.raises(ValueError, match='no total_score column.*preserved'):
        ga.checkIfIterationIsFinished(1)
    assert inventory(outputs.parent) == before


@pytest.mark.parametrize('raw_scores', [None, [123, 456]])
@pytest.mark.parametrize('value', [-3, 'nan', 'inf', 'invalid'])
def test_resume_uses_the_selected_total_score_atomically(generation, raw_scores, value):
    from multistate_design._msd import msd
    from multistate_design._sequence import msdSequence
    ga, _, outputs = generation
    design = msd.__new__(msd)
    design.states = {1: 'fixture'}
    design.sequences = {'A': {i: msdSequence('AA' if i == 1 else 'VA', 'A', i,
                                           label=f'sequence_{i:05d}', native_sequence='AA')
                                for i in [1, 2]}}
    ga.msd = design
    path = outputs / '01_population.out'
    tags = ['sequence_00001_0001', 'sequence_00002_0001']
    write_named_total(path, tags, [-3, value], raw_scores=raw_scores)
    before = path.read_bytes()
    if value == -3:
        ga.addStateEnergyToSequences(1, str(path))
        assert [s.states_energy for s in design.sequences['A'].values()] == [{1: -3}, {1: -3}]
    else:
        with pytest.raises(ValueError, match='invalid total_score'):
            ga.addStateEnergyToSequences(1, str(path))
        assert all(not s.states_energy for s in design.sequences['A'].values())
    assert path.read_bytes() == before
