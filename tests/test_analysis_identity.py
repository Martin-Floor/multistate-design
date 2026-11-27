"""Analysis joins preserve sequence identities and fail on ambiguous records.

These tests exercise real parsing/analysis methods on synthetic saved outputs;
they do not execute Rosetta or make claims about historical scientific data.
"""
from pathlib import Path

import pandas as pd
import pytest

from multistate_design._analysis import analyseGeneticAlgorithm, readScoreFile

pytestmark = pytest.mark.stubbed


def score_file(path, rows, apo=False):
    suffix = '_0001_0001' if apo else '_0001'
    path.write_text('SCORE: total_score description\n' + ''.join(
        'SCORE: %s %s\n' % (value, label if isinstance(label, str)
                            else 'sequence_%05d%s' % (label, suffix))
        for label, value in rows))


def layout(tmp_path, states=(1,), bound_tied=False, apo=False, apo_tied=False,
           shuffled=False, metrics=False):
    job = tmp_path / 'GA'
    iteration = job / '001'
    output = iteration / 'output_files'
    output.mkdir(parents=True)
    (iteration / 'input_files').mkdir()
    rows = [dict(Chain='A', Index=1, Sequence='AAAAAA'),
            dict(Chain='A', Index=2, Sequence='CCCCCC')]
    if shuffled:
        rows.reverse()
    pd.DataFrame(rows).to_csv(iteration / 'iteration_data.csv', index=False)
    for state in states:
        score_file(output / ('%02d_population.out' % state),
                   [(1, state * 10 + 1), (2, state * 10 + (1 if bound_tied else 2))])
        if apo:
            score_file(output / ('%02d_apo_scores.out' % state),
                       [(1, state * 100 + 1), (2, state * 100 + (1 if apo_tied else 2))],
                       apo=True)
    if metrics:
        potts = iteration / 'potts'
        netsolp = iteration / 'netsolp' / 'output_files'
        potts.mkdir()
        netsolp.mkdir(parents=True)
        indexes = [2, 1] if shuffled else [1, 2]
        pd.DataFrame([{'Chain':'A', 'Index':i, 'Potts Energy':-100.0*i,
                       'Fields Energy':-10.0*i, 'Couplings Energy':-90.0*i}
                      for i in indexes]).to_csv(potts / 'A_energies.csv', index=False)
        pd.DataFrame([{'Chain':'A', 'Index':i, 'Solubility':i/10.0}
                      for i in indexes]).to_csv(netsolp / 'A_prediction.csv', index=False)
    return job


def read(job, **kwargs):
    return analyseGeneticAlgorithm(str(job)).readScores(
        output_file=str(job / 'gathered.csv'), overwrite=True, **kwargs)


@pytest.mark.parametrize('bound_tied,apo_tied', [(True,False),(False,True),(True,True)])
@pytest.mark.parametrize('states', [(1,), (1,2)])
def test_tied_bound_and_apo_values_preserve_distinct_identities(tmp_path, bound_tied,
                                                              apo_tied, states):
    job = layout(tmp_path, states=states, bound_tied=bound_tied, apo=True,
                 apo_tied=apo_tied)
    frame = read(job)
    assert len(frame) == 2 * len(states)
    for (_, _, label, state), row in frame.iterrows():
        i = int(label.split('_')[-1])
        assert row['AA'] == {1:'AAAAAA',2:'CCCCCC'}[i]
        assert row['total_score'] == state * 10 + (1 if bound_tied else i)
        assert row['apo_total_score'] == state * 100 + (1 if apo_tied else i)


def test_standalone_score_reader_default_is_unchanged(tmp_path):
    path = tmp_path / 'ties.out'
    score_file(path, [(1,1.0),(2,1.0)])
    assert len(readScoreFile(path)) == 1
    assert len(readScoreFile(path, keep_duplicate_rows=True)) == 2


@pytest.mark.parametrize('states', [(1,), (1,2)])
def test_shuffled_sequence_and_objective_rows_are_keyed_for_every_state(tmp_path, states):
    job = layout(tmp_path, states=states, apo=True, shuffled=True, metrics=True)
    frame = read(job)
    assert len(frame) == 2 * len(states)
    for (_, _, label, state), row in frame.iterrows():
        i = int(label.split('_')[-1])
        assert row['AA'] == {1:'AAAAAA',2:'CCCCCC'}[i]
        assert row['total_score'] == state*10+i
        assert row['apo_total_score'] == state*100+i
        assert row['A_Potts Energy'] == -100.0*i
        assert row['A_Fields Energy'] == -10.0*i
        assert row['A_Couplings Energy'] == -90.0*i
        assert row['A_Solubility'] == i/10.0


def test_ordinary_complete_data_retains_values_and_column_order(tmp_path):
    job = layout(tmp_path, apo=True, metrics=True)
    frame = read(job).reset_index().drop(columns='Folder')
    expected = pd.DataFrame({
        'Iteration':[1,1], 'Sequence':['sequence_00001','sequence_00002'],
        'State':[1,1], 'total_score':[11.0,12.0], 'apo_total_score':[101.0,102.0],
        'A_Solubility':[0.1,0.2], 'A_Potts Energy':[-100.0,-200.0],
        'A_Fields Energy':[-10.0,-20.0], 'A_Couplings Energy':[-90.0,-180.0],
        'AA':['AAAAAA','CCCCCC']})
    pd.testing.assert_frame_equal(frame, expected)


@pytest.mark.parametrize('source', ['iteration', 'potts', 'netsolp'])
@pytest.mark.parametrize('bad', ['duplicate','missing','unexpected','wrong_chain','fractional','missing_column'])
def test_identity_tables_reject_missing_ambiguous_or_wrong_chain_rows(tmp_path, source, bad):
    job = layout(tmp_path, metrics=True)
    paths = {'iteration':job/'001'/'iteration_data.csv',
             'potts':job/'001'/'potts'/'A_energies.csv',
             'netsolp':job/'001'/'netsolp'/'output_files'/'A_prediction.csv'}
    path = paths[source]
    rows = pd.read_csv(path)
    if bad == 'duplicate':
        rows = pd.concat([rows,rows.iloc[[0]]], ignore_index=True)
    elif bad == 'missing':
        rows = rows.iloc[[0]]
    elif bad == 'unexpected':
        rows.loc[1,'Index'] = 3
    elif bad == 'wrong_chain':
        rows.loc[1,'Chain'] = 'B'
    elif bad == 'fractional':
        rows['Index'] = [1.0,2.5]
    else:
        rows = rows.drop(columns='Index')
    rows.to_csv(path,index=False)
    with pytest.raises(ValueError, match='identit|Index|chain A'):
        read(job)


@pytest.mark.parametrize('apo', [False,True])
@pytest.mark.parametrize('bad_rows', [[(1,1.0)], [(1,1.0),(3,2.0)],
                                     [(1,1.0),(1,2.0)]])
def test_bound_and_apo_identity_loss_raises_instead_of_dropping(tmp_path, apo, bad_rows):
    job = layout(tmp_path, apo=apo)
    name = '01_apo_scores.out' if apo else '01_population.out'
    score_file(job/'001'/'output_files'/name, bad_rows, apo=apo)
    with pytest.raises(ValueError, match='identit'):
        read(job, omit_failed=True)


def test_two_models_for_one_sequence_are_rejected(tmp_path):
    job = layout(tmp_path)
    score_file(job/'001'/'output_files'/'01_population.out',
               [('sequence_00001_0001',1),('sequence_00001_0002',2)])
    with pytest.raises(ValueError, match='multiple models'):
        read(job)


def test_apo_must_match_the_bound_model_identity(tmp_path):
    job = layout(tmp_path, apo=True)
    score_file(job/'001'/'output_files'/'01_apo_scores.out',
               [('sequence_00001_0002_0001',1),('sequence_00002_0001_0001',2)],apo=True)
    with pytest.raises(ValueError, match='model identities differ'):
        read(job)


def test_one_missing_apo_state_is_rejected(tmp_path):
    job = layout(tmp_path, states=(1,2), apo=True)
    (job/'001'/'output_files'/'02_apo_scores.out').unlink()
    with pytest.raises(ValueError, match='Missing apo score file'):
        read(job)


def test_aliasing_sequence_labels_between_states_are_rejected(tmp_path):
    job = layout(tmp_path, states=(1,2))
    score_file(job/'001'/'output_files'/'02_population.out',
               [('sequence_1_0001',1),('sequence_2_0001',2)])
    with pytest.raises(ValueError, match='labels differ'):
        read(job)


@pytest.mark.parametrize('source', ['potts','netsolp'])
@pytest.mark.parametrize('invalid', ['not-a-number', float('inf')])
def test_sequence_level_values_must_be_finite_numbers(tmp_path, source, invalid):
    job = layout(tmp_path, metrics=True)
    if source == 'potts':
        path, term = job/'001'/'potts'/'A_energies.csv', 'Potts Energy'
    else:
        path, term = job/'001'/'netsolp'/'output_files'/'A_prediction.csv', 'Solubility'
    rows = pd.read_csv(path)
    rows[term] = [invalid,1]
    rows.to_csv(path,index=False)
    with pytest.raises(ValueError, match='finite numeric'):
        read(job)


def test_opt_in_total_score_normalisation_preserves_standalone_defaults(tmp_path):
    path = tmp_path / 'scores.out'
    path.write_text('SCORE: score fa_atr description\n'
                    'SCORE: -3 -5 sequence_00001_0001\n'
                    'SCORE: -3 -5 sequence_00002_0001\n')
    before = path.read_bytes()
    default = readScoreFile(path)
    assert default.columns.tolist() == ['fa_atr']
    assert len(default) == 1
    raw = readScoreFile(path, remove=[], keep_duplicate_rows=True)
    assert raw.columns.tolist() == ['score', 'fa_atr']
    canonical = readScoreFile(path, normalise_total_score=True, keep_duplicate_rows=True)
    assert canonical['total_score'].tolist() == [-3, -3]
    assert 'score' not in canonical.columns
    assert canonical.index.tolist() == raw.index.tolist()
    assert readScoreFile(path, count_entries=True, normalise_total_score=True) == 2
    assert path.read_bytes() == before and not path.with_suffix('.sc').exists()


@pytest.mark.parametrize('raw', ['99', 'nan', 'invalid'])
def test_explicit_total_score_has_precedence_over_raw_score(tmp_path, raw):
    path = tmp_path / 'scores.out'
    path.write_text('SCORE: score total_score fa_atr description\n'
                    f'SCORE: {raw} -3 -5 sequence_00001_0001\n')
    expected = readScoreFile(path, keep_duplicate_rows=True)
    actual = readScoreFile(path, normalise_total_score=True, keep_duplicate_rows=True)
    pd.testing.assert_frame_equal(expected, actual)


@pytest.mark.parametrize('states', [(1,), (1, 2)])
@pytest.mark.parametrize('bound_tied,apo_tied', [(False, False), (True, True)])
def test_saved_analysis_mixed_total_headers_preserve_all_identities(tmp_path, states, bound_tied, apo_tied):
    job = layout(tmp_path, states=states, bound_tied=bound_tied, apo=True,
                 apo_tied=apo_tied, shuffled=True, metrics=True)
    expected = read(job)
    output = job / '001' / 'output_files'
    for path in output.glob('*.out'):
        text = path.read_text()
        if path.name.startswith('01_'):
            path.write_text(text.replace('SCORE: total_score description', 'SCORE: score description'))
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    actual = read(job)
    pd.testing.assert_frame_equal(expected, actual)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before


@pytest.mark.parametrize('name,suffix', [('01_population.out', '_0001'),
                                        ('01_apo_scores.out', '_0001_0001')])
@pytest.mark.parametrize('value', ['nan', 'inf', 'invalid'])
def test_saved_analysis_rejects_invalid_fallback_total_score(tmp_path, name, suffix, value):
    job = layout(tmp_path, apo=True)
    path = job / '001' / 'output_files' / name
    path.write_text('SCORE: score description\n'
                    f'SCORE: -3 sequence_00001{suffix}\n'
                    f'SCORE: {value} sequence_00002{suffix}\n')
    before = path.read_bytes()
    with pytest.raises(ValueError, match='invalid total_score'):
        read(job)
    assert path.read_bytes() == before
