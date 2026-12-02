"""Validate frozen payroll forecasts using a manual ALFRED import; never refit models."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

import download_post_cutoff_data as imports
import make_future_forecast as future


PROJECT_DIR = Path(__file__).resolve().parent
AS_OF_DATE = '2026-12-04'
TEST_DIRECTORY = 'test/data/processed/employment_validation_20261204'
PREFIX = 'employment_validation_20261204'
ACTUAL = future.historical.ACTUAL
MODELS = set(future.MODELS)
TABLE_COUNTS = {'actuals': 23, 'november_forecast_check': 3, 'recent_revisions': 2,
                'test_predictions': 252, 'test_metrics': 24, 'largest_errors': 120}
TABLE_NAMES = tuple(TABLE_COUNTS) + ('checks',)


def _require(condition, message):
    imports._require(condition, message)


def _utc_now():
    return imports._utc_now()


def _source_hashes(names):
    return {name: imports._sha(imports._path(name).read_bytes()) for name in sorted(names)}


def _specification():
    return {'formal_as_of_vintage_date': AS_OF_DATE, 'error_definition': 'actual minus prediction',
            'version_policy': 'Latest vintage_start <= calendar date for each observation; date-level retrospective scoring, not intraday availability.',
            'first_release': 'November minus October within the December 4 vintage; independent manual BLS PDF cross-check required.',
            'test_sample': 'Preserve the original 252 forecasts and 21 per model/horizon; no fitting, lag selection or interval recalibration.',
            'future_intervals': 'Read frozen bounds; inclusive endpoints; RMSE is primary, quantiles supplementary; no guaranteed coverage probability.',
            'largest_errors': {'top_n': 5, 'sort': 'absolute error descending, target month then origin ascending'},
            'verification': {'numeric_rtol': 1e-12, 'numeric_atol': 1e-12, 'text_structure_missing_booleans': 'exact'}}


def load_validation_inputs(manifest_path, *, mode, confirmation_path=None):
    """Authenticate imported versions and frozen predictions without executing model mains."""
    _require(mode in ('LIVE', 'DRYRUN'), 'Unknown validation mode.')
    now = imports._timestamp(_utc_now())
    if mode == 'LIVE':
        imports.check_import_window(now)
        _require(confirmation_path is not None, 'LIVE validation requires an independent manual confirmation JSON.')
    else:
        _require(confirmation_path is None, 'A DRYRUN cannot claim a formal first-release confirmation.')
    path = imports._path(imports._relative(manifest_path))
    vintages, manifest = imports.load_bundle(path)
    _require(manifest['mode'] == mode and imports._timestamp(manifest['completed_at_utc']) <= now,
             'The import mode or completion time differs from this validation.')
    # FOMC forecast_ready and valid_prospective_data do not constrain retrospective validation.
    _, _, _, frozen = future.load_frozen_inputs()
    _require(future.verify_existing_forecasts(frozen), 'A completed frozen future forecast is required.')
    metadata = imports._read_signed(imports._path('results/future_forecast.metadata.json'))
    expected = dict(metadata['source_files_sha256'])
    def pin(name, digest):
        _require(name not in expected or expected[name] == digest, 'Authenticated input hashes disagree: ' + name)
        expected[name] = digest
    pin('results/future_forecast.metadata.json', imports._sha(imports._json_bytes(metadata)))
    for name, digest in metadata['artifacts_sha256'].items():
        pin('results/' + name, digest)
    pin(imports._relative(path), imports._sha(imports._json_bytes(manifest)))
    for name, digest in manifest['files'].items():
        pin(manifest['bundle_directory'] + '/' + name, digest)
    for name, digest in manifest['base_sources'].items():
        pin(name, digest)
    pin('download_post_cutoff_data.py', manifest['script_sha256'])
    for name in ('validate_results.py', 'realtime_utils.py'):
        pin(name, imports._sha(imports._path(name).read_bytes()))
    confirmation = None
    if confirmation_path is not None:
        confirmation_path = imports._path(imports._relative(confirmation_path))
        raw = confirmation_path.read_bytes()
        confirmation = json.loads(raw)
        pin(imports._relative(confirmation_path), imports._sha(raw))
    def read(name):
        raw = imports._path(name).read_bytes()
        _require(imports._sha(raw) == expected[name], 'A CSV no longer matches its authenticated hash: ' + name)
        return pd.read_csv(io.BytesIO(raw), float_precision='round_trip')
    frames = {'tests': read('results/test_predictions.csv'), 'future': read('results/future_forecasts.csv'),
              'targets': read('data/processed/first_release_targets.csv'),
              'original_metrics': read('results/test_metrics.csv')}
    hashes = _source_hashes(expected)
    _require(hashes == expected, 'An authenticated input hash changed while reading.')
    provenance = {'mode': mode, 'manifest_path': imports._relative(path),
                  'manifest_sha256': hashes[imports._relative(path)],
                  'confirmation_path': imports._relative(confirmation_path) if confirmation_path else None,
                  'confirmation_sha256': hashes[imports._relative(confirmation_path)] if confirmation_path else None,
                  'input_sha256': hashes, 'environment': future.historical._environment()}
    as_of = AS_OF_DATE if mode == 'LIVE' else manifest['series_exports']['PAYEMS']['file_created_et'][:10]
    return {'mode': mode, 'vintages': vintages, 'manifest': manifest, 'confirmation': confirmation,
            'as_of_date': as_of, 'provenance': provenance,
            **frames, 'frozen_environment': metadata['environment']}


def select_payems_version(vintages, as_of_date):
    """Select a calendar-date PAYEMS version, retaining actual vintage starts for audit."""
    date = pd.Timestamp(as_of_date)
    _require(date.tzinfo is None and date == date.normalize(), 'A calendar date is required, not an intraday cutoff.')
    data = vintages.loc[vintages['series_id'].eq('PAYEMS') & vintages['vintage_start'].le(date)].copy()
    _require(not data.empty and not data.duplicated(['observation_date', 'vintage_start']).any(),
             'PAYEMS version keys must be nonempty and unique.')
    selected = data.sort_values(['observation_date', 'vintage_start']).drop_duplicates('observation_date', keep='last')
    _require(np.isfinite(selected['value'].to_numpy(dtype=float)).all(), 'PAYEMS levels must be finite; no missing values are filled.')
    selected = selected.reset_index(drop=True)
    selected.attrs['as_of_date'] = date.strftime('%Y-%m-%d')
    return selected


def build_actuals(levels, targets, *, mode):
    """Difference adjacent levels within one selected version; preserve a missing November."""
    _require(not targets['target_month'].duplicated().any(), 'First-release target months are duplicated.')
    lookup = levels.set_index('observation_date')
    first = targets.set_index('target_month')
    records = []
    for month in pd.period_range('2025-01', '2026-11', freq='M'):
        current_date, previous_date = month.to_timestamp(), (month - 1).to_timestamp()
        current = lookup.loc[current_date] if current_date in lookup.index else None
        previous = lookup.loc[previous_date] if previous_date in lookup.index else None
        available = current is not None and previous is not None
        _require(available or (mode == 'DRYRUN' and str(month) == '2026-11'), 'A required historical monthly level is missing: ' + str(month))
        original = first.loc[str(month)] if str(month) in first.index else None
        records.append({'target_month': str(month), 'as_of_vintage_date': levels.attrs['as_of_date'],
                        'current_payems_level': float(current['value']) if current is not None else np.nan,
                        'previous_payems_level_same_vintage': float(previous['value']) if previous is not None else np.nan,
                        'current_vintage_start': current['vintage_start'].strftime('%Y-%m-%d') if current is not None else '',
                        'previous_vintage_start': previous['vintage_start'].strftime('%Y-%m-%d') if previous is not None else '',
                        'revised_change_thousands': float(current['value'] - previous['value']) if available else np.nan,
                        ACTUAL: float(original[ACTUAL]) if original is not None else np.nan,
                        'target_first_release_datetime_et': original['target_first_release_datetime_et'] if original is not None else '',
                        'status': 'AVAILABLE' if available else 'NOT_AVAILABLE_DRYRUN'})
    return pd.DataFrame(records)


def verify_november_first_release(vintages, manifest, confirmation, *, mode, manifest_sha256):
    """Cross-check the earliest November version against an independently read BLS headline."""
    if mode == 'DRYRUN':
        return {'actual_change_thousands': np.nan, 'status': 'NOT_AVAILABLE_DRYRUN',
                'first_vintage_date': '', 'verification_basis': 'No November first-release outcome exists in the exercise.'}
    now = imports.check_import_window(_utc_now())
    _require(isinstance(confirmation, dict), 'A manual first-release confirmation is required.')
    required = {'schema_version', 'manifest_sha256', 'bls_pdf_sha256', 'target_month', 'report_date',
                'initial_payroll_change_thousands', 'units', 'verification_method', 'verified_at_utc'}
    _require(required.issubset(confirmation), 'Manual confirmation fields are incomplete.')
    _require(confirmation['schema_version'] == 1 and confirmation['manifest_sha256'] == manifest_sha256
             and confirmation['bls_pdf_sha256'] == manifest['bls_pdf']['sha256']
             and confirmation['target_month'] == '2026-11' and confirmation['report_date'] == AS_OF_DATE
             and confirmation['units'] == 'thousands of persons'
             and confirmation['verification_method'] == 'manual_bls_pdf_check', 'Manual confirmation identity or units differ.')
    verified = imports._timestamp(confirmation['verified_at_utc'])
    _require(imports.RELEASE_TIME <= verified <= now, 'The manual verification time must be after release and not in the future.')
    jobs = vintages.loc[vintages['series_id'].eq('PAYEMS') & vintages['observation_date'].eq(pd.Timestamp('2026-11-01'))
                        & vintages['value'].notna()].sort_values('vintage_start')
    _require(not jobs.empty and jobs.iloc[0]['vintage_start'] == pd.Timestamp(AS_OF_DATE),
             'The earliest November PAYEMS vintage must be December 4.')
    levels = select_payems_version(vintages, AS_OF_DATE).set_index('observation_date')
    _require(pd.Timestamp('2026-10-01') in levels.index, 'October is missing from the December 4 version.')
    current, previous = levels.loc[pd.Timestamp('2026-11-01')], levels.loc[pd.Timestamp('2026-10-01')]
    change = float(current['value'] - previous['value'])
    candidate = imports._first_release_candidate(vintages)
    confirmed = float(confirmation['initial_payroll_change_thousands'])
    _require(np.isfinite(confirmed) and change == candidate['payroll_change_candidate'] == confirmed,
             'ALFRED and the manually confirmed initial BLS change differ; reconcile before scoring.')
    return {'actual_change_thousands': change, 'status': 'VERIFIED_MANUAL_BLS_CROSSCHECK',
            'first_vintage_date': AS_OF_DATE, 'current_payems_level': float(current['value']),
            'previous_payems_level_same_vintage': float(previous['value']),
            'verification_basis': 'Independent manual BLS PDF headline cross-check; PDF content is not parsed.'}


def check_future_forecasts(predictions, november):
    """Check only the three frozen November h=1 points and their stored inclusive ranges."""
    rows = predictions.loc[predictions['target_month'].eq('2026-11') & predictions['horizon'].eq(1)].copy()
    _require(len(rows) == 3 and set(rows['model']) == MODELS and not rows['model'].duplicated().any(),
             'Three unique November h=1 forecasts are required.')
    bounds = ['prediction', 'rmse_lower', 'rmse_upper', 'quantile_lower', 'quantile_upper']
    _require(np.isfinite(rows[bounds].to_numpy(dtype=float)).all()
             and rows['rmse_lower'].le(rows['rmse_upper']).all()
             and rows['quantile_lower'].le(rows['quantile_upper']).all(), 'Invalid frozen forecast bounds.')
    actual = november['actual_change_thousands']
    rows['actual_change_thousands'] = actual
    rows['error_actual_minus_prediction'] = actual - rows['prediction']
    for kind in ('rmse', 'quantile'):
        rows['in_' + kind + '_interval'] = pd.Series(
            [pd.NA] * len(rows), index=rows.index, dtype='boolean') if pd.isna(actual) else (
                rows[kind + '_lower'].le(actual) & rows[kind + '_upper'].ge(actual)).astype('boolean')
    rows['status'] = november['status']
    rows['primary_interval'] = 'rmse'
    return rows.reset_index(drop=True)


def summarize_recent_revisions(actuals):
    rows = actuals.loc[actuals['target_month'].isin(['2026-09', '2026-10'])].copy()
    _require(len(rows) == 2 and np.isfinite(rows[[ACTUAL, 'revised_change_thousands']].to_numpy(dtype=float)).all(),
             'September and October revision comparisons must be complete.')
    rows['revision_thousands'] = rows['revised_change_thousands'] - rows[ACTUAL]
    return rows.reset_index(drop=True)


def rescore_test_predictions(predictions, actuals):
    """Keep every original forecast key; revise only the scoring outcomes, never predictions."""
    keys = ['origin_id', 'horizon', 'model']
    _require(len(predictions) == 252 and not predictions.duplicated(keys).any()
             and set(predictions['model']) == MODELS and set(predictions['horizon']) == {1, 2, 3, 4}
             and predictions.groupby(['model', 'horizon']).size().eq(21).all(), 'The original test sample must contain 252 unique forecasts.')
    _require(not actuals['target_month'].duplicated().any(), 'Actual target months must be unique.')
    rows = predictions.drop(columns=['error'], errors='ignore').copy()
    lookup = actuals.set_index('target_month')
    expected = rows['target_month'].map(lookup[ACTUAL])
    rows['revised_change_thousands'] = rows['target_month'].map(lookup['revised_change_thousands'])
    rows['revised_as_of_vintage_date'] = rows['target_month'].map(lookup['as_of_vintage_date'])
    _require(np.isfinite(rows[['prediction', ACTUAL, 'revised_change_thousands']].to_numpy(dtype=float)).all()
             and np.array_equal(rows[ACTUAL].to_numpy(), expected.to_numpy()), 'An actual is missing or frozen first-release targets disagree; no rows may be dropped.')
    rows['first_release_error'] = rows[ACTUAL] - rows['prediction']
    rows['revised_error'] = rows['revised_change_thousands'] - rows['prediction']
    return rows


def summarize_metrics(predictions):
    records = []
    for basis in ('first_release', 'revised'):
        for (model, horizon), group in predictions.groupby(['model', 'horizon'], sort=True):
            errors = group[basis + '_error'].to_numpy(dtype=float)
            records.append({'actual_basis': basis, 'model': model, 'horizon': int(horizon),
                            'n_predictions': len(group), 'mae': float(np.mean(np.abs(errors))),
                            'rmse': float(np.sqrt(np.mean(errors ** 2))),
                            'actual_version_date': group['revised_as_of_vintage_date'].iloc[0] if basis == 'revised' else '',
                            'units': 'thousands of persons'})
    return pd.DataFrame(records)


def rank_largest_errors(predictions, top_n=5):
    records = []
    for basis, actual_column in (('first_release', ACTUAL), ('revised', 'revised_change_thousands')):
        for (model, horizon), group in predictions.groupby(['model', 'horizon'], sort=True):
            group = group.copy()
            group['absolute_error'] = group[basis + '_error'].abs()
            total = float(np.square(group[basis + '_error']).sum())
            largest = group.sort_values(['absolute_error', 'target_month', 'origin_id'], ascending=[False, True, True]).head(top_n)
            for rank, row in enumerate(largest.to_dict('records'), 1):
                error = float(row[basis + '_error'])
                records.append({'actual_basis': basis, 'model': model, 'horizon': int(horizon), 'rank': rank,
                                'origin_id': row['origin_id'], 'anchor_month': row['anchor_month'],
                                'target_month': row['target_month'], 'prediction': row['prediction'],
                                'actual': row[actual_column], 'error_actual_minus_prediction': error,
                                'absolute_error': abs(error), 'squared_error': error ** 2,
                                'squared_error_share': error ** 2 / total if total else 0.})
    return pd.DataFrame(records)


def run_acceptance_checks(tables, inputs):
    records = []
    def check(name, condition):
        records.append({'check': name, 'passed': bool(condition)})
    for name, count in TABLE_COUNTS.items():
        check(name + '_row_count', len(tables[name]) == count)
    metrics = tables['test_metrics']; original = inputs['original_metrics'].set_index(['model', 'horizon'])
    for row in metrics.loc[metrics['actual_basis'].eq('first_release')].itertuples():
        expected = original.loc[(row.model, row.horizon)]
        for field in ('mae', 'rmse', 'n_predictions'):
            check('first_release_{}_h{}_{}'.format(row.model, row.horizon, field),
                  np.isclose(getattr(row, field), expected[field], rtol=1e-12, atol=1e-12))
    check('all_groups_retain_21_forecasts', metrics['n_predictions'].eq(21).all())
    nov = tables['november_forecast_check']
    check('november_status', nov['status'].eq('NOT_AVAILABLE_DRYRUN' if inputs['mode'] == 'DRYRUN'
                                            else 'VERIFIED_MANUAL_BLS_CROSSCHECK').all())
    if inputs['mode'] == 'DRYRUN':
        check('unknown_november_is_not_a_miss', nov[['actual_change_thousands', 'error_actual_minus_prediction',
                                                     'in_rmse_interval', 'in_quantile_interval']].isna().all().all())
    checks = pd.DataFrame(records)
    _require(checks['passed'].all(), 'A validation acceptance check failed: ' + str(checks.loc[~checks['passed'], 'check'].tolist()))
    return checks


def _output_paths(mode):
    _require(mode in ('DRYRUN', 'LIVE'), 'Unknown validation mode.')
    parent = TEST_DIRECTORY if mode == 'DRYRUN' else 'results'
    paths = {name: imports._path(parent + '/' + PREFIX + '_' + name + '.csv') for name in TABLE_NAMES}
    paths['metadata'] = imports._path(parent + '/' + PREFIX + '.metadata.json')
    return paths


def _output_state(paths):
    present = [path.exists() or path.is_symlink() for path in paths.values()]
    _require(not any(present) or all(present), 'Partial validation outputs exist; no files will be overwritten.')
    _require(not any(path.is_symlink() for path in paths.values()), 'Symbolic-link outputs are not accepted.')
    return 'verify' if all(present) else 'generate'


def _assert_equal_csv(saved, calculated):
    left = pd.read_csv(io.BytesIO(saved), keep_default_na=False, float_precision='round_trip')
    right = pd.read_csv(io.BytesIO(imports._csv_bytes(calculated)), keep_default_na=False, float_precision='round_trip')
    _require(left.columns.tolist() == right.columns.tolist() and left.shape == right.shape,
             'Frozen validation table structure differs.')
    for name in left:
        a, b = left[name], right[name]
        missing_a, missing_b = a.isna() | a.eq(''), b.isna() | b.eq('')
        _require(missing_a.equals(missing_b), 'Frozen validation missing positions differ: ' + name)
        declared = calculated[name].dtype
        numeric = pd.api.types.is_numeric_dtype(declared) and not pd.api.types.is_bool_dtype(declared)
        if numeric:
            numbers_a = pd.to_numeric(a.loc[~missing_a], errors='raise').to_numpy(dtype=float)
            numbers_b = pd.to_numeric(b.loc[~missing_b], errors='raise').to_numpy(dtype=float)
            equal = np.allclose(numbers_a, numbers_b, rtol=1e-12, atol=1e-12)
        else:
            equal = a.equals(b)
        _require(equal, 'Frozen validation table values differ: ' + name)


def save_or_verify(tables, inputs, *, started_at):
    provenance = inputs['provenance']; mode = inputs['mode']; paths = _output_paths(mode)
    if mode == 'LIVE':
        now = imports.check_import_window(_utc_now())
        _require(imports.RELEASE_TIME <= imports._timestamp(started_at) <= now, 'Invalid formal validation start time.')
    manifest = imports._read_signed(imports._path(provenance['manifest_path']))
    _require(mode == provenance['mode'] == manifest['mode'] and manifest == inputs['manifest'],
             'The authenticated producer mode or manifest differs.')
    _require(imports._sha(imports._json_bytes(manifest)) == provenance['manifest_sha256'], 'The producer manifest hash differs.')
    _require(set(tables) == set(TABLE_NAMES) and all('mode' in table and table['mode'].eq(mode).all()
                                                   for table in tables.values()), 'A complete mode-consistent validation table set is required.')
    _require(provenance.get('table_sha256') == {name: imports._sha(imports._csv_bytes(table))
                                               for name, table in tables.items()}, 'Validation tables differ from their producer binding.')
    if mode == 'LIVE':
        _require(provenance['confirmation_path'] is not None, 'Formal validation requires a manual confirmation.')
        raw = imports._path(provenance['confirmation_path']).read_bytes()
        _require(imports._sha(raw) == provenance['confirmation_sha256']
                 and json.loads(raw) == inputs['confirmation'], 'The authenticated manual confirmation differs.')
        november = verify_november_first_release(inputs['vintages'], manifest, inputs['confirmation'],
                                                 mode=mode, manifest_sha256=provenance['manifest_sha256'])
        _require(tables['november_forecast_check']['actual_change_thousands'].eq(november['actual_change_thousands']).all(),
                 'Published November actuals differ from the confirmed value.')
    checked = run_acceptance_checks(tables, inputs)
    checked.insert(0, 'mode', mode)
    _assert_equal_csv(imports._csv_bytes(tables['checks']), checked)
    _require(provenance['input_sha256'] == _source_hashes(provenance['input_sha256']), 'Validation inputs or code changed.')
    if _output_state(paths) == 'verify':
        metadata = imports._read_signed(paths['metadata'])
        _require(metadata['status'] == 'COMPLETE' and metadata['mode'] == mode
                 and metadata['specification'] == _specification()
                 and metadata['input_sha256'] == provenance['input_sha256']
                 and metadata['manifest_path'] == provenance['manifest_path']
                 and metadata['confirmation_path'] == provenance['confirmation_path']
                 and metadata['as_of_vintage_date'] == inputs['as_of_date']
                 and metadata['valid_post_release_validation'] == (mode == 'LIVE'), 'Frozen validation provenance or settings differ.')
        for name, table in tables.items():
            raw = paths[name].read_bytes()
            _require(imports._sha(raw) == metadata['output_sha256'][imports._relative(paths[name])], 'A frozen validation output hash differs: ' + name)
            _assert_equal_csv(raw, table)
        if metadata['environment'] != provenance['environment']:
            print('Warning: runtime versions differ; validation tables checked numerically without fitting.')
        print(mode + ': verified validation outputs; no files written.')
        return {'tables': tables, 'metadata': metadata, 'paths': paths}
    _require(provenance['environment'] == inputs['frozen_environment'], 'Generate with the fixed project virtual environment; existing outputs support verification in other environments.')
    _require(all(table['mode'].eq(mode).all() for table in tables.values()), 'Validation output modes differ.')
    content = {name: imports._csv_bytes(table) for name, table in tables.items()}
    for name, raw in content.items():
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        with paths[name].open('xb') as handle:
            handle.write(raw)
    _require(provenance['input_sha256'] == _source_hashes(provenance['input_sha256']), 'Validation inputs changed while writing; no completion marker was published.')
    completed = imports._timestamp(_utc_now())
    _require(imports._timestamp(started_at) <= completed, 'Validation generation times are reversed.')
    metadata = {'status': 'COMPLETE', 'schema_version': 1, 'mode': mode,
                'valid_post_release_validation': mode == 'LIVE', 'as_of_vintage_date': inputs['as_of_date'],
                'generation_started_at_utc': imports._timestamp(started_at).isoformat(), 'completed_at_utc': completed.isoformat(),
                'manifest_path': provenance['manifest_path'], 'manifest_sha256': provenance['manifest_sha256'],
                'confirmation_path': provenance['confirmation_path'], 'confirmation_sha256': provenance['confirmation_sha256'],
                'input_sha256': provenance['input_sha256'], 'environment': provenance['environment'],
                'specification': _specification(), 'series_exports': inputs['manifest']['series_exports'],
                'import_completed_at_utc': inputs['manifest']['completed_at_utc'],
                'manual_verified_at_utc': inputs['confirmation']['verified_at_utc'] if inputs['confirmation'] else None,
                'row_counts': {name: len(table) for name, table in tables.items()},
                'output_sha256': {imports._relative(paths[name]): imports._sha(raw) for name, raw in content.items()}}
    with paths['metadata'].open('xb') as handle:
        handle.write(imports._signed_bytes(metadata))
    print(mode + ': generated and frozen validation outputs.' + (' Exercise only; November remains unavailable.' if mode == 'DRYRUN' else ''))
    return {'tables': tables, 'metadata': metadata, 'paths': paths}


def run_validation(mode, manifest_path=None, confirmation_path=None):
    mode = mode.upper(); paths = _output_paths(mode); state = _output_state(paths)
    started = imports._timestamp(_utc_now())
    if state == 'verify':
        saved = imports._read_signed(paths['metadata'])
        for supplied, field in ((manifest_path, 'manifest_path'), (confirmation_path, 'confirmation_path')):
            _require(supplied is None or imports._relative(supplied) == saved[field], 'A different validation input was requested; no overwrite is allowed.')
        manifest_path = imports._path(saved['manifest_path'])
        confirmation_path = imports._path(saved['confirmation_path']) if saved['confirmation_path'] else None
    elif mode == 'LIVE':
        imports.check_import_window(started)
        _require(manifest_path is not None and confirmation_path is not None, 'LIVE requires --manifest and --confirmation.')
    elif manifest_path is None:
        raise ValueError('New DRYRUN validation requires --manifest from the shared offline import; no second batch is created.')
    inputs = load_validation_inputs(manifest_path, mode=mode, confirmation_path=confirmation_path)
    levels = select_payems_version(inputs['vintages'], inputs['as_of_date'])
    actuals = build_actuals(levels, inputs['targets'], mode=mode)
    november = verify_november_first_release(inputs['vintages'], inputs['manifest'], inputs['confirmation'],
                                           mode=mode, manifest_sha256=inputs['provenance']['manifest_sha256'])
    if mode == 'LIVE':
        actuals.loc[actuals['target_month'].eq('2026-11'), ACTUAL] = november['actual_change_thousands']
        actuals.loc[actuals['target_month'].eq('2026-11'), 'status'] = november['status']
    scored = rescore_test_predictions(inputs['tests'], actuals)
    tables = {'actuals': actuals, 'november_forecast_check': check_future_forecasts(inputs['future'], november),
              'recent_revisions': summarize_recent_revisions(actuals), 'test_predictions': scored,
              'test_metrics': summarize_metrics(scored), 'largest_errors': rank_largest_errors(scored)}
    tables['checks'] = run_acceptance_checks(tables, inputs)
    for table in tables.values():
        table.insert(0, 'mode', mode)
    inputs['provenance']['table_sha256'] = {name: imports._sha(imports._csv_bytes(table))
                                          for name, table in tables.items()}
    return save_or_verify(tables, inputs, started_at=started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('dryrun', 'live'), default='dryrun')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--confirmation', type=Path)
    args = parser.parse_args()
    def project_path(path):
        return None if path is None else path if path.is_absolute() else PROJECT_DIR / path
    result = run_validation(args.mode, project_path(args.manifest), project_path(args.confirmation))
    print(result['tables']['recent_revisions'][['target_month', ACTUAL, 'revised_change_thousands', 'revision_thousands']].to_string(index=False))
    print('Metadata:', imports._relative(result['paths']['metadata']))


if __name__ == '__main__':
    main()
