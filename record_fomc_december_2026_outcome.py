"""Record a manually confirmed December FOMC outcome against eight frozen forecasts."""

import argparse
from decimal import Decimal, InvalidOperation, localcontext
import io
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import pandas as pd

import download_post_cutoff_data as imports
import forecast_fomc_december_2026 as forecast


PROJECT_DIR = Path(__file__).resolve().parent
STATEMENT_TIME = pd.Timestamp('2026-12-09T14:00:00-05:00')
DECISION_DATE = '2026-12-09'
TEST_DIRECTORY = 'test/data/processed/fomc_december_2026_outcome'
TABLE_NAMES = ('outcome', 'checks')


def _require(condition, message):
    imports._require(condition, message)


def _utc_now():
    return imports._utc_now()


def _source_hashes(names):
    return {name: imports._sha(imports._path(name).read_bytes()) for name in sorted(names)}


def _check_outcome_time(mode, verified_at=None):
    _require(mode in ('LIVE', 'DRYRUN'), 'Unknown outcome mode.')
    now = imports._timestamp(_utc_now())
    if mode == 'LIVE':
        _require(now > STATEMENT_TIME, 'Formal outcomes are forbidden until after 2026-12-09 14:00 ET.')
    if verified_at is not None:
        verified = imports._timestamp(verified_at)
        _require(verified <= now, 'The manual verification time cannot be in the future.')
        _require(mode == 'DRYRUN' or verified > STATEMENT_TIME,
                 'Manual outcome verification must be strictly after the statement.')
    return now


def _rate(value):
    _require(not isinstance(value, bool), 'A boolean is not an interest rate.')
    try:
        number = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError('An interest rate must be a finite decimal in percent.') from error
    _require(number.is_finite() and number >= 0, 'Interest rates must be finite and nonnegative.')
    return number


def _decimal_text(value):
    if value == 0:
        return '0'
    text = format(value, 'f')
    return text.rstrip('0').rstrip('.') if '.' in text else text


def load_frozen_forecast(manifest_path, *, mode):
    """Bind the explicitly supplied prediction manifest to the producer's read-only verifier."""
    _require(mode in ('LIVE', 'DRYRUN'), 'Only December LIVE or DRYRUN forecasts are accepted.')
    path = imports._path(imports._relative(manifest_path))
    paths = forecast._output_paths(mode)
    _require(path == paths['metadata'], 'Specify the prediction forecast manifest, not an import or replay manifest.')
    metadata = imports._read_signed(path)
    digest = imports._sha(imports._json_bytes(metadata))
    verified = forecast.verify_existing_outputs(mode)
    _require(verified['paths']['metadata'] == path and verified['metadata'] == metadata,
             'The supplied forecast manifest differs from the verified manifest.')
    _require(metadata['status'] == 'COMPLETE' and metadata['mode'] == mode
             and metadata['valid_prospective_forecast'] == (mode == 'LIVE')
             and imports._timestamp(metadata['statement_cutoff_et']) == STATEMENT_TIME,
             'A completed December forecast with the correct mode is required.')
    start, end = (imports._timestamp(metadata[key]) for key in ('generation_started_at_utc', 'completed_at_utc'))
    _require(start <= end <= imports._timestamp(_utc_now()), 'Invalid or future forecast generation times.')
    _require(mode == 'DRYRUN' or end < STATEMENT_TIME, 'The formal forecast was not completed before the statement.')
    expected = dict(metadata['input_sha256'])
    def pin(name, value):
        _require(name not in expected or expected[name] == value, 'Authenticated source hashes disagree: ' + name)
        expected[name] = value
    _require(set(metadata['output_sha256']) == {imports._relative(paths[name]) for name in forecast.TABLE_NAMES},
             'The frozen forecast artifact set differs.')
    for name, value in metadata['output_sha256'].items():
        pin(name, value)
    pin(imports._relative(path), digest)
    if metadata['bundle_manifest']:
        bundle_path = imports._path(metadata['bundle_manifest'])
        bundle = imports._read_signed(bundle_path)
        _require(imports._sha(imports._json_bytes(bundle)) == metadata['bundle_manifest_sha256'], 'The data-import manifest hash differs.')
        pin(metadata['bundle_manifest'], metadata['bundle_manifest_sha256'])
        for name, value in bundle['files'].items():
            pin(bundle['bundle_directory'] + '/' + name, value)
        for name, value in bundle['base_sources'].items():
            pin(name, value)
    pin(Path(__file__).name, imports._sha(Path(__file__).read_bytes()))
    def read(name):
        relative = imports._relative(paths[name]); raw = paths[name].read_bytes()
        _require(imports._sha(raw) == expected[relative], 'A forecast CSV changed after authentication: ' + name)
        return pd.read_csv(io.BytesIO(raw), keep_default_na=False, float_precision='round_trip')
    predictions, information = read('predictions'), read('information')
    _require(len(predictions) == 8 and not predictions['method'].duplicated().any()
             and set(predictions['method']) == set(forecast.extension.METHODS)
             and predictions['predicted_decision'].isin(forecast.baselines.CLASSES).all()
             and predictions['actual_decision'].eq('').all(), 'Eight unique forecasts without known actual outcomes are required.')
    for frame in (predictions, information):
        _require(frame['mode'].eq(mode).all() and frame['decision_date'].eq(DECISION_DATE).all()
                 and pd.to_datetime(frame['cutoff_datetime_et'], utc=True).eq(STATEMENT_TIME).all(),
                 'Forecast meeting, mode or cutoff differs.')
    _require(len(information) == 1 and information['target_decision'].eq('').all(), 'One pre-meeting information row is required.')
    _require(_source_hashes(expected) == expected, 'A forecast source hash changed during reading.')
    return {'mode': mode, 'metadata': metadata, 'manifest_path': imports._relative(path),
            'manifest_sha256': digest, 'predictions': predictions, 'information': information,
            'input_sha256': expected}


def load_outcome_confirmation(path, frozen, *, mode):
    """Read an independently filled confirmation; its hash covers the exact parsed bytes."""
    path = imports._path(imports._relative(path)); raw = path.read_bytes(); data = json.loads(raw, parse_float=Decimal)
    required = {'schema_version', 'forecast_manifest_sha256', 'decision_date', 'actual_decision',
                'new_target_lower', 'new_target_upper', 'target_units', 'statement_url',
                'verified_at_utc', 'is_simulated'}
    _require(isinstance(data, dict) and required.issubset(data), 'Outcome confirmation fields are incomplete.')
    _require(type(data['schema_version']) is int and data['schema_version'] == 1
             and data['forecast_manifest_sha256'] == frozen['manifest_sha256']
             and data['decision_date'] == DECISION_DATE and data['actual_decision'] in forecast.baselines.CLASSES
             and data['target_units'] == 'percent' and frozen['mode'] == mode
             and type(data['is_simulated']) is bool and data['is_simulated'] == (mode == 'DRYRUN'),
             'Confirmation identity, class, units or simulation mode differs.')
    url = urlsplit(data['statement_url'])
    _require(url.scheme == 'https' and url.hostname in ('federalreserve.gov', 'www.federalreserve.gov')
             and url.username is None and url.password is None and url.port in (None, 443)
             and url.path not in ('', '/'), 'Use a full HTTPS Federal Reserve statement URL; no page is fetched.')
    if mode == 'LIVE':
        meeting = DECISION_DATE.replace('-', '')
        _require(url.path in ('/newsevents/pressreleases/monetary' + meeting + 'a.htm',
                              '/newsevents/pressreleases/files/monetary' + meeting + 'a1.pdf'),
                 'Formal confirmation requires the dated December 9 monetary statement, not a generic Fed page.')
    commit = data.get('forecast_commit')
    _require(commit is None or (isinstance(commit, str) and re.fullmatch(r'[0-9a-fA-F]{7,40}', commit)),
             'An optional commit reference must be a hexadecimal identifier; it is not remotely verified.')
    _check_outcome_time(mode, data['verified_at_utc'])
    return {'data': data, 'path': imports._relative(path), 'sha256': imports._sha(raw)}


def validate_outcome(previous_lower, previous_upper, confirmation):
    """Classify a parallel target-range move exactly, without rounding or a fixed step size."""
    low, high = _rate(previous_lower), _rate(previous_upper)
    new_low, new_high = _rate(confirmation['new_target_lower']), _rate(confirmation['new_target_upper'])
    _require(low < high and new_low < new_high, 'Target intervals must have ordered, distinct endpoints.')
    rates = (low, high, new_low, new_high)
    precision = max(28, max(value.adjusted() for value in rates) - min(value.as_tuple().exponent for value in rates) + 6)
    _require(precision <= 1000, 'Unsupported interest-rate precision or magnitude; review the entered values.')
    with localcontext() as context:
        context.prec = precision
        change = new_low - low
        _require(change == new_high - high, 'Target endpoints must move in parallel; review a changed interval width.')
        actual = 'Hike' if change > 0 else 'Cut' if change < 0 else 'Hold'
        _require(confirmation['actual_decision'] == actual, 'The manually stated decision contradicts the target-range change.')
        return {'actual_decision': actual, 'pre_target_lower': _decimal_text(low), 'pre_target_upper': _decimal_text(high),
                'new_target_lower': _decimal_text(new_low), 'new_target_upper': _decimal_text(new_high),
                'target_change_bp': _decimal_text(change * 100)}


def compare_predictions(frozen, confirmed, outcome, *, mode):
    _require(frozen['mode'] == mode and confirmed['data']['is_simulated'] == (mode == 'DRYRUN'), 'Outcome producer modes differ.')
    rows = frozen['predictions'][['method', 'predicted_decision']].copy()
    rows.insert(0, 'mode', mode); rows.insert(1, 'is_simulated', mode == 'DRYRUN')
    rows['decision_date'] = DECISION_DATE
    for name, value in outcome.items():
        rows[name] = value
    rows['is_correct'] = rows['predicted_decision'].eq(rows['actual_decision'])
    rows['statement_url'] = confirmed['data']['statement_url']
    rows['verified_at_utc'] = imports._timestamp(confirmed['data']['verified_at_utc']).isoformat()
    rows['forecast_manifest_sha256'] = frozen['manifest_sha256']
    rows['forecast_generation_completed_at_utc'] = frozen['metadata']['completed_at_utc']
    return rows


def _load_inputs(mode, manifest_path, confirmation_path):
    _check_outcome_time(mode)
    frozen = load_frozen_forecast(manifest_path, mode=mode)
    confirmed = load_outcome_confirmation(confirmation_path, frozen, mode=mode)
    before = frozen['information'].iloc[0]
    actual = validate_outcome(before['previous_target_lower'], before['previous_target_upper'], confirmed['data'])
    hashes = {**frozen['input_sha256'], confirmed['path']: confirmed['sha256']}
    _require(_source_hashes(hashes) == hashes, 'An outcome input hash changed after parsing.')
    return {'mode': mode, 'forecast': frozen, 'confirmation': confirmed, 'outcome': actual,
            'input_sha256': hashes}


def run_acceptance_checks(rows, inputs):
    frozen, confirmed, actual = inputs['forecast'], inputs['confirmation'], inputs['outcome']
    records = []
    def check(name, value):
        records.append({'mode': inputs['mode'], 'check': name, 'passed': bool(value)})
    check('eight_unique_methods', len(rows) == 8 and not rows['method'].duplicated().any()
          and set(rows['method']) == set(forecast.extension.METHODS))
    check('predictions_unchanged', rows[['method', 'predicted_decision']].equals(frozen['predictions'][['method', 'predicted_decision']]))
    check('actual_matches_confirmation', rows['actual_decision'].eq(confirmed['data']['actual_decision']).all())
    check('correctness_is_exact', rows['is_correct'].eq(rows['predicted_decision'].eq(rows['actual_decision'])).all())
    check('meeting_date', rows['decision_date'].eq(DECISION_DATE).all())
    check('mode_and_simulation_label', rows['mode'].eq(inputs['mode']).all() and rows['is_simulated'].eq(inputs['mode'] == 'DRYRUN').all())
    check('target_interval_and_change', all(rows[name].eq(value).all() for name, value in actual.items()))
    check('forecast_manifest_binding', rows['forecast_manifest_sha256'].eq(frozen['manifest_sha256']).all())
    _check_outcome_time(inputs['mode'], confirmed['data']['verified_at_utc'])
    check('mode_specific_time_checks', True)
    checks = pd.DataFrame(records)
    _require(checks['passed'].all(), 'An outcome acceptance check failed.')
    return checks


def _specification():
    return {'decision_date': DECISION_DATE, 'statement_datetime_et': STATEMENT_TIME.isoformat(),
            'actual_source': 'Manual Federal Reserve statement confirmation; no statement is fetched or parsed.',
            'rate_units': 'percent; exact Decimal comparison; parallel changes; no fixed step size',
            'statement_url': 'LIVE requires the meeting-dated monetary statement HTML or statement PDF path; no page content is fetched.',
            'evaluation': 'Per-method correctness for one meeting; no population accuracy claim or refitting',
            'simulation': 'DRYRUN source and confirmation required; never a valid actual outcome',
            'verification': 'Strict input/output hashes and deterministic table bytes; existing outputs are never rewritten',
            'push_evidence': 'Optional user-provided commit reference; not remotely checked offline'}


def _output_paths(mode, forecast_sha, confirmation_sha):
    parent = 'results' if mode == 'LIVE' else TEST_DIRECTORY + '/' + forecast_sha[:12] + '/' + confirmation_sha[:12]
    prefix = parent + '/fomc_december_2026_outcome'
    return {'outcome': imports._path(prefix + '.csv'), 'checks': imports._path(prefix + '_checks.csv'),
            'metadata': imports._path(prefix + '.metadata.json')}


def _output_state(paths):
    present = [path.exists() or path.is_symlink() for path in paths.values()]
    _require(not any(present) or all(present), 'Partial outcome outputs exist; nothing will be overwritten.')
    _require(not any(path.is_symlink() for path in paths.values()), 'Symbolic-link outputs are not accepted.')
    return 'verify' if all(present) else 'generate'


def _metadata_fields(inputs, tables, paths, content):
    mode = inputs['mode']; frozen = inputs['forecast']; confirmed = inputs['confirmation']
    return {'status': 'COMPLETE', 'schema_version': 1, 'mode': mode, 'valid_post_release_outcome': mode == 'LIVE',
            'environment': dict(forecast.GENERATION_ENVIRONMENT), 'specification': _specification(),
            'input_sha256': inputs['input_sha256'], 'forecast_manifest': frozen['manifest_path'],
            'forecast_manifest_sha256': frozen['manifest_sha256'], 'confirmation_path': confirmed['path'],
            'confirmation_sha256': confirmed['sha256'], 'forecast_generation_completed_at_utc': frozen['metadata']['completed_at_utc'],
            'statement_datetime_et': STATEMENT_TIME.isoformat(),
            'manual_verified_at_utc': imports._timestamp(confirmed['data']['verified_at_utc']).isoformat(),
            'verification_basis': 'SIMULATED_CONFIRMATION' if mode == 'DRYRUN' else 'MANUAL_FED_STATEMENT_CONFIRMATION',
            'forecast_commit': confirmed['data'].get('forecast_commit'), 'push_verification': 'NOT_CHECKED_OFFLINE',
            'row_counts': {name: len(table) for name, table in tables.items()},
            'output_sha256': {imports._relative(paths[name]): imports._sha(raw) for name, raw in content.items()}}


def save_or_verify(tables, inputs, *, started_at):
    """Reauthenticate producer inputs and rebuild expected tables before any exclusive write."""
    mode = inputs['mode']; _check_outcome_time(mode)
    _require(set(tables) == set(TABLE_NAMES), 'A complete outcome table set is required.')
    fresh = _load_inputs(mode, imports._path(inputs['forecast']['manifest_path']), imports._path(inputs['confirmation']['path']))
    _require(fresh['input_sha256'] == inputs['input_sha256'], 'Outcome producer provenance changed.')
    rows = compare_predictions(fresh['forecast'], fresh['confirmation'], fresh['outcome'], mode=mode)
    expected = {'outcome': rows, 'checks': run_acceptance_checks(rows, fresh)}
    content = {name: imports._csv_bytes(table) for name, table in tables.items()}
    _require(content == {name: imports._csv_bytes(table) for name, table in expected.items()}
             and inputs.get('table_sha256') == {name: imports._sha(raw) for name, raw in content.items()},
             'Outcome tables differ from their authenticated producer binding.')
    paths = _output_paths(mode, fresh['forecast']['manifest_sha256'], fresh['confirmation']['sha256'])
    fields = _metadata_fields(fresh, tables, paths, content)
    if _output_state(paths) == 'verify':
        metadata = imports._read_signed(paths['metadata'])
        _require(set(metadata) == set(fields) | {'generation_started_at_utc', 'completed_at_utc', 'content_sha256'}
                 and all(metadata[name] == value for name, value in fields.items()),
                 'Frozen outcome provenance or settings differ.')
        for name, raw in content.items():
            saved = paths[name].read_bytes()
            _require(imports._sha(saved) == metadata['output_sha256'][imports._relative(paths[name])]
                     and saved == raw and metadata['row_counts'][name] == len(tables[name]), 'A frozen outcome output differs: ' + name)
        start, end = imports._timestamp(metadata['generation_started_at_utc']), imports._timestamp(metadata['completed_at_utc'])
        _require(imports._timestamp(fields['manual_verified_at_utc']) <= start <= end <= imports._timestamp(_utc_now())
                 and imports._timestamp(fields['forecast_generation_completed_at_utc']) <= start,
                 'Frozen outcome generation timestamps are invalid.')
        _require(mode == 'DRYRUN' or start > STATEMENT_TIME, 'The formal outcome was recorded before publication.')
        if metadata['environment'] != forecast._environment():
            print('Warning: runtime versions differ; frozen outcome verified without fitting.')
        print(mode + ': verified outcome outputs; no files written.')
        return {'tables': tables, 'metadata': metadata, 'paths': paths}
    _require(forecast._environment() == forecast.GENERATION_ENVIRONMENT, 'Generate with the fixed project virtual environment.')
    started = imports._timestamp(started_at); now = _check_outcome_time(mode, fresh['confirmation']['data']['verified_at_utc'])
    _require(imports._timestamp(fresh['confirmation']['data']['verified_at_utc']) <= started <= now,
             'Confirmation must precede outcome recording; generation times are reversed.')
    _require(mode == 'DRYRUN' or started > STATEMENT_TIME, 'Formal outcome recording started too early.')
    for name, raw in content.items():
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        with paths[name].open('xb') as handle:
            handle.write(raw)
    _require(_source_hashes(fresh['input_sha256']) == fresh['input_sha256'], 'An input changed during publication; no completion marker was published.')
    _check_outcome_time(mode, fresh['confirmation']['data']['verified_at_utc'])
    metadata = {**fields, 'generation_started_at_utc': started.isoformat()}
    metadata = forecast._write_completion_marker(paths['metadata'], metadata)
    print(mode + ': generated and frozen outcome comparisons.' + (' SIMULATED; not an actual FOMC outcome.' if mode == 'DRYRUN' else ''))
    return {'tables': tables, 'metadata': metadata, 'paths': paths}


def run_outcome(mode, manifest_path, confirmation_path):
    mode = mode.upper(); started = _check_outcome_time(mode)
    inputs = _load_inputs(mode, manifest_path, confirmation_path)
    rows = compare_predictions(inputs['forecast'], inputs['confirmation'], inputs['outcome'], mode=mode)
    tables = {'outcome': rows, 'checks': run_acceptance_checks(rows, inputs)}
    inputs['table_sha256'] = {name: imports._sha(imports._csv_bytes(table)) for name, table in tables.items()}
    return save_or_verify(tables, inputs, started_at=started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('dryrun', 'live'), default='dryrun')
    parser.add_argument('--forecast-manifest', type=Path, required=True)
    parser.add_argument('--confirmation', type=Path, required=True)
    args = parser.parse_args()
    def project_path(path):
        return path if path.is_absolute() else PROJECT_DIR / path
    result = run_outcome(args.mode, project_path(args.forecast_manifest), project_path(args.confirmation))
    print(result['tables']['outcome'][['mode', 'method', 'predicted_decision', 'actual_decision', 'is_correct']].to_string(index=False))
    print('Metadata:', imports._relative(result['paths']['metadata']))


if __name__ == '__main__':
    main()
