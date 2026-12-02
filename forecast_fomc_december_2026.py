"""Replay October or exercise December FOMC forecasting without overwriting frozen data."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import uuid

import numpy as np
import pandas as pd

import analyze_fomc as baselines
import analyze_fomc_extension as extension
from build_realtime_data import extract_features
import download_post_cutoff_data as capture
from realtime_utils import latest_nonmissing, load_vintages, select_visible_vintages


PROJECT_DIR = Path(__file__).resolve().parent
STATEMENT_TIME = capture.STATEMENT_TIME
REPLAY_TIME = pd.Timestamp('2026-10-28T14:00:00-04:00')
TABLE_NAMES = ('information', 'predictions', 'training_audit', 'sources', 'cpi_selection', 'checks')
FROZEN_FILES = (
    'data/processed/fomc_information_panel.csv', 'data/processed/vintages_long.csv',
    'data/processed/vintages_long.metadata.json', 'data/processed/realtime_data.metadata.json',
    'results/fomc_baseline_predictions.csv', 'results/fomc_analysis.metadata.json',
    'results/fomc_extension_predictions.csv', 'results/fomc_extension_training_audit.csv',
    'results/fomc_extension.metadata.json', 'analyze_fomc.py', 'analyze_fomc_extension.py',
    'realtime_utils.py', 'build_realtime_data.py', 'download_post_cutoff_data.py',
    'forecast_fomc_december_2026.py',
)


def _require(condition, message):
    capture._require(condition, message)


def _utc_now():
    return capture._utc_now()


def _hashes():
    return {name: capture._sha(capture._path(name).read_bytes()) for name in FROZEN_FILES}


def _environment():
    return {'python': platform.python_version(), **{name: version(name) for name in
            ('numpy', 'pandas', 'scipy', 'scikit-learn')}}


def _new_generation_runtime():
    _require(_environment() == {'python': '3.9.6', 'numpy': '2.0.2', 'pandas': '2.3.3',
                               'scipy': '1.13.1', 'scikit-learn': '1.6.1'},
             'Generate with the fixed project virtual environment; verification supports other versions.')


def _load_metadata(name, digest_key, *, zero_digest=False):
    raw = capture._path(name).read_bytes()
    data = json.loads(raw)
    payload = dict(data, **{digest_key: '0' * 64}) if zero_digest else {
        key: value for key, value in data.items() if key != digest_key}
    _require(raw == capture._json_bytes(data) and data[digest_key] == capture._sha(capture._json_bytes(payload)),
             'Frozen metadata content differs: ' + name)
    return data


def load_frozen_context():
    """Authenticate historical inputs and fixed model settings without running old mains."""
    before = _hashes()
    rt = _load_metadata('data/processed/realtime_data.metadata.json', 'metadata_sha256', zero_digest=True)
    _require(rt['frozen'], 'The real-time panel must be frozen.')
    for name, digest in rt['source_files'].items():
        _require(capture._sha(capture._path(name).read_bytes()) == digest, 'A frozen real-time source hash differs: ' + name)
    _require(rt['output_sha256']['fomc_information_panel.csv'] == before['data/processed/fomc_information_panel.csv'],
             'The historical FOMC panel hash differs.')
    base = _load_metadata('results/fomc_analysis.metadata.json', 'content_sha256')
    spec = _load_metadata('results/fomc_extension.metadata.json', 'metadata_payload_sha256')
    _require(base['status'] == spec['status'] == 'COMPLETE'
             and base['script_sha256'] == before['analyze_fomc.py']
             and spec['script_sha256'] == before['analyze_fomc_extension.py']
             and base['specification'] == baselines._specification()
             and spec['specification'] == extension._specification(), 'Frozen model code or settings differ.')
    for name in ('results/fomc_extension_predictions.csv', 'results/fomc_extension_training_audit.csv'):
        _require(spec['outputs'][name]['sha256'] == before[name], 'A frozen fitted artifact differs: ' + name)
    history, _, _ = extension.load_inputs()
    _require(before == _hashes(), 'A frozen source changed while loading.')
    return history, {'input_sha256': before, 'environment': _environment(),
                     'model_specification': spec['specification']}


def load_captured_snapshot(manifest_path, *, mode):
    """Use capture as availability proof, keeping unknown actual release dates null."""
    frame, manifest = capture.load_bundle(manifest_path)
    now = capture._timestamp(_utc_now())
    completed = capture._timestamp(manifest['completed_at_utc'])
    _require(manifest['mode'] == mode and completed <= now,
             'Capture mode or time is incompatible with this prediction.')
    if mode == 'LIVE':
        _require(completed < STATEMENT_TIME and
                 pd.to_datetime(frame['captured_at_utc'], utc=True).lt(STATEMENT_TIME).all(),
                 'Post-statement captures cannot be used for a live forecast.')
    else:
        _require(manifest['source_snapshot_date'] == '2026-11-21'
                 and not manifest['valid_prospective_data'], 'A clearly labelled historical exercise is required.')
    known = frame['release_datetime_et'].dropna()
    _require(known.lt(STATEMENT_TIME).all(), 'A value was released at or after the statement.')
    frame['cutoff_datetime_et'] = STATEMENT_TIME
    frame['cutoff_inclusive'] = False
    frame.attrs.update(dataset_role='realtime_snapshot', cutoff_datetime_et=STATEMENT_TIME.isoformat(),
                       cutoff_inclusive=False)
    return frame, manifest


def december_context(history, manifest):
    facts = manifest['release_facts']
    last = history.iloc[-1]
    _require(last['decision_date'] == facts['latest_policy_decision_date'] == '2026-10-28'
             and last['target_decision'] == 'Hold'
             and facts['pre_target_lower'] == last['previous_target_lower']
             and facts['pre_target_upper'] == last['previous_target_upper'],
             'The known policy history or pre-meeting target range changed.')
    return {'decision_date': '2026-12-09', 'cutoff_datetime_et': STATEMENT_TIME.isoformat(),
            'scheduled_or_emergency': 'Scheduled', 'previous_target_lower': facts['pre_target_lower'],
            'previous_target_upper': facts['pre_target_upper'], 'effective_lower_bound_flag': False,
            'is_policy_evaluation': False, 'target_decision': '', 'mode': manifest['mode'],
            'previous_decision': last['target_decision'], 'previous_decision_date': last['decision_date'],
            'decision_source_url': 'https://www.federalreserve.gov/newsevents/2026-december.htm',
            'payroll_initial_report_datetime_et': facts['payroll_report_release_datetime_et'],
            'information_captured_at_utc': manifest['completed_at_utc'],
            'source_snapshot_date': manifest['source_snapshot_date'] or ''}


def select_cpi_pair(snapshot):
    """Choose the newest available same-month year-earlier pair; never impute."""
    _require(snapshot.attrs.get('dataset_role') == 'realtime_snapshot'
             and not snapshot.duplicated(['series_id', 'observation_date']).any(), 'A valid unique snapshot is required.')
    cpi = snapshot.loc[snapshot['series_id'].eq('CPIAUCNS')].sort_values('observation_date', ascending=False)
    attempts = []
    for _, current in cpi.loc[cpi['value'].notna()].iterrows():
        _require(np.isfinite(current['value']) and current['value'] > 0, 'Invalid current CPI value.')
        previous_date = current['observation_date'] - pd.DateOffset(years=1)
        previous = cpi.loc[cpi['observation_date'].eq(previous_date)]
        reason = 'YEAR_EARLIER_UNAVAILABLE'
        if len(previous) == 1:
            row = previous.iloc[0]
            if pd.isna(row['value']):
                reason = 'YEAR_EARLIER_NOT_PUBLISHED' if row['missing_reason'] == 'NOT_PUBLISHED' else 'YEAR_EARLIER_MISSING'
            else:
                _require(np.isfinite(row['value']) and row['value'] > 0, 'Invalid year-earlier CPI value.')
                reason = 'SELECTED'
        attempts.append({'candidate_month': current['observation_date'].strftime('%Y-%m'),
                         'year_earlier_month': previous_date.strftime('%Y-%m'),
                         'selected': reason == 'SELECTED', 'reason': reason})
        if reason == 'SELECTED':
            return current, previous.iloc[0], pd.DataFrame(attempts)
    raise ValueError('No visible CPI pair has a valid same-month year-earlier denominator.')


def build_information_row(snapshot, context):
    """Apply this forecast's CPI policy in a copy and reuse the existing extractor."""
    latest_cpi = latest_nonmissing(snapshot, 'CPIAUCNS').iloc[0]
    if context['decision_date'] == '2026-12-09':
        _require(latest_cpi['observation_date'] <= pd.Timestamp('2026-10-01'),
                 'CPI for November is scheduled after the statement and cannot enter this information row.')
    cpi, _, attempts = select_cpi_pair(snapshot)
    selected = snapshot.loc[~(snapshot['series_id'].eq('CPIAUCNS') &
                              snapshot['observation_date'].gt(cpi['observation_date']))].copy()
    selected.attrs = dict(snapshot.attrs)
    anchor = latest_nonmissing(snapshot, 'PAYEMS').iloc[0]['observation_date'].strftime('%Y-%m')
    features, evidence = extract_features(selected, anchor)
    # A report's initial publication time is distinct from an unknown captured value's revision time.
    report = context.get('payroll_initial_report_datetime_et')
    if report:
        timestamp = capture._timestamp(report)
        _require(timestamp < pd.Timestamp(context['cutoff_datetime_et']), 'Payroll report is not pre-statement.')
        features['payroll_report_release_datetime_et'] = pd.Timestamp(report).isoformat()
        features['payroll_report_age_days'] = (pd.Timestamp(context['cutoff_datetime_et']) - timestamp).total_seconds() / 86400
    gap = pd.Period(latest_cpi['observation_date'], 'M').ordinal - pd.Period(cpi['observation_date'], 'M').ordinal
    row = {**features, **context, 'cpi_latest_available_month': latest_cpi['observation_date'].strftime('%Y-%m'),
           'cpi_latest_available_level': float(latest_cpi['value']), 'cpi_used_month': cpi['observation_date'].strftime('%Y-%m'),
           'cpi_fallback_applied': gap > 0, 'cpi_fallback_gap_months': gap,
           'cpi_fallback_reason': attempts.iloc[0]['reason'] if gap else ''}
    _require(np.isfinite([row[name] for name in extension.FEATURES]).all(), 'All four model features must be finite.')
    for source in evidence:
        matched = snapshot.loc[snapshot['series_id'].eq(source['series_id']) &
                               snapshot['observation_date'].eq(pd.Timestamp(source['observation_date']))].iloc[0]
        source.update(mode=context['mode'], availability_proof=source['availability_basis'],
                      captured_at_utc=matched.get('captured_at_utc', ''),
                      batch_completed_at_utc=snapshot.attrs.get('captured_completed_at_utc', ''))
    return row, pd.DataFrame(evidence), attempts


def predict_decisions(history, information):
    """Use only previous outcomes; keep the unknown current outcome out of every fit."""
    cutoff = pd.Timestamp(information['cutoff_datetime_et'])
    prior = history.loc[history['_statement_utc'] < cutoff]
    _require(len(prior) and not information['effective_lower_bound_flag'],
             'The eight-method prospective comparison requires a known non-ELB context.')
    current = pd.Series(information)
    current['_statement_utc'] = cutoff.tz_convert('UTC')
    current['previous_decision'] = prior.iloc[-1]['target_decision']
    counts = prior['target_decision'].value_counts()
    tied = [label for label in baselines.CLASSES if counts.get(label, 0) == counts.max()]
    majority = next(label for label in baselines.TIE_ORDER if label in tied)
    records, audits = {}, []
    for method in extension.METHODS:
        record = {'mode': information['mode'], 'decision_date': information['decision_date'],
                  'cutoff_datetime_et': cutoff.isoformat(), 'method': method, 'predicted_decision': '',
                  'actual_decision': '', 'n_history': len(prior), 'n_training': 0,
                  'probability_hike': np.nan, 'probability_cut': np.nan, 'probability_hold': np.nan,
                  'rule_rate': np.nan, 'pre_target_midpoint': np.nan, 'rate_gap': np.nan,
                  'raw_rule_decision': '', 'elb_override': False}
        if method in ('expanding_majority', 'previous_decision'):
            record['predicted_decision'] = majority if method == 'expanding_majority' else current['previous_decision']
            record['n_training'] = len(prior)
        elif method in extension.LOGIT_METHODS:
            noelb = method.endswith('_noelb')
            train = extension.select_training_rows(history, current, noelb=noelb)
            fitted, audit = extension._fit_one_logit(train, current, use_previous=method.startswith('logit_m2'))
            record.update(fitted, n_training=len(train))
            audits.append({'decision_date': information['decision_date'], 'method': method,
                           'cutoff_datetime_et': cutoff.isoformat(),
                           'training_scope': 'exclude_elb' if noelb else 'all', **audit})
        else:
            settings = extension._specification()['taylor']
            rstar = settings['r_star_main'] if method == 'taylor_r1' else settings['r_star_sensitivity']
            pi, u = information['cpi_yoy'], information['unrate_level']
            rate = rstar + pi + .5*(pi-settings['inflation_target']) + .5*2*(settings['u_star']-u)
            midpoint = (information['previous_target_lower'] + information['previous_target_upper'])/2
            raw, prediction = extension._taylor_action(rate, midpoint, information['effective_lower_bound_flag'])
            record.update(predicted_decision=prediction, rule_rate=rate, pre_target_midpoint=midpoint,
                          rate_gap=rate-midpoint, raw_rule_decision=raw, elb_override=raw != prediction)
        records[method] = record
    _require(len(records) == 8 and len(audits) == 4, 'All eight methods and four fits are required.')
    return pd.DataFrame(records.values()), pd.DataFrame(audits)


def _comparison(group, field, actual, expected, method=''):
    missing_actual, missing_expected = bool(pd.isna(actual)), bool(pd.isna(expected))
    if missing_actual or missing_expected:
        passed = (missing_actual or actual == '') and (missing_expected or expected == '')
    elif isinstance(expected, (float, np.floating)):
        passed = np.isclose(float(actual), float(expected), rtol=1e-12, atol=1e-12)
    else:
        passed = actual == expected
    return {'group': group, 'method': method, 'field': field, 'expected': '' if missing_expected else str(expected),
            'actual': '' if missing_actual else str(actual), 'passed': bool(passed)}


def replay_october_2026():
    """Rebuild October information and eight forecasts before joining its known truth."""
    history, provenance = load_frozen_context()
    vintages = load_vintages(PROJECT_DIR/'data/processed/vintages_long.csv',
                             PROJECT_DIR/'data/processed/vintages_long.metadata.json')
    snapshot = select_visible_vintages(vintages, REPLAY_TIME, inclusive=False)
    expected = history.loc[history['decision_date'].eq('2026-10-28')].iloc[0]
    fields = ('decision_date', 'cutoff_datetime_et', 'scheduled_or_emergency', 'previous_target_lower',
              'previous_target_upper', 'effective_lower_bound_flag', 'is_policy_evaluation', 'decision_source_url')
    context = {name: expected[name] for name in fields}
    context.update(mode='REPLAY', target_decision='')
    row, sources, cpi = build_information_row(snapshot, context)
    predictions, audit = predict_decisions(history, row)
    row['target_decision'] = expected['target_decision']
    original_columns = pd.read_csv(PROJECT_DIR/'data/processed/fomc_information_panel.csv', nrows=0).columns
    checks = [_comparison('information', name, row[name], expected[name]) for name in original_columns]
    original_predictions = pd.read_csv(PROJECT_DIR/'results/fomc_extension_predictions.csv', float_precision='round_trip')
    original_predictions = original_predictions.loc[original_predictions['decision_date'].eq('2026-10-28')].set_index('method')
    original_audit = pd.read_csv(PROJECT_DIR/'results/fomc_extension_training_audit.csv', float_precision='round_trip')
    original_audit = original_audit.loc[original_audit['decision_date'].eq('2026-10-28')].set_index('method')
    for record in predictions.to_dict('records'):
        method = record['method']
        checks.append(_comparison('prediction', 'predicted_decision', record['predicted_decision'], original_predictions.loc[method, 'predicted_decision'], method))
        if method in extension.LOGIT_METHODS:
            for name in ('probability_hike', 'probability_cut', 'probability_hold'):
                checks.append(_comparison('probability', name, record[name], original_predictions.loc[method, name], method))
    for record in audit.to_dict('records'):
        for name in original_audit.columns:
            if name in record:
                checks.append(_comparison('training_audit', name, record[name], original_audit.loc[record['method'], name], record['method']))
    checks = pd.DataFrame(checks)
    _require(checks['passed'].all(), 'October replay differs: ' + checks.loc[~checks['passed']].to_string(index=False))
    tables = {'information': pd.DataFrame([row]), 'predictions': predictions, 'training_audit': audit,
              'sources': sources, 'cpi_selection': cpi, 'checks': checks}
    return _bind_tables(tables, provenance, 'REPLAY')


def _check_live_window(now):
    timestamp = capture.check_download_window(now)
    _require(timestamp < STATEMENT_TIME, 'The 2026-12-09 14:00 ET generation deadline has passed.')


def _output_paths(mode):
    _require(mode in ('REPLAY', 'DRYRUN', 'LIVE'), 'Unknown prediction mode.')
    if mode == 'LIVE':
        paths = {name: capture._path('results/fomc_december_2026_' + name + '.csv') for name in TABLE_NAMES}
        paths['metadata'] = capture._path('results/fomc_december_2026.metadata.json')
    else:
        parent = capture.TEST_DIRECTORY + '/' + mode
        paths = {name: capture._path(parent + '/' + name + '.csv') for name in TABLE_NAMES}
        paths['metadata'] = capture._path(parent + '/forecast.metadata.json')
    return paths


def _output_state(paths):
    present = [os.path.lexists(path) for path in paths.values()]
    _require(not any(present) or all(present), 'Partial prediction outputs exist; no file will be overwritten.')
    _require(not any(path.is_symlink() for path in paths.values()), 'Symbolic-link outputs are not accepted.')
    return 'verify' if all(present) else 'generate'


def _specification():
    return {'model_settings': extension._specification(),
            'cpi_policy': 'Newest visible CPI month with a finite positive same-month year-earlier pair; no imputation. November CPI is post-statement; latest permitted month is October 2026.',
            'training': 'Frozen historical features; full-sequence previous decision; first predecessor-less row excluded from all logits.',
            'time_policy': 'Capture time and report publication time are distinct; all actual live captures and generation finish precede statement.',
            'unknown_dates': 'Captured values retain null actual revision/vintage dates; the separately evidenced initial report time supplies report age.',
            'exercise_policy': 'REPLAY and DRYRUN are never valid prospective forecasts; files are confined to the existing ignored test subtree.',
            'environment_policy': 'Fixed generation versions; existing results verified by hashes without refitting, even after the deadline.',
            'first_release_scoring': 'Separate readiness flag; current captures alone are not first-release evidence.',
            'statement_cutoff_et': STATEMENT_TIME.isoformat()}


def _bind_tables(tables, provenance, mode, manifest_path=None, manifest_sha=None):
    """Bind producer mode, table bytes and capture identity before publication."""
    for frame in tables.values():
        if 'mode' in frame:
            _require(frame['mode'].eq(mode).all(), 'Mixed producer modes are not allowed.')
        frame['mode'] = mode
    return tables, {**provenance, 'mode': mode,
                    'bundle_manifest': capture._relative(manifest_path) if manifest_path else None,
                    'bundle_manifest_sha256': manifest_sha,
                    'table_sha256': {name: capture._sha(capture._csv_bytes(frame)) for name, frame in tables.items()}}


def _forecast_tables(manifest_path, mode):
    history, provenance = load_frozen_context()
    snapshot, manifest = load_captured_snapshot(manifest_path, mode=mode)
    context = december_context(history, manifest)
    row, sources, cpi = build_information_row(snapshot, context)
    predictions, audit = predict_decisions(history, row)
    expected_anchor = '2026-10' if mode == 'DRYRUN' else '2026-11'
    invariants = [('expected_anchor', row['anchor_month'], expected_anchor),
                  ('prediction_count', len(predictions), 8), ('fit_count', len(audit), 4),
                  ('source_role_count', len(sources), 10),
                  ('all_four_features_finite', bool(np.isfinite([row[name] for name in extension.FEATURES]).all()), True)]
    for record in audit.to_dict('records'):
        invariants.append((record['method'] + '_training_n', record['n_training'],
                           72 if record['method'].endswith('_noelb') else 95))
    checks = pd.DataFrame([_comparison('invariant', name, actual, expected) for name, actual, expected in invariants])
    _require(checks['passed'].all(), 'A prospective/exercise invariant failed.')
    tables = {'information': pd.DataFrame([row]), 'predictions': predictions, 'training_audit': audit,
              'sources': sources, 'cpi_selection': cpi, 'checks': checks}
    return _bind_tables(tables, provenance, mode, manifest_path, snapshot.attrs['manifest_sha256'])


def _write_completion_marker(path, metadata, *, deadline=None):
    """Publish a new marker exclusively; retract it if the final write crosses deadline."""
    metadata = {**metadata, 'completed_at_utc': _utc_now().isoformat()}
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    linked = False
    try:
        with temporary.open('xb') as handle:
            handle.write(capture._signed_bytes(metadata))
            handle.flush()
            os.fsync(handle.fileno())
        if deadline is not None:
            _require(_utc_now() < deadline, 'The generation deadline passed during final serialization.')
        os.link(temporary, path)
        linked = True
        if deadline is not None and _utc_now() >= deadline:
            path.unlink()
            linked = False
            raise ValueError('The generation deadline passed during publication; no COMPLETE marker remains.')
        return metadata
    except Exception:
        if linked and path.exists() and path.stat().st_ino == temporary.stat().st_ino:
            path.unlink()
        raise
    finally:
        if temporary.exists():
            temporary.unlink()


def save_outputs(mode, tables, provenance, *, started_at, manifest_path=None):
    """Create only a new mode-specific bundle; recheck sources before COMPLETE."""
    if mode == 'LIVE':
        _check_live_window(started_at)
        _check_live_window(_utc_now())
    _require(mode == 'REPLAY' or manifest_path is not None,
             'A capture manifest is mandatory for LIVE and DRYRUN output.')
    _require(provenance.get('mode') == mode, 'Producer mode/provenance differs from output mode.')
    paths = _output_paths(mode)
    _require(_output_state(paths) == 'generate', 'Prediction outputs already exist.')
    _require(set(tables) == set(TABLE_NAMES), 'An expected result table is missing.')
    _require(all('mode' in frame and frame['mode'].eq(mode).all() for frame in tables.values()),
             'Input table mode differs; exercise tables cannot be relabelled.')
    _require(provenance.get('table_sha256') ==
             {name: capture._sha(capture._csv_bytes(frame)) for name, frame in tables.items()},
             'Input table bytes differ from the producer provenance.')
    _require(tables['checks']['passed'].all(), 'Not every check passed.')
    _require(provenance['input_sha256'] == _hashes(), 'An input or code hash changed before publication.')
    bundle, bundle_sha = None, None
    if manifest_path is not None:
        _, bundle = capture.load_bundle(manifest_path)
        _require(bundle['mode'] == mode, 'The captured bundle mode differs.')
        bundle_sha = capture._sha(Path(manifest_path).read_bytes())
        _require(provenance['bundle_manifest'] == capture._relative(manifest_path)
                 and provenance['bundle_manifest_sha256'] == bundle_sha, 'The capture manifest differs from producer provenance.')
    _require(capture._timestamp(started_at) <= _utc_now(), 'Generation timestamps are reversed.')
    content = {name: capture._csv_bytes(frame) for name, frame in tables.items()}
    metadata = {'status': 'COMPLETE', 'mode': mode, 'valid_prospective_forecast': mode == 'LIVE',
                'generation_started_at_utc': capture._timestamp(started_at).isoformat(),
                'statement_cutoff_et': REPLAY_TIME.isoformat() if mode == 'REPLAY' else STATEMENT_TIME.isoformat(),
                'input_sha256': provenance['input_sha256'], 'environment': provenance['environment'],
                'specification': _specification(),
                'bundle_manifest': capture._relative(manifest_path) if manifest_path else None,
                'bundle_manifest_sha256': bundle_sha,
                'capture_release_facts': bundle['release_facts'] if bundle else {},
                'information_as_of_date': bundle['source_snapshot_date'] if mode == 'DRYRUN'
                else (capture._timestamp(bundle['completed_at_utc']).tz_convert('America/New_York').strftime('%Y-%m-%d')
                      if bundle else REPLAY_TIME.strftime('%Y-%m-%d')),
                'information_as_of_utc': None if mode == 'DRYRUN' else
                (bundle['completed_at_utc'] if bundle else REPLAY_TIME.tz_convert('UTC').isoformat()),
                'capture_completed_at_utc': bundle['completed_at_utc'] if bundle else None,
                'source_snapshot_date': bundle['source_snapshot_date'] if bundle else None,
                'output_sha256': {capture._relative(paths[name]): capture._sha(value) for name, value in content.items()},
                'row_counts': {name: len(frame) for name, frame in tables.items()}}
    for name, value in content.items():
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        with paths[name].open('xb') as handle:
            handle.write(value)
    _require(provenance['input_sha256'] == _hashes(), 'An input or code changed during publication.')
    if manifest_path:
        capture.load_bundle(manifest_path)
        _require(bundle_sha == capture._sha(Path(manifest_path).read_bytes()), 'The capture manifest changed during publication.')
    if mode == 'LIVE':
        _check_live_window(_utc_now())
    metadata = _write_completion_marker(paths['metadata'], metadata,
                                         deadline=STATEMENT_TIME if mode == 'LIVE' else None)
    print(mode + ': generated exercise results; not a valid prospective forecast.' if mode != 'LIVE'
          else 'LIVE: generated and frozen prospective forecast.')
    return {'metadata': metadata, 'tables': tables, 'paths': paths}


def verify_existing_outputs(mode, manifest_path=None):
    """Verify frozen bytes and inputs without model or plotting imports or file writes."""
    paths = _output_paths(mode)
    _require(_output_state(paths) == 'verify', 'No completed prediction bundle exists.')
    metadata = capture._read_signed(paths['metadata'])
    _require(metadata['status'] == 'COMPLETE' and metadata['mode'] == mode
             and metadata['valid_prospective_forecast'] == (mode == 'LIVE')
             and metadata['specification'] == _specification()
             and metadata['input_sha256'] == _hashes(), 'Frozen forecast settings, input or code hash differs.')
    _require(mode == 'REPLAY' or bool(metadata['bundle_manifest']),
             'A capture manifest is mandatory for frozen LIVE and DRYRUN output.')
    _, provenance = load_frozen_context()
    _require(provenance['input_sha256'] == metadata['input_sha256'], 'Historical source integrity failed.')
    start, end = capture._timestamp(metadata['generation_started_at_utc']), capture._timestamp(metadata['completed_at_utc'])
    _require(start <= end, 'Invalid generation timestamps.')
    if mode == 'LIVE':
        _check_live_window(start)
        _check_live_window(end)
    if metadata['bundle_manifest']:
        recorded_path = capture._path(metadata['bundle_manifest'])
        if manifest_path:
            _require(capture._relative(manifest_path) == metadata['bundle_manifest'], 'A different capture was requested; no overwrite is allowed.')
        _, bundle = capture.load_bundle(recorded_path)
        _require(bundle['mode'] == mode
                 and capture._sha(recorded_path.read_bytes()) == metadata['bundle_manifest_sha256']
                 and capture._timestamp(bundle['completed_at_utc']) <= start, 'Frozen capture provenance differs.')
        _require(metadata['capture_completed_at_utc'] == bundle['completed_at_utc'], 'The actual capture completion differs.')
        if mode == 'DRYRUN':
            _require(metadata['information_as_of_date'] == bundle['source_snapshot_date'] == '2026-11-21'
                     and metadata['information_as_of_utc'] is None, 'The exercise source date was replaced by a copying timestamp.')
    tables = {}
    for name in TABLE_NAMES:
        raw = paths[name].read_bytes()
        _require(capture._sha(raw) == metadata['output_sha256'][capture._relative(paths[name])],
                 'A frozen prediction output hash differs: ' + name)
        table = pd.read_csv(paths[name], float_precision='round_trip')
        _require(len(table) == metadata['row_counts'][name] and table['mode'].eq(mode).all(),
                 'Output row count or exercise label differs.')
        tables[name] = table
    _require(tables['checks']['passed'].astype(str).eq('True').all(), 'A stored check failed.')
    _require(len(tables['predictions']) == 8 and len(tables['training_audit']) == 4
             and set(tables['predictions']['method']) == set(extension.METHODS), 'The forecast method set differs.')
    if _environment() != metadata['environment']:
        print('Warning: runtime versions differ; frozen results verified without refitting.')
    print(mode + ': verified existing outputs; no files written.')
    return {'metadata': metadata, 'tables': tables, 'paths': paths}


def run_forecast(mode, manifest_path=None):
    mode = mode.upper()
    paths = _output_paths(mode)
    if _output_state(paths) == 'verify':
        return verify_existing_outputs(mode, manifest_path)
    started = _utc_now()
    if mode == 'LIVE':
        _check_live_window(started)
        _require(manifest_path is not None, 'LIVE requires an explicit completed capture manifest.')
    _new_generation_runtime()
    if mode == 'REPLAY':
        _require(manifest_path is None, 'Replay must use the frozen historical vintages.')
        tables, provenance = replay_october_2026()
    else:
        if mode == 'DRYRUN' and manifest_path is None:
            manifest_path = capture.create_dryrun_bundle()
        # The actual generation begins after acquisition, with both times preserved.
        started = _utc_now()
        tables, provenance = _forecast_tables(manifest_path, mode)
    return save_outputs(mode, tables, provenance, started_at=started, manifest_path=manifest_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('replay', 'dryrun', 'live'), default='replay')
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    manifest = None
    if args.manifest:
        manifest = args.manifest if args.manifest.is_absolute() else PROJECT_DIR / args.manifest
    result = run_forecast(args.mode.upper(), manifest)
    print(result['tables']['predictions'][['mode', 'method', 'predicted_decision', 'n_training']].to_string(index=False))
    print('Metadata:', capture._relative(result['paths']['metadata']))


if __name__ == '__main__':
    main()
