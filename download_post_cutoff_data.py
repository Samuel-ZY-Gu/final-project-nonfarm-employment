"""Import manually saved ALFRED vintages and a BLS PDF; never access the network."""

import argparse
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import uuid
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from clean_macro import clean_vintage_series
from realtime_utils import load_vintages


PROJECT_DIR = Path(__file__).resolve().parent
TEST_DIRECTORY = 'test/data/processed/fomc_december_2026_manual_vintages'
SERIES = ('PAYEMS', 'UNRATE', 'ICSA', 'CPIAUCNS')
RELEASE_TIME = pd.Timestamp('2026-12-04T08:30:00-05:00')
STATEMENT_TIME = pd.Timestamp('2026-12-09T14:00:00-05:00')
EMPLOYMENT_SCHEDULE_URL = 'https://www.bls.gov/schedule/2026/12_sched_list.htm'
BASE_SOURCES = ('data/manifests/release_calendar.csv', 'clean_macro.py',
                'data/processed/fomc_information_panel.csv')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _utc_now():
    return pd.Timestamp.now(tz='UTC')


def _timestamp(value):
    stamp = pd.Timestamp(value)
    _require(not pd.isna(stamp) and stamp.tzinfo is not None, 'A time-zone-aware timestamp is required.')
    return stamp.tz_convert('UTC')


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def _signed_bytes(value):
    return _json_bytes({**value, 'content_sha256': _sha(_json_bytes(value))})


def _read_signed(path):
    raw = Path(path).read_bytes()
    value = json.loads(raw)
    payload = {key: item for key, item in value.items() if key != 'content_sha256'}
    _require(raw == _json_bytes(value) and value.get('content_sha256') == _sha(_json_bytes(payload)),
             'Metadata content hash or canonical bytes differ.')
    return value


def _relative(path):
    path = Path(path)
    _require(not path.is_symlink(), 'Symbolic-link artifacts are not accepted.')
    return path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix()


def _path(relative):
    candidate = Path(relative)
    _require(not candidate.is_absolute() and '..' not in candidate.parts,
             'Artifact paths must be relative to the project root.')
    result = PROJECT_DIR / candidate
    _require(not any(parent.is_symlink() for parent in (result,) + tuple(result.parents)
                     if parent != PROJECT_DIR.parent), 'Symbolic-link artifact paths are not accepted.')
    result.resolve().relative_to(PROJECT_DIR.resolve())
    return result


def _csv_bytes(frame):
    return frame.to_csv(index=False, float_format='%.17g', lineterminator='\n').encode('utf-8')


def check_import_window(now=None):
    """Reject formal imports before the employment release, without creating files."""
    now = _timestamp(_utc_now() if now is None else now)
    _require(now >= RELEASE_TIME, 'LIVE import is forbidden before 2026-12-04 08:30 ET.')
    return now


def parse_export_header(content, series_id, *, mode='DRYRUN', now=None):
    """Read the paired README timestamp as US Central time, retaining minute precision."""
    _require(mode in ('LIVE', 'DRYRUN') and series_id in SERIES, 'Unknown mode or series.')
    text = content.decode('utf-8-sig')
    identity = re.search(r'^Series ID:\s*(\S+)\s*$', text, re.M)
    output = re.search(r'^Output Format:\s*(.+)$', text, re.M)
    created = re.search(r'^File Created:\s*(\d{4}-\d{2}-\d{2} \d{1,2}:\d{2} [AP]M) (CST|CDT)\s*$', text, re.M)
    _require(identity is not None and identity.group(1) == series_id, 'README series identity differs: ' + series_id)
    _require(output is not None and output.group(1).strip() == 'Observations by Real-Time Period',
             'Expected Observations by Real-Time Period: ' + series_id)
    _require(created is not None, 'Missing or unsupported File Created timestamp: ' + series_id)
    central = datetime.strptime(created.group(1), '%Y-%m-%d %I:%M %p').replace(tzinfo=ZoneInfo('America/Chicago'))
    _require(central.tzname() == created.group(2), 'File Created CST/CDT label disagrees with US daylight saving time.')
    stamp = pd.Timestamp(central)
    _require(stamp <= _timestamp(_utc_now() if now is None else now), 'File Created cannot be in the future.')
    if mode == 'LIVE':
        _require(stamp > RELEASE_TIME, 'File Created must be strictly after 2026-12-04 08:30 ET.')
    return {'series_id': series_id, 'output_format': output.group(1).strip(),
            'file_created_text': created.group(1) + ' ' + created.group(2),
            'file_created_central': stamp.isoformat(),
            'file_created_et': stamp.tz_convert('America/New_York').isoformat(),
            'file_created_utc': stamp.tz_convert('UTC').isoformat(), 'precision': 'minute',
            'file_created_exclusive_upper_bound_utc': (stamp + pd.Timedelta(minutes=1)).tz_convert('UTC').isoformat(),
            'time_interpretation': 'US Central export time; not an observation release timestamp.'}


def _read_exports(input_directory, *, mode, now):
    folder = Path(input_directory)
    _require(folder.is_dir() and not folder.is_symlink(), 'A regular manual-input directory is required.')
    raw, frames, headers, sources = {}, {}, {}, {}
    for sid in SERIES:
        for suffix in ('_vintages.csv', '_README.txt'):
            name = sid + suffix
            path = folder / name
            _require(path.is_file() and not path.is_symlink(), 'Required manual input is missing: ' + name)
            raw['raw/' + name], sources['raw/' + name] = path.read_bytes(), path
        headers[sid] = parse_export_header(raw['raw/' + sid + '_README.txt'], sid, mode=mode, now=now)
        frame = pd.read_csv(io.BytesIO(raw['raw/' + sid + '_vintages.csv']),
                            encoding='utf-8-sig', keep_default_na=False, float_precision='round_trip')
        _require(list(frame.columns) == ['period_start_date', sid, 'realtime_start_date', 'realtime_end_date'],
                 'Unexpected vintage CSV columns: ' + sid)
        frame.columns = ['observation_date', 'value', 'vintage_start_date', 'vintage_end_date']
        frame.insert(0, 'series_id', sid)
        frame['value'] = pd.to_numeric(frame['value'].replace({'': np.nan, '.': np.nan}), errors='raise')
        for column in ('observation_date', 'vintage_start_date'):
            dates = pd.to_datetime(frame[column], format='%Y-%m-%d', errors='raise')
            _require(not frame.empty and dates.notna().all()
                     and dates.le(pd.Timestamp(headers[sid]['file_created_et'][:10])).all(),
                     'Missing dates or dates after File Created: ' + sid)
        frames[sid] = frame
    expected_anchor = '2026-11-01' if mode == 'LIVE' else '2026-10-01'
    for sid in ('PAYEMS', 'UNRATE'):
        dates = frames[sid].loc[frames[sid]['value'].notna(), 'observation_date']
        _require(dates.max() == expected_anchor, sid + ' has not reached the required anchor ' + expected_anchor)
    return raw, frames, headers, sources


def build_release_calendar(frames, bundle_directory):
    """Reuse verified historical evidence; new vintage dates never imply an 08:30 release."""
    old = pd.read_csv(_path('data/manifests/release_calendar.csv'), keep_default_na=False,
                      float_precision='round_trip')
    keys = ['series_id', 'observation_date', 'vintage_start_date']
    old = old.loc[old['vintage_start_date'].ne('')]
    _require(not old.duplicated(keys).any(), 'Historical release calendar keys are duplicated.')
    lookup = {tuple(row[key] for key in keys): row for row in old.to_dict('records')}
    incoming_keys = {tuple(row[key] for key in keys)
                     for frame in frames.values() for row in frame.to_dict('records')}
    missing = set(lookup) - incoming_keys
    _require(not missing, 'Manual exports omit frozen historical version keys: ' + str(sorted(missing)[:3]))
    records = []
    for sid, frame in frames.items():
        for row in frame.to_dict('records'):
            key = tuple(row[name] for name in keys)
            if key in lookup:
                event = lookup[key].copy()
                old_value = float(event['value']) if event['value'] not in ('', '.') else np.nan
                _require((pd.isna(old_value) and pd.isna(row['value'])) or old_value == row['value'],
                         'A historical vintage value differs: ' + str(key))
                _require(event['vintage_end_date'] == '' or event['vintage_end_date'] == row['vintage_end_date'],
                         'A closed historical interval end differs: ' + str(key))
                # An open historical interval can close when a newly downloaded revision appears.
                event['vintage_end_date'] = row['vintage_end_date']
            else:
                event = {name: '' for name in old.columns}
                event.update(row, event_type='ALFRED_DATE_ONLY', release_date=row['vintage_start_date'],
                             release_datetime_et='', verification_status='PARTIAL',
                             source_url='https://alfred.stlouisfed.org/series?seid=' + sid,
                             evidence_file=bundle_directory + '/raw/' + sid + '_vintages.csv')
            records.append(event)
    return pd.DataFrame(records, columns=old.columns)


def _first_release_candidate(vintages):
    """Save a date-only November target candidate; do not certify same-day initial prints."""
    jobs = vintages.loc[vintages['series_id'].eq('PAYEMS') & vintages['value'].notna()]
    target = jobs.loc[jobs['observation_date'].eq(pd.Timestamp('2026-11-01'))].sort_values('vintage_start')
    value, date = None, ''
    if not target.empty:
        first = target.iloc[0]
        previous = jobs.loc[jobs['observation_date'].eq(pd.Timestamp('2026-10-01'))
                            & jobs['vintage_start'].le(first['vintage_start'])].sort_values('vintage_start')
        _require(not previous.empty, 'The November vintage lacks its previous-month payroll level.')
        value, date = float(first['value'] - previous.iloc[-1]['value']), first['vintage_start'].strftime('%Y-%m-%d')
    return {'target_month': '2026-11', 'first_vintage_date': date, 'payroll_change_candidate': value,
            'status': 'ALFRED_DATE_ONLY_CANDIDATE' if date else 'MISSING',
            'initial_0830_print_verified': False,
            'note': 'The PDF is not parsed. A vintage date cannot distinguish same-day corrections; verify before scoring.'}


def import_manual_bundle(input_directory, *, bls_pdf, mode='LIVE'):
    """Create one immutable batch containing original exports, calendar evidence and clean vintages."""
    _require(mode in ('LIVE', 'DRYRUN'), 'Unknown import mode.')
    started = _timestamp(_utc_now())
    if mode == 'LIVE':
        check_import_window(started)
    raw, frames, headers, sources = _read_exports(input_directory, mode=mode, now=started)
    pdf = Path(bls_pdf)
    _require(pdf.is_file() and not pdf.is_symlink() and pdf.suffix.lower() == '.pdf', 'A regular BLS PDF is required.')
    pdf_bytes = pdf.read_bytes()
    _require(pdf_bytes.startswith(b'%PDF-'), 'The BLS evidence must be a PDF file; its content is not parsed.')
    pdf_name = 'evidence/' + pdf.name
    pdf_record = {'filename': pdf.name, 'sha256': _sha(pdf_bytes), 'content_status': 'NOT_PARSED',
                  'source_saved_at_utc': pd.Timestamp(pdf.stat().st_mtime_ns, unit='ns', tz='UTC').isoformat(),
                  'imported_at_utc': started.isoformat(),
                  'saved_time_basis': 'Source filesystem mtime; not verified official publication time.'}
    parent = TEST_DIRECTORY + '/bundles' if mode == 'DRYRUN' else 'data/post_cutoff'
    relative = parent + '/' + mode + '_' + started.strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:12]
    folder = _path(relative)
    calendar = build_release_calendar(frames, relative)
    cleaned, quality = [], []
    for sid in SERIES:
        data, check = clean_vintage_series(sources['raw/' + sid + '_vintages.csv'], sid, calendar)
        _require(check['source_sha256'] == _sha(raw['raw/' + sid + '_vintages.csv']), 'An input changed during validation.')
        cleaned.append(data)
        quality.append(check)
    vintages = pd.concat(cleaned, ignore_index=True).sort_values(
        ['series_id', 'observation_date', 'vintage_start'], ignore_index=True)
    _require(vintages.loc[vintages['series_id'].eq('CPIAUCNS'), 'value'].dropna().gt(0).all(), 'CPI must be positive.')
    for name, source in sources.items():
        _require(_sha(source.read_bytes()) == _sha(raw[name]), 'A manual input changed during validation.')
    _require(_sha(pdf.read_bytes()) == pdf_record['sha256'], 'The BLS PDF changed during validation.')
    candidate = _first_release_candidate(vintages)
    jobs = vintages.loc[vintages['series_id'].eq('PAYEMS') & vintages['value'].notna()]
    latest = jobs.sort_values(['observation_date', 'vintage_start']).iloc[-1]
    history = pd.read_csv(_path('data/processed/fomc_information_panel.csv'))
    last = history.iloc[-1]
    _require(last['decision_date'] == '2026-10-28' and last['target_decision'] == 'Hold', 'Frozen policy history differs.')
    facts = {'anchor_month': latest['observation_date'].strftime('%Y-%m'),
             'payroll_report_release_datetime_et': latest['release_datetime_et'] or None,
             'latest_policy_decision_date': str(last['decision_date']),
             'pre_target_lower': float(last['previous_target_lower']), 'pre_target_upper': float(last['previous_target_upper']),
             'policy_basis': 'Frozen 96-meeting history; no new policy statement was downloaded.'}
    normalized = _csv_bytes(vintages)
    payloads = {**raw, pdf_name: pdf_bytes, 'release_calendar.csv': _csv_bytes(calendar),
                'vintages_long.csv': normalized,
                'vintages_long.metadata.json': _json_bytes({'dataset_role': 'historical_vintages', 'rows': len(vintages),
                    'output_sha256': _sha(normalized),
                    'release_time_policy': 'Retain historical evidence; new dates have no invented intraday times.'}),
                'quality_checks.csv': _csv_bytes(pd.DataFrame(quality)),
                'first_release_candidate.csv': _csv_bytes(pd.DataFrame([candidate])),
                'import_log.csv': _csv_bytes(pd.DataFrame([{**headers[sid], 'mode': mode,
                    'csv_sha256': _sha(raw['raw/' + sid + '_vintages.csv']),
                    'readme_sha256': _sha(raw['raw/' + sid + '_README.txt'])} for sid in SERIES]))}
    base_hashes = {name: _sha(_path(name).read_bytes()) for name in BASE_SOURCES}
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.mkdir(exist_ok=False)
    for name, content in payloads.items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write(content)
    load_vintages(folder / 'vintages_long.csv', folder / 'vintages_long.metadata.json')
    finished = _timestamp(_utc_now())
    _require(started <= finished, 'Import timestamps are reversed.')
    _require(base_hashes == {name: _sha(_path(name).read_bytes()) for name in BASE_SOURCES}, 'Historical sources changed.')
    unknown = vintages['vintage_start'].eq(pd.Timestamp('2026-12-09')) & vintages['release_datetime_et'].eq('') & vintages['value'].notna()
    before_statement = finished < STATEMENT_TIME and all(
        _timestamp(header['file_created_exclusive_upper_bound_utc']) <= STATEMENT_TIME for header in headers.values())
    manifest = {'status': 'COMPLETE', 'schema_version': 2, 'mode': mode, 'dataset_role': 'historical_vintages',
                'acquisition_method': 'MANUAL_ALFRED_IMPORT', 'bundle_directory': relative,
                'started_at_utc': started.isoformat(), 'completed_at_utc': finished.isoformat(),
                'series_exports': headers, 'source_snapshot_date': max(h['file_created_et'][:10] for h in headers.values()),
                'expected_anchor': facts['anchor_month'], 'rows': len(vintages),
                'valid_prospective_data': mode == 'LIVE' and before_statement,
                'forecast_ready': mode == 'DRYRUN' or (before_statement and not unknown.any()),
                'same_day_unknown_release_times': int(unknown.sum()), 'release_facts': facts,
                'first_release_scoring_ready': False, 'bls_pdf': pdf_record,
                'employment_schedule_source_url': EMPLOYMENT_SCHEDULE_URL,
                'files': {name: _sha(content) for name, content in payloads.items()},
                'base_sources': base_hashes, 'script_sha256': _sha(Path(__file__).read_bytes()),
                'timestamp_policy': 'README export times retain minute precision; PDF mtime is a saved-time proxy only.'}
    path = folder / 'manifest.json'
    with path.open('xb') as handle:
        handle.write(_signed_bytes(manifest))
    return path


def create_dryrun_bundle(input_directory=None, bls_pdf=None):
    """Copy existing historical exports to an exercise inbox; never create LIVE data."""
    if input_directory is None:
        input_directory = _path(TEST_DIRECTORY + '/inboxes/DRYRUN_' + uuid.uuid4().hex[:12])
        input_directory.mkdir(parents=True, exist_ok=False)
        for sid in SERIES:
            for suffix in ('_vintages.csv', '_README.txt'):
                shutil.copy2(_path('data/vintages/' + sid + suffix), input_directory / (sid + suffix))
    if bls_pdf is None:
        bls_pdf = _path('data/release_records/bls/BLS_Employment_2026-10.pdf')
    return import_manual_bundle(input_directory, bls_pdf=bls_pdf, mode='DRYRUN')


def load_bundle(manifest_path):
    """Authenticate imported originals, their headers, canonical vintages and base evidence."""
    manifest_path = _path(_relative(manifest_path))
    manifest = _read_signed(manifest_path)
    _require(manifest['status'] == 'COMPLETE' and manifest['schema_version'] == 2
             and manifest['dataset_role'] == 'historical_vintages'
             and manifest['acquisition_method'] == 'MANUAL_ALFRED_IMPORT', 'A completed manual vintage import is required.')
    mode = manifest['mode']
    prefix = TEST_DIRECTORY + '/bundles/DRYRUN_' if mode == 'DRYRUN' else 'data/post_cutoff/LIVE_'
    _require(mode in ('LIVE', 'DRYRUN') and manifest['bundle_directory'].startswith(prefix)
             and _relative(manifest_path.parent) == manifest['bundle_directory'], 'Import mode or directory differs.')
    _require(manifest['script_sha256'] == _sha(Path(__file__).read_bytes()), 'Import code hash differs.')
    for name, digest in manifest['files'].items():
        path = _path(manifest['bundle_directory'] + '/' + name)
        _require(path.is_file() and _sha(path.read_bytes()) == digest, 'Imported file hash differs: ' + name)
    _require(manifest['base_sources'] == {name: _sha(_path(name).read_bytes()) for name in BASE_SOURCES},
             'Historical source hash differs.')
    start, end = _timestamp(manifest['started_at_utc']), _timestamp(manifest['completed_at_utc'])
    _require(start <= end, 'Invalid import timestamps.')
    if mode == 'LIVE':
        check_import_window(start)
    for sid in SERIES:
        header = parse_export_header((manifest_path.parent / ('raw/' + sid + '_README.txt')).read_bytes(),
                                     sid, mode=mode, now=start)
        _require(header == manifest['series_exports'][sid], 'Export header provenance differs: ' + sid)
    pdf = manifest['bls_pdf']
    _require(pdf['content_status'] == 'NOT_PARSED'
             and manifest['files']['evidence/' + pdf['filename']] == pdf['sha256'], 'BLS PDF metadata differs.')
    data = load_vintages(manifest_path.parent / 'vintages_long.csv', manifest_path.parent / 'vintages_long.metadata.json')
    _require(len(data) == manifest['rows'], 'Imported vintage row count differs.')
    data.attrs.update(mode=mode, manifest_path=_relative(manifest_path),
                      manifest_sha256=_sha(manifest_path.read_bytes()), imported_completed_at_utc=end.isoformat(),
                      series_exports=manifest['series_exports'])
    return data, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('dryrun', 'live'), default='dryrun')
    parser.add_argument('--input-dir', type=Path)
    parser.add_argument('--bls-pdf', type=Path)
    args = parser.parse_args()
    if args.mode == 'live':
        _require(args.input_dir is not None and args.bls_pdf is not None, 'LIVE requires --input-dir and --bls-pdf.')
        path = import_manual_bundle(args.input_dir, bls_pdf=args.bls_pdf, mode='LIVE')
    else:
        path = create_dryrun_bundle(args.input_dir, args.bls_pdf)
    print('Imported bundle:', _relative(path))
    print('No network requests were made. DRYRUN is not a prospective forecast.' if args.mode == 'dryrun'
          else 'Manual import complete; review release evidence separately before scoring.')


if __name__ == '__main__':
    main()
