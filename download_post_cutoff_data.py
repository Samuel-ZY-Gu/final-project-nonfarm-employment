"""Capture new official data without changing the frozen study; support offline DRYRUN."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import uuid

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
TEST_DIRECTORY = 'test/data/processed/fomc_december_2026'
SERIES = ('PAYEMS', 'UNRATE', 'ICSA', 'CPIAUCNS')
RELEASE_TIME = pd.Timestamp('2026-12-04T08:30:00-05:00')
STATEMENT_TIME = pd.Timestamp('2026-12-09T14:00:00-05:00')
SOURCE_SNAPSHOT_DATE = '2026-11-21'
EMPLOYMENT_SCHEDULE_URL = 'https://www.bls.gov/schedule/2026/12_sched_list.htm'
EVIDENCE_URLS = {
    'employment_schedule': EMPLOYMENT_SCHEDULE_URL,
    'employment_report': 'https://www.bls.gov/news.release/archives/empsit_12042026.htm',
    'cpi_report': 'https://www.bls.gov/news.release/archives/cpi_11102026.htm',
    'claims_report': 'https://www.dol.gov/newsroom/releases/eta/eta20261203',
    'policy_index': 'https://www.federalreserve.gov/newsevents/pressreleases/monetary2026.htm',
    'policy_statement': 'https://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm',
}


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


def check_download_window(now=None):
    """Check the wall clock before creating a session, folder or network request."""
    now = _timestamp(_utc_now() if now is None else now)
    _require(now >= RELEASE_TIME, 'Real downloads are forbidden before 2026-12-04 08:30 ET.')
    return now


def normalize_and_validate(raw, *, expected_anchor):
    """Normalize captured values without inventing publication or vintage dates."""
    _require(set(raw) == set(SERIES), 'All four approved series are required.')
    frames = []
    for sid in SERIES:
        frame = pd.read_csv(io.BytesIO(raw[sid]), keep_default_na=False, float_precision='round_trip')
        _require(len(frame.columns) == 2 and sid in frame, 'Unexpected source columns: ' + sid)
        date_column = next(name for name in frame if name != sid)
        _require(date_column in ('observation_date', 'DATE', 'period_start_date'), 'Unknown observation-date field.')
        dates = pd.to_datetime(frame[date_column], format='%Y-%m-%d', errors='raise')
        values = pd.to_numeric(frame[sid].replace({'': np.nan, '.': np.nan}), errors='raise')
        _require(not dates.isna().any() and not dates.duplicated().any()
                 and np.isfinite(values.dropna()).all(), 'Duplicate dates or invalid values: ' + sid)
        frame = pd.DataFrame({'series_id': sid, 'observation_date': dates, 'value': values})
        frame = frame.loc[dates >= pd.Timestamp('2013-01-01')].sort_values('observation_date')
        _require(not frame.empty, 'Empty source series: ' + sid)
        expected_day = frame['observation_date'].dt.dayofweek.eq(5) if sid == 'ICSA' else frame['observation_date'].dt.day.eq(1)
        _require(expected_day.all(), 'Unexpected monthly or claims reference dates: ' + sid)
        frame['missing_reason'] = np.where(frame['value'].isna(), 'MISSING_IN_CAPTURE', '')
        unpublished = (frame['observation_date'].eq(pd.Timestamp('2025-10-01'))
                       & frame['value'].isna() & (sid in ('UNRATE', 'CPIAUCNS')))
        frame.loc[unpublished, 'missing_reason'] = 'NOT_PUBLISHED'
        for name in ('vintage_start', 'vintage_end', 'release_date', 'release_datetime_et'):
            frame[name] = pd.NaT
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    for sid in ('PAYEMS', 'UNRATE'):
        latest = combined.loc[combined['series_id'].eq(sid) & combined['value'].notna(), 'observation_date'].max()
        _require(latest == pd.Timestamp(expected_anchor + '-01'), sid + ' has not reached the required anchor ' + expected_anchor)
    _require(combined.loc[combined['series_id'].eq('CPIAUCNS'), 'value'].dropna().gt(0).all(),
             'CPI levels must be positive.')
    return combined


def _fetch(session, url, item, relative, **kwargs):
    check_download_window()
    started = _utc_now()
    response = session.get(url, timeout=(10, 45), allow_redirects=False, **kwargs)
    _require(response.status_code == 200 and bool(response.content), 'Official download failed: ' + item)
    finished = _utc_now()
    return response.content, {'item': item, 'source_url': url, 'evidence_file': relative,
                              'started_at_utc': started.isoformat(), 'captured_at_utc': finished.isoformat(),
                              'http_status': response.status_code, 'transport': 'HTTPS', 'status': 'PRESENT',
                              'source_http_date': response.headers.get('Date', ''),
                              'source_last_modified': response.headers.get('Last-Modified', '')}


def download_series(session, series_id):
    _require(series_id in SERIES, 'Unknown series.')
    return _fetch(session, 'https://fred.stlouisfed.org/graph/fredgraph.csv', series_id,
                  'raw/' + series_id + '.csv', params={'id': series_id, 'cosd': '2013-01-01'})


def download_release_evidence(session):
    """Save the approved schedule URL with the actual release and policy evidence."""
    documents, records = {}, []
    for item, url in EVIDENCE_URLS.items():
        relative = 'evidence/' + item + ('.pdf' if url.endswith('.pdf') else '.html')
        content, record = _fetch(session, url, item, relative)
        documents[relative] = content
        records.append(record)
    return documents, records


def _local_release_facts():
    """Read existing release evidence for the offline exercise, never an online page."""
    long = pd.read_csv(PROJECT_DIR / 'data/processed/vintages_long.csv', keep_default_na=False)
    rows = long.loc[long['series_id'].eq('PAYEMS') & long['observation_date'].eq('2026-10-01')]
    rows = rows.loc[rows['release_datetime_et'].ne('')].sort_values('vintage_start')
    _require(not rows.empty, 'The exercise lacks existing October payroll publication evidence.')
    return {'anchor_month': '2026-10', 'payroll_report_release_datetime_et': rows.iloc[0]['release_datetime_et'],
            'latest_policy_decision_date': '2026-10-28', 'pre_target_lower': 3.75, 'pre_target_upper': 4.,
            'first_release_scoring_ready': False,
            'first_release_note': 'DRYRUN only; no November first-release target was acquired.',
            'publication_evidence_basis': 'EXISTING_FROZEN_RECORDS'}


def _live_release_facts(documents, snapshot):
    from bs4 import BeautifulSoup
    required = {'evidence/' + name + '.html' for name in EVIDENCE_URLS}
    _require(required.issubset(documents), 'Required dated official evidence is missing.')
    def text(name):
        soup = BeautifulSoup(documents['evidence/' + name + '.html'], 'html.parser')
        _require(soup.find(['html', 'body', 'pre', 'article', 'table', 'a']) is not None,
                 'Expected an official HTML report, not a PDF or error payload: ' + name)
        return re.sub(r'\s+', ' ', soup.get_text(' ', strip=True))
    report, schedule = text('employment_report'), text('employment_schedule')
    _require(re.search(r'THE\s+EMPLOYMENT\s+SITUATION\s*[-–—]+\s*NOVEMBER\s+2026', report, re.I)
             and re.search(r'8:30\s*a\.?m\.?\s*\(ET\).{0,100}December\s+4,\s*2026', report, re.I),
             'The actual November employment release and its timestamp are not confirmed.')
    rows = BeautifulSoup(documents['evidence/employment_schedule.html'], 'html.parser').find_all('tr')
    row_text = [re.sub(r'\s+', ' ', row.get_text(' ', strip=True)) for row in rows]
    _require(any(re.search(r'Employment Situation', row, re.I)
                 and re.search(r'November\s+2026', row, re.I)
                 and re.search(r'(?:Dec(?:ember)?\.?)\s+0?4,?\s+2026|2026-12-04|12/0?4/2026', row, re.I)
                 and re.search(r'0?8:30', row) for row in row_text),
             'The November employment schedule row and its date/time were not confirmed together.')
    cpi, claims, statement = text('cpi_report'), text('claims_report'), text('policy_statement')
    _require(re.search(r'CONSUMER PRICE INDEX\s*[-–—]+\s*OCTOBER\s+2026', cpi, re.I)
             and re.search(r'8:30\s*a\.?m\.?\s*\(ET\).{0,100}November\s+10,\s*2026', cpi, re.I)
             and re.search(r'October\s+2025', cpi, re.I)
             and re.search(r'cannot publish.{0,60}12.month|12.month.{0,60}cannot publish', cpi, re.I),
             'The dated October CPI report and missing-year notice were not confirmed.')
    _require(re.search(r'Unemployment Insurance Weekly Claims', claims, re.I)
             and re.search(r'December\s+0?3,?\s+2026|2026-12-03', claims, re.I),
             'The dated December 3 claims release was not confirmed.')
    soup = BeautifulSoup(documents['evidence/policy_index.html'], 'html.parser')
    decision_dates = []
    for link in soup.find_all('a', href=True):
        match = re.search(r'monetary(2026\d{4})a\.htm', link['href'])
        if match and re.search(r'FOMC statement', link.get_text(' ', strip=True), re.I):
            decision_dates.append(pd.Timestamp(match.group(1)).strftime('%Y-%m-%d'))
    _require(decision_dates and max(decision_dates) == '2026-10-28',
             'The assumed 96-meeting policy history needs review; a new decision or missing index was found.')
    _require(re.search(r'Federal Reserve issues FOMC statement', statement, re.I)
             and re.search(r'October\s+28,?\s+2026', statement, re.I),
             'The expected last policy statement was not retrieved.')
    headline = re.search(r'(?:payroll employment|nonfarm employment)\s+(?:\([^)]*\)\s*)?'
                         r'(increased|rose|grew|declined|decreased|fell|edged up|edged down)'
                         r'.{0,45}?by\s+([\d,]+)', report[:2500], re.I)
    change = None
    if headline:
        sign = -1 if headline.group(1).lower() in ('declined', 'decreased', 'fell', 'edged down') else 1
        change = sign * float(headline.group(2).replace(',', '')) / 1000
    levels = snapshot.loc[snapshot['series_id'].eq('PAYEMS')].set_index('observation_date')['value']
    delta = float(levels.loc[pd.Timestamp('2026-11-01')] - levels.loc[pd.Timestamp('2026-10-01')])
    ready = change is not None and change == delta and not re.search(r'corrected release|correction notice', report, re.I)
    return {'anchor_month': '2026-11', 'payroll_report_release_datetime_et': RELEASE_TIME.isoformat(),
            'latest_policy_decision_date': '2026-10-28', 'pre_target_lower': 3.75, 'pre_target_upper': 4.,
            'first_release_scoring_ready': bool(ready), 'official_payroll_change_thousands': change,
            'captured_payroll_change_thousands': delta,
            'first_release_note': 'VERIFIED_HEADLINE_MATCH' if ready else 'PARTIAL: first-release scoring needs independent verification.',
            'publication_evidence_basis': 'DATED_OFFICIAL_EMPLOYMENT_REPORT',
            'cpi_report_release_datetime_et': '2026-11-10T08:30:00-05:00',
            'claims_report_release_date': '2026-12-03',
            'validated_evidence': list(EVIDENCE_URLS)}


def save_download_bundle(raw, documents, logs, facts, *, mode, started_at, source_files=None):
    _require(mode in ('DRYRUN', 'LIVE'), 'Invalid acquisition mode.')
    anchor = '2026-10' if mode == 'DRYRUN' else '2026-11'
    frame = normalize_and_validate(raw, expected_anchor=anchor)
    parent = _path(TEST_DIRECTORY + '/bundles' if mode == 'DRYRUN' else 'data/post_cutoff')
    identifier = mode + '_' + _utc_now().strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8]
    destination = parent / identifier
    root_relative = _relative(destination)
    by_series = {record['item']: record for record in logs if record['item'] in SERIES}
    _require(set(by_series) == set(SERIES), 'Capture logs must cover all four series.')
    for sid, record in by_series.items():
        selected = frame['series_id'].eq(sid)
        frame.loc[selected, 'captured_at_utc'] = record['captured_at_utc']
        frame.loc[selected, 'source_url'] = record['source_url']
        frame.loc[selected, 'evidence_file'] = root_relative + '/raw/' + sid + '.csv'
    frame['event_type'] = 'CAPTURED_SNAPSHOT'
    frame['availability_basis'] = 'OBSERVED_BY_CAPTURE_TIME'
    frame['verification_status'] = 'VERIFIED'
    frame['mode'] = mode
    frame['notes'] = ('DRYRUN: existing 2026-11-21 snapshot; no real download.' if mode == 'DRYRUN'
                      else 'Current values observed by capture time; unknown version/release dates remain null.')
    payloads = {'raw/' + sid + '.csv': raw[sid] for sid in SERIES}
    payloads.update(documents)
    payloads['snapshot_long.csv'] = _csv_bytes(frame)
    payloads['source_download_log.csv'] = _csv_bytes(pd.DataFrame(logs))
    payloads['release_records.csv'] = _csv_bytes(pd.DataFrame([{'mode': mode, **facts}]))
    completed = _utc_now()
    manifest = {'status': 'COMPLETE', 'mode': mode, 'dataset_role': 'captured_snapshot',
                'bundle_id': identifier, 'bundle_directory': root_relative,
                'source_snapshot_date': SOURCE_SNAPSHOT_DATE if mode == 'DRYRUN' else None,
                'started_at_utc': _timestamp(started_at).isoformat(), 'completed_at_utc': completed.isoformat(),
                'valid_prospective_data': mode == 'LIVE', 'forecast_ready': True,
                'expected_anchor': anchor, 'snapshot_rows': len(frame), 'release_facts': facts,
                'first_release_scoring_ready': bool(facts['first_release_scoring_ready']),
                'files': {name: _sha(content) for name, content in payloads.items()},
                'source_files': source_files or {},
                'script_sha256': _sha(Path(__file__).read_bytes()),
                'units': {'PAYEMS': 'thousands of persons, seasonally adjusted',
                          'UNRATE': 'percent, seasonally adjusted', 'ICSA': 'persons, seasonally adjusted',
                          'CPIAUCNS': 'index, not seasonally adjusted'},
                'date_policy': 'Capture proves availability by capture; null vintage dates mean unknown, not an open historical interval.'}
    _require(_timestamp(started_at) <= completed and all(_timestamp(record['captured_at_utc']) <= completed for record in logs),
             'Acquisition timestamps are inconsistent.')
    destination.mkdir(parents=True, exist_ok=False)
    for name, content in payloads.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write(content)
    with (destination / 'manifest.json').open('xb') as handle:
        handle.write(_signed_bytes(manifest))
    return destination / 'manifest.json'


def create_dryrun_bundle():
    """Copy the existing snapshot into an explicitly simulated acquisition bundle."""
    started, raw, logs, sources = _utc_now(), {}, [], {}
    for sid in SERIES:
        relative = 'data/origanal/' + sid + '.csv'
        raw[sid] = _path(relative).read_bytes()
        sources[relative] = _sha(raw[sid])
        logs.append({'item': sid, 'source_url': relative, 'evidence_file': 'raw/' + sid + '.csv',
                     'started_at_utc': started.isoformat(), 'captured_at_utc': _utc_now().isoformat(),
                     'http_status': '', 'transport': 'LOCAL_SIMULATION', 'status': 'PRESENT'})
    for relative in ('data/processed/vintages_long.csv', 'data/processed/fomc_information_panel.csv'):
        sources[relative] = _sha(_path(relative).read_bytes())
    facts = _local_release_facts()
    documents = {'evidence/local_frozen_records.json': _json_bytes({'mode': 'DRYRUN', **facts})}
    return save_download_bundle(raw, documents, logs, facts, mode='DRYRUN', started_at=started, source_files=sources)


def load_bundle(manifest_path):
    """Authenticate a completed capture and reconstruct normalized values read-only."""
    path = _path(_relative(manifest_path))
    manifest = _read_signed(path)
    _require(manifest.get('status') == 'COMPLETE' and manifest.get('dataset_role') == 'captured_snapshot'
             and manifest['mode'] in ('DRYRUN', 'LIVE') and manifest['forecast_ready'], 'An incomplete bundle cannot be used.')
    expected_parent = TEST_DIRECTORY + '/bundles/' if manifest['mode'] == 'DRYRUN' else 'data/post_cutoff/'
    _require(manifest['bundle_directory'].startswith(expected_parent)
             and _relative(path.parent) == manifest['bundle_directory']
             and manifest['valid_prospective_data'] == (manifest['mode'] == 'LIVE'), 'Bundle mode or location differs.')
    _require(manifest['script_sha256'] == _sha(Path(__file__).read_bytes()), 'The capture script hash differs.')
    for name, digest in manifest['files'].items():
        file_path = _path(manifest['bundle_directory'] + '/' + name)
        _require(file_path.is_file() and _sha(file_path.read_bytes()) == digest, 'A captured file hash differs: ' + name)
    for name, digest in manifest['source_files'].items():
        _require(_sha(_path(name).read_bytes()) == digest, 'An exercise source hash differs: ' + name)
    raw = {sid: (path.parent / 'raw' / (sid + '.csv')).read_bytes() for sid in SERIES}
    normalized = normalize_and_validate(raw, expected_anchor=manifest['expected_anchor'])
    frame = pd.read_csv(path.parent / 'snapshot_long.csv', keep_default_na=False, float_precision='round_trip')
    _require(len(frame) == manifest['snapshot_rows'] == len(normalized), 'Captured row count differs.')
    for name in ('observation_date', 'vintage_start', 'vintage_end', 'release_date'):
        frame[name] = pd.to_datetime(frame[name], format='%Y-%m-%d', errors='raise')
    frame['value'] = pd.to_numeric(frame['value'].replace({'': np.nan}), errors='raise')
    frame['release_datetime_et'] = pd.to_datetime(frame['release_datetime_et'].replace({'': None}), utc=True)
    _require(frame['series_id'].tolist() == normalized['series_id'].tolist()
             and frame['observation_date'].equals(normalized['observation_date'])
             and np.array_equal(frame['value'], normalized['value'], equal_nan=True)
             and frame['missing_reason'].tolist() == normalized['missing_reason'].tolist()
             and frame['mode'].eq(manifest['mode']).all(), 'Normalized capture differs from its raw sources.')
    start, end = _timestamp(manifest['started_at_utc']), _timestamp(manifest['completed_at_utc'])
    captured = pd.to_datetime(frame['captured_at_utc'], utc=True)
    _require(start <= end and captured.between(start, end).all(), 'Invalid capture timestamps.')
    if manifest['mode'] == 'LIVE':
        check_download_window(start)
        _require(manifest['expected_anchor'] == '2026-11', 'A live November anchor is required.')
    frame.attrs.update(dataset_role='captured_snapshot', mode=manifest['mode'], manifest_path=_relative(path),
                       manifest_sha256=_sha(path.read_bytes()), captured_completed_at_utc=end.isoformat(),
                       release_facts=manifest['release_facts'])
    return frame, manifest


def run_live_download():
    """The only network entry point; never called by replay or offline DRYRUN."""
    started = check_download_window()
    import requests
    raw, documents, logs = {}, {}, []
    try:
        with requests.Session() as session:
            session.headers['User-Agent'] = 'DATASCI507 academic data capture'
            for sid in SERIES:
                raw[sid], record = download_series(session, sid)
                logs.append(record)
            documents, evidence = download_release_evidence(session)
            logs.extend(evidence)
        snapshot = normalize_and_validate(raw, expected_anchor='2026-11')
        facts = _live_release_facts(documents, snapshot)
        return save_download_bundle(raw, documents, logs, facts, mode='LIVE', started_at=started)
    except Exception as error:
        destination = _path('data/post_cutoff') / ('PARTIAL_' + uuid.uuid4().hex)
        destination.mkdir(parents=True, exist_ok=False)
        partial = {'status': 'PARTIAL', 'mode': 'LIVE', 'forecast_ready': False,
                   'started_at_utc': started.isoformat(), 'error': str(error), 'download_log': logs}
        with (destination / 'manifest.json').open('xb') as handle:
            handle.write(_signed_bytes(partial))
        raise ValueError('Download incomplete; see ' + _relative(destination / 'manifest.json')) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('dryrun', 'live'), default='dryrun')
    args = parser.parse_args()
    manifest = create_dryrun_bundle() if args.mode == 'dryrun' else run_live_download()
    print(('DRYRUN: no real data downloaded. ' if args.mode == 'dryrun' else '') + _relative(manifest))


if __name__ == '__main__':
    main()
