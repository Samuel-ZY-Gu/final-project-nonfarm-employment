"""Download official source archives for a DATASCI 507 nonfarm-payroll project.

Run locally on your Mac *from the project root*:
    python3 -m pip install requests beautifulsoup4
    python3 download_remaining_sources.py

This file only DOWNLOADS archived source documents. It does not modify raw
FRED or ALFRED files, perform modeling, or calculate predictions.
"""
from __future__ import annotations

import csv
import datetime as dt
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'data' / 'release_records'
BLS = BASE / 'bls'
DOL = BASE / 'dol'
FOMC = BASE / 'fomc'
FOMC_STATEMENTS = FOMC / 'statements'
START_MONTH = (2015, 1)
END_MONTH = (2026, 10)
LAST_FOMC_DATE = dt.date(2026, 10, 31)
BLS_INDEX = 'https://www.bls.gov/bls/news-release/empsit.htm'
BLS_CPI_INDEX = 'https://www.bls.gov/bls/news-release/cpi.htm'
DOL_ARCHIVE = 'https://oui.doleta.gov/unemploy/claims_arch.asp'
DOL_YEAR_FORM = 'https://oui.doleta.gov/unemploy/archive.asp'
FED_CALENDAR = 'https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm'
MONTH_NAMES = ('January', 'February', 'March', 'April', 'May', 'June',
               'July', 'August', 'September', 'October', 'November', 'December')
MONTH_TO_NUMBER = {name: i for i, name in enumerate(MONTH_NAMES, 1)}
LOG = []


def make_session():
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36',
        'Accept-Language': 'en-US,en;q=0.9',
        'Accept': 'text/html,application/pdf,*/*;q=0.8',
    })
    retry = Retry(total=2, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=frozenset(['GET', 'HEAD']))
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('https://', adapter)
    return session


def report(category, item, url, status, path='', note=''):
    LOG.append(dict(category=category, item=item, url=url, status=status,
                    saved_path=str(path), note=note))
    if status in ('saved', 'existing', 'missing_official'):
        print(f'[{status.upper()}] {category}: {item}')
    else:
        print(f'[{status.upper()}] {category}: {item} {note}')


def get_page(session, url, destination, category):
    """Fetch a source page, saving its HTML and an error entry when blocked."""
    if destination.exists() and destination.stat().st_size > 500:
        text = destination.read_text(encoding='utf-8', errors='replace')
        report(category, destination.name, url, 'existing', destination)
        return text
    try:
        r = session.get(url, timeout=35)
        r.raise_for_status()
        if 'html' not in r.headers.get('Content-Type', '').lower() and '<html' not in r.text[:1000].lower():
            raise ValueError('Response does not look like HTML')
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(r.text, encoding='utf-8')
        report(category, destination.name, url, 'saved', destination)
        time.sleep(.45)
        return r.text
    except Exception as exc:
        report(category, destination.name, url, 'failed', destination, str(exc)[:200])
        return None


def save_download(session, url, destination, category, label, *, expected='pdf'):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 100:
        if expected != 'pdf' or destination.open('rb').read(5).startswith(b'%PDF-'):
            report(category, label, url, 'existing', destination)
            return True
    tmp = destination.with_suffix(destination.suffix + '.partial')
    try:
        with session.get(url, timeout=60, stream=True) as r:
            r.raise_for_status()
            with tmp.open('wb') as fh:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
        if tmp.stat().st_size < 100:
            raise ValueError('Unexpectedly small file')
        if expected == 'pdf' and tmp.open('rb').read(5) != b'%PDF-':
            raise ValueError('Received HTML/error instead of PDF')
        tmp.replace(destination)
        report(category, label, url, 'saved', destination)
        time.sleep(.65)
        return True
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        report(category, label, url, 'failed', destination, str(exc)[:200])
        return False


def write_csv(path, rows, headers):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=headers, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def download_bls(session):
    print('\n=== 1 / 3: BLS Employment Situation PDFs ===')
    html = get_page(session, BLS_INDEX, BLS / 'employment_archive_index.html', 'BLS')
    # Save CPI *index* as release-date/source documentation; CPI numerical
    # vintages were already downloaded separately from ALFRED.
    get_page(session, BLS_CPI_INDEX, BLS / 'cpi_archive_index.html', 'BLS')
    if not html:
        return
    soup = BeautifulSoup(html, 'html.parser')
    found = {}
    month_re = re.compile(r'\b(' + '|'.join(MONTH_NAMES) + r')\s+(20\d\d)\s+Employment Situation\b', re.I)
    for li in soup.find_all('li'):
        match = month_re.search(li.get_text(' ', strip=True))
        if not match:
            continue
        year = int(match.group(2)); month = MONTH_TO_NUMBER[match.group(1).title()]
        if (year, month) < START_MONTH or (year, month) > END_MONTH:
            continue
        anchors = li.find_all('a', href=True)
        pdf_link = next((urljoin(BLS_INDEX, a['href']) for a in anchors
                         if re.search(r'\.pdf(?:\?|$)', a['href'], re.I)
                         and 'empsit' in a['href'].lower()), None)
        ym = f'{year:04d}-{month:02d}'
        if pdf_link:
            found[ym] = pdf_link
    rows = []
    year, month = START_MONTH
    while (year, month) <= END_MONTH:
        ym = f'{year:04d}-{month:02d}'
        url = found.get(ym, '')
        if url:
            pubmatch = re.search(r'ems?psit_(\d{2})(\d{2})(\d{4})', url)
            # Standard archive filename is empsit_MMDDYYYY.pdf.
            pubmatch = re.search(r'empsit_(\d{2})(\d{2})(\d{4})', url)
            release_date = (f'{pubmatch.group(3)}-{pubmatch.group(1)}-{pubmatch.group(2)}'
                            if pubmatch else 'review_filename')
            target = BLS / f'BLS_Employment_{ym}.pdf'
            ok = save_download(session, url, target, 'BLS monthly', ym)
            rows.append(dict(employment_month=ym, official_pdf_url=url,
                             release_date_from_filename=release_date,
                             local_filename=target.name, status='downloaded' if ok else 'DOWNLOAD_FAILED'))
        else:
            note = ('NOT_PUBLISHED_SHUTDOWN' if ym == '2025-10' else 'NO_ARCHIVE_LINK_REVIEW')
            report('BLS monthly', ym, BLS_INDEX, 'missing_official' if ym == '2025-10' else 'missing_link', note=note)
            rows.append(dict(employment_month=ym, official_pdf_url='', release_date_from_filename='',
                             local_filename='', status=note))
        month += 1
        if month > 12:
            year += 1; month = 1
    write_csv(BLS / 'bls_pdf_index.csv', rows,
              ['employment_month', 'official_pdf_url', 'release_date_from_filename', 'local_filename', 'status'])
    print(f'BLS index: {len(rows)} target months; {len(found)} PDF links matched. ' 
          'October 2025 is expected to have no separate publication.')


def statement_date(url):
    match = re.search(r'(20\d{6})(?:[a-z]\d?)?\.(?:htm|html)(?:\?.*)?$', url.lower())
    if not match:
        match = re.search(r'(20\d{6})', url)
    if not match:
        return None
    try:
        return dt.datetime.strptime(match.group(1), '%Y%m%d').date()
    except ValueError:
        return None


def download_fomc(session):
    print('\n=== 2 / 3: FOMC official statements ===')
    links = {}
    # Older years have a single explicit Statement link per FOMC meeting.
    for year in range(2015, 2021):
        url = f'https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm'
        html = get_page(session, url, FOMC / f'fomc_historical_index_{year}.html', 'FOMC index')
        if not html:
            continue
        soup = BeautifulSoup(html, 'html.parser')
        for a in soup.find_all('a', href=True):
            if a.get_text(' ', strip=True).lower() != 'statement':
                continue
            href = urljoin(url, a['href'])
            day = statement_date(href)
            if day and day.year == year and day <= LAST_FOMC_DATE:
                links[day.isoformat()] = href
    # Recent calendar: look for the HTML link specifically within the
    # Statement field, excluding implementation notes and minutes.
    html = get_page(session, FED_CALENDAR, FOMC / 'fomc_calendar_2021-2026.html', 'FOMC index')
    if html:
        soup = BeautifulSoup(html, 'html.parser')
        for row in soup.select('.fomc-meeting'):
            statement = None
            for element in row.find_all(['div', 'td']):
                if element.find('strong') and 'Statement:' in element.find('strong').get_text(' ', strip=True):
                    statement = element
                    break
            if not statement:
                continue
            for a in statement.find_all('a', href=True):
                if a.get_text(' ', strip=True).upper() != 'HTML':
                    continue
                href = urljoin(FED_CALENDAR, a['href'])
                day = statement_date(href)
                if day and 2021 <= day.year <= 2026 and day <= LAST_FOMC_DATE:
                    links[day.isoformat()] = href
                break
    rows = []
    for day, url in sorted(links.items()):
        target = FOMC_STATEMENTS / f'FOMC_statement_{day}.html'
        result = get_page(session, url, target, 'FOMC statement')
        rows.append(dict(statement_date=day, official_url=url, local_filename=target.name,
                         status='saved' if result else 'DOWNLOAD_FAILED'))
    write_csv(FOMC / 'fomc_statements_index.csv', rows,
              ['statement_date', 'official_url', 'local_filename', 'status'])
    print(f'FOMC: {len(links)} statement links identified through 2026-10-31. '
          'Review the index for unscheduled meetings and any failed downloads.')


def download_dol(session):
    print('\n=== 3 / 3: DOL weekly claims source records ===')
    get_page(session, DOL_ARCHIVE, DOL / 'weekly_claims_archive_index.html', 'DOL')
    # DOL archive uses a POST form. Saving each yearly result keeps a source
    # record, even if the service limits automated access. We intentionally do
    # not guess weekly PDF paths or claim that every weekly PDF was retrieved.
    yearly_results = []
    for year in range(2015, 2027):
        target = DOL / f'weekly_claims_{year}_archive_listing.html'
        if target.exists() and target.stat().st_size > 500:
            data = target.read_text(encoding='utf-8', errors='replace')
            status = 'existing'
        else:
            try:
                r = session.post(DOL_YEAR_FORM,
                                 data={'report': 'press', 'year': str(year), 'submit': 'Submit'},
                                 timeout=35)
                r.raise_for_status()
                if '<html' not in r.text[:1500].lower() and '<!doctype html' not in r.text[:1500].lower():
                    raise ValueError('DOL archive did not return HTML')
                data = r.text
                target.write_text(data, encoding='utf-8')
                status = 'saved'
            except Exception as exc:
                report('DOL year', str(year), DOL_YEAR_FORM, 'failed', target, str(exc)[:200])
                yearly_results.append(dict(year=year, archive_url=DOL_YEAR_FORM,
                                           local_file=target.name, status='DOWNLOAD_FAILED',
                                           linked_weekly_files=0))
                continue
        soup = BeautifulSoup(data, 'html.parser')
        pdf_links = sorted({urljoin(DOL_YEAR_FORM, a['href']) for a in soup.find_all('a', href=True)
                            if re.search(r'\.pdf(?:\?|$)', a['href'], re.I)
                            and 'dol.gov' in urlparse(urljoin(DOL_YEAR_FORM, a['href'])).netloc})
        report('DOL year', str(year), DOL_YEAR_FORM, status, target,
               f'{len(pdf_links)} PDF links found (not downloaded in this stage)')
        yearly_results.append(dict(year=year, archive_url=DOL_YEAR_FORM,
                                   local_file=target.name, status=status,
                                   linked_weekly_files=len(pdf_links)))
        write_csv(DOL / f'dol_{year}_pdf_links.csv', [{'url': u} for u in pdf_links], ['url'])
        time.sleep(.4)
    write_csv(DOL / 'dol_yearly_listing_index.csv', yearly_results,
              ['year', 'archive_url', 'local_file', 'status', 'linked_weekly_files'])
    print('DOL weekly publication times and historical listing pages are saved. '
          'The already-downloaded ICSA ALFRED file supplies weekly vintage values; '
          'weekly exceptions will be audited later.')


def main():
    for p in (BLS, DOL, FOMC_STATEMENTS):
        p.mkdir(parents=True, exist_ok=True)
    print('Project directory:', ROOT)
    print('Official source destination:', BASE)
    print('Original data/origanal and data/vintages will NOT be modified.')
    session = make_session()
    download_bls(session)
    download_fomc(session)
    download_dol(session)
    write_csv(BASE / 'source_download_log.csv', LOG,
              ['category', 'item', 'url', 'status', 'saved_path', 'note'])
    failed = sum(r['status'] in ('failed', 'missing_link') for r in LOG)
    print('\nFinished. Full log: data/release_records/source_download_log.csv')
    print('Failures or missing links:', failed)
    print('A file is confirmed downloaded only when it is marked SAVED or EXISTING.')
    print('If any files failed, keep this log and run again; existing files are skipped.')


if __name__ == '__main__':
    main()
