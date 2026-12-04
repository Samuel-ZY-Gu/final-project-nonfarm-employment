# Data directory guide

This directory contains only data, source evidence, and verification records. The original `origanal` spelling is retained. No original files were changed, and no analysis or modeling code was added.

## Where to start

| Purpose | File or directory |
| --- | --- |
| Historical industry employment analysis | `origanal/`: PAYEMS and 11 industries, totaling 12 monthly employment series |
| Original historical vintages | `vintages/`: ALFRED files for PAYEMS, UNRATE, ICSA, and CPIAUCNS; original extracted CES files |
| First-release nonfarm payroll targets | `release_records/bls/bls_first_release_verified.csv` |
| April 2020 correction records | `release_records/bls/bls_payroll_corrections.csv` |
| Policy decision labels and target ranges | `release_records/fomc/fomc_decision_verified.csv` |
| Official weekly release dates and value checks | `release_records/dol/dol_weekly_release_verified.csv` |
| Two ICSA source discrepancies | `release_records/dol/icsa_source_exceptions.csv` |
| Links among releases, revisions, and historical vintages for each series | `manifests/release_calendar.csv` |
| Snapshot of raw levels at the common cutoff | `verified/asof_2026-11-06_0900_et.csv` |
| Latest available observations and claims reference week at the cutoff | `manifests/cutoff_information_set.csv` |
| Data availability checks at historical origins | `manifests/origin_information_coverage.csv` |
| Units, frequency, and seasonal adjustment | `manifests/series_metadata_verified.csv` |
| File sources, sizes, and SHA-256 | `manifests/source_inventory.csv` |
| Unresolved issues, expected missing data, and failed retrievals | `manifests/missing_data_report.csv` |
| Official evidence added during this collection stage | `release_records/verification_2026-11-23/` |

## Data definitions

- PAYEMS and 11 industries: monthly, seasonally adjusted, thousands of persons. UNRATE: monthly, seasonally adjusted, percent.
- ICSA: weekly, week ending Saturday, seasonally adjusted, persons. CPIAUCNS: monthly, not seasonally adjusted, index 1982–1984=100.
- DFEDTARL and DFEDTARU: daily target range bounds, in percent. Statement dates and rate effective dates are retained separately.
- Join data of different frequencies by date and actual release time, not by row number.
- `value` retains the original measurement definition. CPI year-over-year changes, ICSA monthly differences, employment regression features, and model results have not been calculated.

## Important exceptions

1. The initial 2020-04 nonfarm payroll release was **-20,500 thousand persons**, officially corrected on 2020-05-11 to **-20,537 thousand persons**. The first-release target uses the former; the latter is stored separately. The exact intraday correction time has not been verified; 08:30 is not imputed.
2. The 2025-10 and 2025-11 employment estimates were first released together on 2025-12-16. Both targets are retained, but the 2025-10 anchor is excluded under the final Proposal. Having 22 targets does not imply 22 valid forecasts at every horizon.
3. The 2025-10 UNRATE and CPI figures were not released. Original missing values are retained.
4. For the ICSA week of 2017-03-18, an early ALFRED value differs from the official archived report. For the week of 2018-03-17, the ALFRED export lacks the 2018-03-22 first-release observation. Both source records are retained; see the exception table and source texts. The revised value of 227,000 on 2018-03-29 can be checked against that day's DOL report.
5. The year in DOL's filename `/press/2019/010318.pdf` is anomalous; the actual release date in the document is 2019-01-03. The original URL is retained without renaming the file or rewriting the source.

## Time fields and statuses

- `observation_date` / `target_month`: the economic observation period.
- `release_datetime_et`: a release time supported by evidence, in America/New_York ISO format with the applicable daylight-saving offset.
- `vintage_start_date` / `vintage_end_date`: ALFRED's daily vintage intervals. A blank end date in the original file denotes an open endpoint.
- `retrieved_at_utc`: when evidence was retrieved during this collection stage; original file modification times are not presented as download times.
- `VERIFIED`: evidence supports the verification dimensions listed for the record. `PARTIAL`: fields or source relationships remain to be verified. `MISSING`: an expected non-release or unavailable material; see notes for the reason. `BLOCKED`: retrieval was prevented by access restrictions.

Statuses in `release_calendar.csv` cover timing and vintage records. A verified release date does not mean every historical revised value has been independently checked.

For the common cutoff and historical-origin checks, official report headers take priority. If a vintage date precedes the cutoff date, that daily vintage is known to predate 09:00 on the later cutoff date. Its exact release time remains blank, and `eligibility_basis` states the date-boundary reasoning. **Vintages dated on the cutoff day require actual intraday evidence; this rule cannot be applied to them.**

`asof_2026-11-06_0900_et.csv` is a long-format snapshot of raw levels, not a training table. Historical backtests must use each origin's own vintage, rather than this single snapshot for all historical origins.

Most new DOL JSON evidence files contain text snapshots of the first page of an official PDF, together with the original response's SHA-256, URL, and retrieval time; they are not complete original PDFs. Full PDFs are retained separately for key exceptions and meeting minutes. BLS JSON files retain report headers and body excerpts; the joint-release exception also has a complete text copy.

## Local-only CES vintage archive

The 226 extracted CSV files in `data/vintages/cesvinall_bls/` are kept locally and excluded from Git because of their combined size. Download the official archive from [BLS](https://www.bls.gov/web/empsit/cesvinall.zip), as documented in the [CES vintage data guide](https://www.bls.gov/web/empsit/cesvininfo.htm), and extract its CSV files into that directory. Match each file's `relative_path` in `data/manifests/source_inventory.csv` and compare its SHA-256 with the `sha256` field. These hashes identify the recorded local copies; an updated official archive may have different hashes.
