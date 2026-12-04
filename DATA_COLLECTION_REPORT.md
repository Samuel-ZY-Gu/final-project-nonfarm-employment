# DATASCI 507 Data Collection and Verification Report

Completion date: 2026-11-23 (America/New_York). Specification: the user-provided `DATASCI_507_Project_Proposal_Final_Submission.pdf`, SHA-256 `e59728732102474a104e318eb11c2418d8182eab98ef81b3c4cace8e09b29c0c`.

This stage only organized data, verified sources and release times, and generated inventories. It added no project code, feature engineering, models, forecasts, or final figures. Existing data and the two Python files were not overwritten.

## Completion counts

| Item | Result |
| --- | --- |
| FRED series metadata | 17/17 verified for units, frequency, and seasonal adjustment |
| Industry snapshots | 12 employment series, each with 166 months; the 11 industries sum to PAYEMS in every month |
| Study-period first-release nonfarm payroll targets | 142/142 VERIFIED, covering 2015-01—2026-10 |
| Backtest-period targets | 22/22 VERIFIED, covering 2025-01—2026-10 |
| Actual FOMC interest-rate decisions | 96/96 VERIFIED; Hike 21, Cut 11, Hold 64 |
| Emergency FOMC decisions | 2020-03-03 10:00 EST and 2020-03-15 17:00 EDT, both verified |
| Excluded announcements | 5: two technical/asset-purchase announcements in the original files, the FIMA Repo announcement, and two statements on longer-run strategy |
| DOL weekly release evidence | 651 release-page records: 649 VERIFIED and 2 PARTIAL; includes 612 recovered archive links and supplementary evidence |
| Release and vintage calendar | 5,728 records: {'VERIFIED': 5332, 'PARTIAL': 394, 'MISSING': 2} |
| Historical-origin coverage checks | All 2,370 required raw-level checks passed across 237 origins (141 employment and 96 FOMC) |
| File inventory | 1,442 records, with statuses {'PARTIAL': 304, 'VERIFIED': 1138} |

File-level and record-level statuses are retained separately. Some original files remain PARTIAL because their original download times or complete historical-vintage provenance have not been independently reconstructed; this does not mean the files are missing. File presence was not treated as verification of all values. The inventory excludes itself to avoid a self-referential checksum.

## April 2020 correction

The official BLS archived report dated 2020-05-08 states that some CES estimates for February—April were corrected on 2020-05-11, lowering the April total nonfarm monthly change by 37,000 persons relative to the initial release.

| Version | Date | Current-month level in the same vintage (thousands) | Prior-month level in the same vintage (thousands) | Monthly change (thousands) |
| --- | --- | ---: | ---: | ---: |
| Initial release | 2020-05-08 08:30 EDT | 131072 | 151572 | -20500 |
| Official correction | 2020-05-11, exact time unverified | 131045 | 151582 | -20537 |

The strict first-release target is **-20500**. The corresponding CES reference row contains the corrected value and must not overwrite the first-release target. Both versions are saved in `data/release_records/bls/bls_payroll_corrections.csv`. The corrected value and date are verified, but the correction record as a whole is marked PARTIAL because the intraday time is unknown; no time was fabricated.

Official source: [BLS April 2020 archived release](https://www.bls.gov/news.release/archives/empsit_05082020.htm). The ALFRED export has no separate May 11 vintage, so the official correction is retained as an independent supplementary record. The original ALFRED files were not rewritten.

## 2025 shutdown and joint release

The 2025-10 and 2025-11 employment estimates were first released together on 2025-12-16 08:30 EST. The within-vintage changes were -105 thousand persons for October and +64 thousand persons for November, checked against both the official joint-release tables and local historical vintages. November's headline figure cannot be used as October's target. A complete text copy of the joint release is retained separately.

Both monthly targets are retained, but the 2025-10 anchor is excluded under the final Proposal. Having 22 targets does not imply 22 valid forecasts at every horizon. Missing 2025-10 UNRATE and CPI values are retained without interpolation.

## Information set at 2026-11-06 09:00 ET

| Record | Observation period visible at the cutoff | Value | Corresponding availability time |
| --- | --- | ---: | --- |
| PAYEMS | 2026-10 | 159293 thousand persons | 2026-11-06 08:30 EST |
| UNRATE | 2026-10 | 4.1% | 2026-11-06 08:30 EST |
| Latest ICSA | Week ending 2026-10-31 | 189000 persons | 2026-11-05 08:30 EST |
| October claims reference week required by the Proposal | Week ending 2026-10-17 | 195000 persons | This vintage: 2026-10-29 08:30 EDT |
| Latest CPIAUCNS | 2026-09 | 336.940 | 2026-10-14 08:30 EDT |

Availability at the cutoff is verified for all five records, and the information set is complete. The 2026-10 CPI entered the local ALFRED data only on November 10 and cannot be used for the November 6 forecasts. Valid original-source evidence for that month's official report time has not yet been obtained, so it remains PARTIAL; this does not affect the common cutoff used here.

The long-format table of raw levels is in `data/verified/asof_2026-11-06_0900_et.csv`, with the key summary in `data/manifests/cutoff_information_set.csv`. No model features were calculated.

## Remaining issues and their implications

1. **ICSA week of 2017-03-18.** ALFRED's 2017-03-23 record is 258000, while the official archived report gives 261000. The following week's report also states that the prior week's unrevised value was 261000. Current evidence is insufficient to establish the complete release timeline behind the early-value discrepancy. Both sources are retained without overwriting the original values. None of the 237 checked origins selected the disputed interval.
2. **ICSA week of 2018-03-17.** DOL first released 229000 on 2018-03-22; the ALFRED export begins with the revised value of 227000 on 2018-03-29. The first-release observation is stored separately in release_calendar. The official March 29 report explicitly revises 229000 to 227000, verifying the 227000 used at subsequent origins. No new continuous ALFRED vintage interval was fabricated.
3. **Exact intraday times remain unavailable for some early ICSA first releases and non-routine revisions.** These records remain PARTIAL. When an earlier vintage date precedes a later origin's date, the daily boundary establishes availability before 09:00 on that later date; the actual time remains blank. Same-day 09:00 availability always requires official timing evidence. The reasoning is recorded in `eligibility_basis`; 08:30 was not imputed.
4. **The original CES ZIP was not retained.** All originally extracted files are retained, and the BLS vintage-format documentation has been obtained. The missing ZIP does not prevent verification of the existing targets.
5. **Some BLS URLs returned an HTTP 200 homepage rather than the requested report.** These were recorded as invalid responses, not successful report downloads. Key gaps were checked using normally accessible official PDFs or existing local PDFs. Earlier 403 logs are retained; access controls were not bypassed.

See `data/manifests/missing_data_report.csv` for the complete issue list. MISSING includes two expected monthly non-releases; it does not mean a program should fill them automatically.

## Readiness to begin writing code

**The core data are ready for writing data-processing and modeling code.** Industry snapshots, first-release employment targets, FOMC labels, and the necessary levels at the common cutoff and checked historical origins are available. This is a data-availability assessment, not a claim that models have been implemented or backtests completed for all four horizons.

The project code must still select vintages by cutoff, apply the joint-release and missing-data rules, respect the training-period exclusions, maintain common training and evaluation samples for both regressions, and check actual valid forecast counts. Features, p selection, model fitting, and forecast errors have not yet been computed at this stage.

## Evidence and review

New evidence is concentrated in `data/release_records/verification_2026-11-23/`. Most DOL files contain first-page text snapshots with the full response hash, rather than complete PDFs. Full PDFs are retained separately for exceptional reports and FOMC minutes. BLS files mostly contain headers and body excerpts, with a complete text copy for the joint release. FRED metadata is saved as original HTML.

Every new file has an inventory or retrieval record, with original download times explicitly left blank when unknown. Official source links and local SHA-256 values in `source_inventory.csv` support subsequent review. Original files and existing project code remain unchanged. Temporary verification programs remain in an independent working directory and are not added to the project.
