# Forecasting U.S. Nonfarm Payroll Employment

DATASCI 507 final project: real-time employment forecasting, industry recovery, and Federal Reserve decisions.

## Overview

The main question is whether unemployment, initial unemployment insurance claims, and inflation improve payroll forecasts beyond recent employment changes. The project compares a naive benchmark, an employment-only regression, and a regression adding those indicators. Separate direct models cover horizons of one to four months.

Historical evaluation uses information available at each forecast origin and first-release payroll changes. Each horizon has 21 test forecasts across the January 2025-October 2026 target range; the omitted month differs by horizon. The employment-only model has the lowest MAE and RMSE at all four horizons in this sample. See [test metrics](results/test_metrics.csv).

The study is retrospective. The lag order, p = 3, was selected using only information available by October 4, 2024, and frozen during this project in November 2026. It was not selected or preregistered in 2024.

Additional analyses describe the 11 CES supersectors and compare FOMC decision baselines, multinomial logit models, and illustrative Taylor rules. These results describe associations, not causal effects. The [final Proposal](docs/DATASCI_507_Project_Proposal_Final_Submission.pdf) defines the research specification.

## Repository structure

| Location | Contents |
| --- | --- |
| Root Python scripts | Cleaning, forecasting, analysis, imports, and outcome checks |
| `data/origanal/` | Original snapshots; the existing directory spelling is retained |
| `data/vintages/` | Four ALFRED version exports and their README files |
| `data/manifests/` | Release calendar, source inventory, metadata, and coverage checks |
| `data/release_records/` | Official source evidence and documented exceptions |
| `data/verified/` | Audited information snapshots |
| `data/processed/` | Frozen cleaned data, targets, and real-time panels |
| `data/post_cutoff/` | New manual import batches and confirmations, created after release |
| `results/` | Frozen predictions, metrics, analysis tables, and metadata |
| `figures/` | Analysis figures |
| `test/data/processed/` | Ignored local exercises, including simulated outcomes |

`.venv/`, IDE files, the large CES archive, and local exercises are excluded from version control. See [data documentation](data/README.md) for source details and exceptions.

## Environment setup

Formal generation uses Python **3.9.6** and the seven pinned packages in [requirements.txt](requirements.txt). Use a Python 3.9.6 executable for the first command; check that `python3.9` resolves to that version.

```bash
python3.9 -m venv .venv
./.venv/bin/python --version
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
```

The final check should report `No broken requirements found.` Run the commands below from the repository root. Script data paths are resolved from each script's location, and stored provenance paths are relative to the project root.

## Workflow

These are the ten existing analysis and prediction scripts. Event-dependent steps require the inputs and dates described below.

| Order | Script | Purpose |
| --- | --- | --- |
| 1 | [clean_employment.py](clean_employment.py) | Clean total employment and 11 sector snapshots |
| 2 | [clean_macro.py](clean_macro.py) | Clean historical vintages and attach release evidence |
| 3 | [build_realtime_data.py](build_realtime_data.py) | Build frozen employment and FOMC information panels |
| 4 | [forecast_employment.py](forecast_employment.py) | Select p, backtest three methods, and run training sensitivities |
| 5 | [make_future_forecast.py](make_future_forecast.py) | Freeze November 2026-February 2027 payroll forecasts and empirical ranges |
| 6 | [analyze_employment.py](analyze_employment.py) | Describe aggregate employment and sector recovery |
| 7 | [analyze_fomc.py](analyze_fomc.py) | Describe decisions and evaluate two chronological baselines |
| 8 | [analyze_fomc_extension.py](analyze_fomc_extension.py) | Evaluate logit, Taylor rules, turning points, and paired tests |
| 9 | [forecast_fomc_december_2026.py](forecast_fomc_december_2026.py) | Replay October or generate the December policy forecast |
| 10 | [validate_results.py](validate_results.py) | Check the November payroll forecast and rescore with revised outcomes |

For the included frozen historical outputs and payroll forecasts, run:

```bash
./.venv/bin/python clean_employment.py
./.venv/bin/python clean_macro.py
./.venv/bin/python build_realtime_data.py
./.venv/bin/python forecast_employment.py
./.venv/bin/python make_future_forecast.py
./.venv/bin/python analyze_employment.py
./.venv/bin/python analyze_fomc.py
./.venv/bin/python analyze_fomc_extension.py
```

These commands verify existing bundles. New payroll forecasts must be generated before December 4, 2026, at 08:30 ET; existing forecasts remain verifiable afterward.

October FOMC replay is available independently of the December release:

```bash
./.venv/bin/python forecast_fomc_december_2026.py --mode replay
```

`realtime_utils.py` is an imported library, not a separate workflow step. Despite its name, `download_post_cutoff_data.py` is now an **offline import tool**. `record_fomc_december_2026_outcome.py` is the additional post-statement step. `bls_archive_batch.py` and `download_remaining_sources.py` are historical collection tools and are not required for ordinary reproduction.

## Frozen outputs and repeated runs

A complete existing bundle is verified without rewriting it or updating generation timestamps. Missing parts, changed sources, altered output hashes, or failed checks cause an error rather than replacement. Keep the supplied frozen data and results as the starting point for reproduction.

The import tool creates a new batch on each invocation; existing batches remain unchanged. Reuse one batch manifest for downstream commands and repeat verification. FOMC exercise directories include a code hash, preserving older exercises after a code revision. Outcome exercises also use forecast and confirmation hashes to separate hypothetical decisions.

Figures are checked for existence during verification. They are not regenerated or compared pixel by pixel across computers. Generation hashes remain provenance records.

## Cross-environment reproduction

Formal generation uses the fixed project environment. Verification of saved outputs can run in other environments with the required dependencies; version differences are reported. Stored artifact hashes remain strict integrity checks. Numerical recomputation uses the tolerance specified by each script, not a universal promise of agreement to `1e-11`.

Generating a new October replay performs new fits; an existing complete replay verifies without fitting. For new replay comparisons in a different environment, information fields, predicted classes, and integer audit fields, including iteration counts, must match. Probabilities and floating fit-audit fields use `atol=1e-6, rtol=0`; the reference environment retains `atol=1e-12, rtol=1e-12`.

A replay test using Python 3.14.6, NumPy 2.4.6, pandas 3.0.3, SciPy 1.18.0, and scikit-learn 1.9.0 passed all 166 comparisons. Its maximum probability difference was approximately `5.29e-10`. This is an observed result, not a guarantee for every library version. Different iteration counts are not silently accepted.

If scikit-learn no longer supports `multi_class`, replay omits that argument only after checking that all three training classes are present. The multinomial objective and frozen parameters are retained, and the compatibility path is recorded. DRYRUN and LIVE forecast generation continue to use the original fixed-environment fitter.

## December 4: manual data import and payroll validation

After the November Employment Situation release at **2026-12-04 08:30 ET**:

1. Manually export PAYEMS, UNRATE, ICSA, and CPIAUCNS from ALFRED using **Observations by Real-Time Period**. Preserve all previously recorded version keys and coverage from January 2013 onward; a current snapshot is insufficient.
2. Keep each CSV with its paired README. `File Created` is in the README and uses US Central time. Because formal imports require a timestamp strictly after release and headers have minute precision, the earliest accepted minute is **07:31 CST / 08:31 ET**.
3. Save the BLS November employment report as a PDF. Its file hash and saved-time proxy are recorded; its content is not parsed automatically.
4. Place the files in a new inbox, for example `data/post_cutoff/inbox_20261204/`:

```text
PAYEMS_vintages.csv       PAYEMS_README.txt
UNRATE_vintages.csv       UNRATE_README.txt
ICSA_vintages.csv         ICSA_README.txt
CPIAUCNS_vintages.csv      CPIAUCNS_README.txt
BLS_Employment_2026-11.pdf
```

Import them locally:

```bash
./.venv/bin/python download_post_cutoff_data.py --mode live \
  --input-dir data/post_cutoff/inbox_20261204 \
  --bls-pdf data/post_cutoff/inbox_20261204/BLS_Employment_2026-11.pdf
```

Replace `PATH_TO_IMPORTED_MANIFEST` below with the actual path printed by the importer. Use that same manifest for both tasks:

```bash
./.venv/bin/python forecast_fomc_december_2026.py --mode live \
  --manifest PATH_TO_IMPORTED_MANIFEST

./.venv/bin/python validate_results.py --mode live \
  --manifest PATH_TO_IMPORTED_MANIFEST \
  --confirmation data/post_cutoff/confirmations/employment_20261204.json
```

Before validation, manually read the BLS headline and create the confirmation file. This template is intentionally incomplete until the observed values and hashes are entered:

```json
{
  "schema_version": 1,
  "manifest_sha256": "COPY_IMPORTED_MANIFEST_SHA256",
  "bls_pdf_sha256": "COPY_PDF_SHA256_FROM_MANIFEST",
  "target_month": "2026-11",
  "report_date": "2026-12-04",
  "initial_payroll_change_thousands": null,
  "units": "thousands of persons",
  "verification_method": "manual_bls_pdf_check",
  "verified_at_utc": "ENTER_ACTUAL_TIME_WITH_UTC_OFFSET"
}
```

Validation differences November and October levels within the December 4 vintage, checks the manual headline, and compares the three frozen h=1 forecasts and both empirical ranges. The RMSE range is the primary check. These ranges do not guarantee a future coverage probability.

Revised-outcome sensitivity uses the December 4 vintage to rescore the original 252 test forecasts, without refitting or recalibrating ranges. Errors in the new validation outputs are **actual minus prediction**; the older backtest's stored `error` uses the opposite sign and is not reused.

Review and publish the December FOMC forecast before **2026-12-09 14:00 ET**. Scripts record local generation times; remote publication is handled by the author. Older frozen inputs and predictions remain unchanged.

### December 4 result

The first-release nonfarm payroll change for **2026-11** was **-6.0 thousand persons**, recorded in the **2026-12-04** vintage. The exact first-release time is not recorded in the specified frozen files (`target_first_release_datetime_et` is blank and `release_facts.payroll_report_release_datetime_et` is null).

LIVE input manifest: `data/post_cutoff/LIVE_20261204T175452Z_6de2c1d0d694/manifest.json`.

Employment changes, forecasts, errors, interval endpoints, MAE, and RMSE are in thousands of persons, displayed to one decimal. Forecast errors in this table are **forecast minus actual**.

| Method | November forecast | Forecast minus actual | ±RMSE interval | Actual inside? | Quantile interval | Actual inside? |
| --- | ---: | ---: | --- | --- | --- | --- |
| naive | 165.0 | +171.0 | [42.2, 287.8] | No | [32.0, 301.0] | No |
| employment-only | 155.6 | +161.6 | [54.1, 257.1] | No | [-22.0, 251.9] | Yes |
| full | 167.9 | +173.9 | [54.4, 281.4] | No | [-43.5, 239.0] | Yes |

September and October changes in the 2026-12-04 vintage:

| Target month | First release | Revised value |
| --- | ---: | ---: |
| 2026-09 | 29.0 | 3.0 |
| 2026-10 | 165.0 | 144.0 |

Test scores using revised outcomes from the 2026-12-04 vintage (21 forecasts per method and horizon):

| Horizon | naive MAE | naive RMSE | employment-only MAE | employment-only RMSE | full MAE | full RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 144.1 | 165.9 | 132.4 | 150.3 | 148.0 | 165.7 |
| 2 | 130.2 | 152.2 | 122.0 | 142.3 | 129.8 | 153.7 |
| 3 | 127.6 | 146.2 | 126.0 | 144.2 | 132.4 | 150.3 |
| 4 | 131.8 | 153.1 | 126.6 | 148.5 | 130.9 | 152.0 |

The employment-only model has the lowest MAE and RMSE at all four horizons in these revised-outcome scores.

All 44 recorded validation checks passed.

A single monthly outcome cannot establish interval coverage.

## Offline exercises

### Verify an existing local exercise

If both exercise bundles already exist in your working copy, verify them without supplying a new manifest:

```bash
./.venv/bin/python forecast_fomc_december_2026.py --mode dryrun
./.venv/bin/python validate_results.py --mode dryrun
```

These exercises are ignored local files and are absent from a fresh clone. If only one bundle exists, reuse its recorded import manifest for the missing step. The FOMC metadata records `bundle_manifest`; payroll-validation metadata records `manifest_path`.

### Create the first exercise

Use the following sequence only when neither exercise output exists. Create one clearly labelled import from the existing historical files:

```bash
./.venv/bin/python download_post_cutoff_data.py --mode dryrun
```

Reuse its printed manifest, replacing `PATH_TO_DRYRUN_IMPORT_MANIFEST`:

```bash
./.venv/bin/python forecast_fomc_december_2026.py --mode dryrun \
  --manifest PATH_TO_DRYRUN_IMPORT_MANIFEST

./.venv/bin/python validate_results.py --mode dryrun \
  --manifest PATH_TO_DRYRUN_IMPORT_MANIFEST
```

For later verification, return to the first subsection. A newly created batch is a different input and will not replace an existing exercise. November is absent in the historical exercise: its actual, error, and range-hit fields stay empty, with status `NOT_AVAILABLE_DRYRUN`.

For an outcome exercise, use the December DRYRUN **forecast** manifest printed by the forecaster and a confirmation with `is_simulated: true`. Supply a hypothetical Hike, Cut, or Hold and consistent new endpoints; record the actual exercise time rather than a fictitious future verification time.

```bash
./.venv/bin/python record_fomc_december_2026_outcome.py --mode dryrun \
  --forecast-manifest PATH_TO_DRYRUN_FORECAST_MANIFEST \
  --confirmation PATH_TO_SIMULATED_CONFIRMATION
```

All exercise outputs remain under ignored `test/data/processed/`. They are not actual outcomes or valid prospective forecasts.

## December 9: actual FOMC outcome

After **2026-12-09 14:00 ET**, manually check the official statement and fill a separate confirmation. Rates are percentages, such as `3.75`, not fractions such as `0.0375`. This template contains no assumed decision or target range:

```json
{
  "schema_version": 1,
  "forecast_manifest_sha256": "COPY_FORMAL_FORECAST_MANIFEST_SHA256",
  "decision_date": "2026-12-09",
  "actual_decision": "ENTER_Hike_Cut_OR_Hold",
  "new_target_lower": null,
  "new_target_upper": null,
  "target_units": "percent",
  "statement_url": "COPY_ACTUAL_FED_STATEMENT_URL",
  "verified_at_utc": "ENTER_ACTUAL_TIME_WITH_UTC_OFFSET",
  "is_simulated": false
}
```

The verification time must be strictly after the statement and not in the future. Formal confirmation requires the meeting-dated monetary-statement press-release HTML or statement PDF URL; generic Fed pages are rejected. Its contents still require manual checking. The script checks that the class agrees with the change from the frozen pre-meeting target range. An optional `forecast_commit` field records a user-provided commit reference, without checking it remotely.

```bash
./.venv/bin/python record_fomc_december_2026_outcome.py --mode live \
  --forecast-manifest results/fomc_december_2026.metadata.json \
  --confirmation data/post_cutoff/confirmations/fomc_20261209.json
```

Here `--forecast-manifest` is prediction metadata, distinct from the data-import manifest used on December 4. The recorder creates eight comparison rows, a checks CSV, and outcome metadata. It leaves the original forecast and historical panel unchanged. Correctness on one meeting is a case study, not evidence of general classification accuracy.

### December 9 result

On **2026-12-09**, the actual decision was **Hike (+25 basis points)**. The target range moved from **3.75%–4.00%** to **4.00%–4.25%**. [Federal Reserve statement](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm).

| Method | Forecast | Actual | Correct? |
| --- | --- | --- | --- |
| expanding_majority | Hold | Hike | No |
| previous_decision | Hold | Hike | No |
| logit_m1 | Cut | Hike | No |
| logit_m2 | Hike | Hike | Yes |
| taylor_r1 | Hike | Hike | Yes |
| taylor_r2 | Hike | Hike | Yes |
| logit_m1_noelb | Cut | Hike | No |
| logit_m2_noelb | Hold | Hike | No |

Correct predictions: **3 of 8 methods**.

This single meeting is a case study and does not provide evidence of general classification accuracy.

## Data sources and documented exceptions

Sources include [BLS CES](https://www.bls.gov/ces/), [FRED](https://fred.stlouisfed.org/), [ALFRED](https://alfred.stlouisfed.org/), [DOL unemployment insurance releases](https://oui.doleta.gov/), and [Federal Reserve FOMC statements](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm). Saved evidence and hashes document the versions used.

Payroll levels are seasonally adjusted and measured in thousands of persons. Initial claims are seasonally adjusted counts; CPIAUCNS is not seasonally adjusted. Observation dates, release times, vintage dates, export times, imports, and forecast generation times have different meanings and are stored separately.

The October 2025 unemployment and CPI gaps remain missing. The jointly released October/November 2025 payroll estimates require removing the October anchor, producing different missing target months across horizons. The April 2020 initial payroll print and later correction are preserved separately. Date-only vintage evidence is not treated as a known intraday publication time. See [data documentation](data/README.md) and [collection report](DATA_COLLECTION_REPORT.md).

## Local-only CES vintage archive

The 226 extracted files in `data/vintages/cesvinall_bls/` are excluded because of their size. The normal analysis and forecasting workflow reads the committed ALFRED exports and verified records, not this directory, so it is not required for that reproduction.

To repeat the original CES source-file audit, obtain the [official archive](https://www.bls.gov/web/empsit/cesvinall.zip), extract it into that directory, and compare paths and SHA-256 values with `data/manifests/source_inventory.csv`. The hashes identify the recorded copies; an updated archive may have different hashes. See the [CES vintage guide](https://www.bls.gov/web/empsit/cesvininfo.htm).

## AI use

AI tools were used. OpenAI Codex ran most of the Python code to my specifications, and Anthropic's Claude helped to find the mistake in the methods, check results. 

## License

The code is licensed under the [MIT License](LICENSE). The data are public data from FRED/ALFRED, BLS, and the Federal Reserve and remain subject to their respective sources' terms.
