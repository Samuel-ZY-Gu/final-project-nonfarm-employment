"""Select one lag order and evaluate direct, real-time employment forecasts.

Read only the two frozen forecasting inputs. Save historical predictions and
an immutable model specification; future forecasts belong in a separate file.
"""

import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "results"
ET = "America/New_York"
SELECTION_CUTOFF = pd.Timestamp("2024-10-04T09:00:00-04:00")
TRAIN_START = "2015-01"
VALIDATION_RANGE = ("2022-01", "2024-09")
TEST_RANGE = ("2025-01", "2026-10")
HORIZONS = (1, 2, 3, 4)
CANDIDATE_P = (1, 2, 3)
PAYROLL_FEATURES = ["payroll_change_lag0", "payroll_change_lag1", "payroll_change_lag2"]
MACRO_FEATURES = ["unrate_monthly_change", "claims_reference_change", "cpi_yoy"]
FEATURES = PAYROLL_FEATURES + MACRO_FEATURES
ACTUAL = "target_first_release_change_thousands"
RELEASE = "target_first_release_datetime_et"
MODELS = ("naive", "employment_only", "full")
PANDEMIC_RULES = {"primary": "2021-12", "shorter_exclusion": "2021-06", "no_exclusion": None}
INPUT_NAMES = ("employment_forecast_panel.csv", "first_release_targets.csv")
CSV_COUNTS = {
    "validation_predictions.csv": 366,
    "validation_scores.csv": 12,
    "test_predictions.csv": 252,
    "test_metrics.csv": 12,
    "training_sensitivity_predictions.csv": 336,
    "training_sensitivity_metrics.csv": 16,
    "training_audit.csv": 374,
}
ARTIFACTS = tuple(CSV_COUNTS) + ("frozen_model_spec.json",)
MANIFEST = "forecast_run.metadata.json"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _aware_time(value):
    stamp = pd.Timestamp(value)
    _require(not pd.isna(stamp) and stamp.tzinfo is not None,
             "Cutoff and publication times must include a timezone.")
    return stamp.tz_convert(ET)


def _parse_times(frame, column, allow_missing=False):
    values = [pd.NaT if pd.isna(value) else _aware_time(value) for value in frame[column]]
    frame[column] = pd.to_datetime(pd.Series(values, index=frame.index), utc=True).dt.tz_convert(ET)
    _require(allow_missing or frame[column].notna().all(), "Missing time: " + column)


def _check_features(frame):
    _require(set(FEATURES).issubset(frame.columns), "Feature columns are missing.")
    values = frame[FEATURES].to_numpy(dtype=float)
    _require(np.isfinite(values).all(), "Features must all be finite; no rows may be dropped.")


def _pandemic_mask(frame, rule):
    _require(rule in PANDEMIC_RULES, "Unknown pandemic rule: " + str(rule))
    end = PANDEMIC_RULES[rule]
    if end is None:
        return pd.Series(False, index=frame.index)
    return (frame["anchor_month"].between("2020-03", end)
            | frame["target_month"].between("2020-03", end))


def _input_hashes(panel_path, targets_path):
    return {
        "data/processed/employment_forecast_panel.csv": _sha256(panel_path),
        "data/processed/first_release_targets.csv": _sha256(targets_path),
    }


def load_forecast_data(panel_path=None, targets_path=None):
    """Return checked inputs and their hashes, without changing the source files."""
    panel_path = DATA_DIR / INPUT_NAMES[0] if panel_path is None else Path(panel_path)
    targets_path = DATA_DIR / INPUT_NAMES[1] if targets_path is None else Path(targets_path)
    hashes = _input_hashes(panel_path, targets_path)
    panel = pd.read_csv(panel_path)
    targets = pd.read_csv(targets_path)
    _require(len(panel) == 564 and len(targets) == 142, "Frozen input row counts changed.")
    for frame, columns in [(panel, ["anchor_month", "target_month"]), (targets, ["target_month"])]:
        for column in columns:
            _require(frame[column].astype(str).str.fullmatch(r"\d{4}-(0[1-9]|1[0-2])").all(),
                     "Invalid monthly date: " + column)
    for column in FEATURES + [ACTUAL, "days_to_first_release"]:
        panel[column] = pd.to_numeric(panel[column], errors="raise")
    _check_features(panel)
    panel["horizon"] = pd.to_numeric(panel["horizon"], errors="raise")
    _require(panel["horizon"].isin(HORIZONS).all(), "Horizons must be 1, 2, 3 or 4.")
    _require(not panel.duplicated(["anchor_month", "horizon"]).any(), "Duplicate forecast pairs.")
    _require(panel.groupby("anchor_month").size().eq(4).all(), "Each origin needs four horizons.")
    expected_months = pd.PeriodIndex(panel["anchor_month"], freq="M") + panel["horizon"].to_numpy()
    _require((expected_months.astype(str) == panel["target_month"]).all(), "Target month alignment failed.")
    _parse_times(panel, "cutoff_datetime_et")
    _parse_times(panel, RELEASE, allow_missing=True)
    _parse_times(targets, RELEASE)
    _require(not targets["target_month"].duplicated().any(), "Duplicate target months.")
    _require(targets["verification_status"].eq("VERIFIED").all(), "Targets must be verified.")
    targets[ACTUAL] = pd.to_numeric(targets[ACTUAL], errors="raise")
    _require(np.isfinite(targets[ACTUAL]).all(), "Target values must be finite.")
    same_vintage_change = (targets["target_current_payems_level"]
                           - targets["target_previous_payems_level_same_vintage"])
    _require(np.array_equal(targets[ACTUAL], same_vintage_change), "Target same-vintage differences changed.")
    lookup = targets.set_index("target_month")
    expected_actual = panel["target_month"].map(lookup[ACTUAL])
    expected_release = panel["target_month"].map(lookup[RELEASE])
    _require(np.array_equal(panel[ACTUAL], expected_actual, equal_nan=True), "Target labels disagree across inputs.")
    _require(((panel[RELEASE] == expected_release)
              | (panel[RELEASE].isna() & expected_release.isna())).all(), "Target release times disagree.")
    released = expected_actual.notna()
    _require(panel["target_status"].eq(np.where(released, "RELEASED", "PENDING")).all(),
             "Target status disagrees with the target table.")
    expected_days = (panel[RELEASE] - panel["cutoff_datetime_et"]).dt.total_seconds() / 86400
    _require(np.allclose(panel["days_to_first_release"], expected_days, equal_nan=True, atol=1e-8, rtol=0),
             "Days to first release disagree with timestamps.")
    _require((expected_days.loc[released] > 0).all(), "A forecast target was already public at its origin.")
    common = panel.groupby("anchor_month")[["cutoff_datetime_et"] + FEATURES].nunique(dropna=False)
    _require(common.eq(1).all().all(), "Origin predictors differ between horizons.")
    _require("2025-10" not in set(panel["anchor_month"]), "The unavailable October 2025 origin must be absent.")
    for phase, flag in [("validation", "validation_score_eligible"), ("test", "test_score_eligible")]:
        eligible = panel.index.isin(_score_rows(panel, phase).index)
        _require((panel[flag] == eligible).all(), "Scoring eligibility changed: " + phase)
    _require(hashes == _input_hashes(panel_path, targets_path), "Inputs changed while being read.")
    return panel.sort_values(["anchor_month", "horizon"]), targets.sort_values("target_month"), hashes


def select_training_rows(panel, fit_cutoff, horizon, pandemic_rule):
    """Select one common training set before choosing p or a regression model."""
    cutoff = _aware_time(fit_cutoff)
    _require(horizon in HORIZONS, "Invalid training horizon.")
    _check_features(panel)
    prior = panel.loc[(panel["horizon"] == horizon) & (panel["anchor_month"] >= TRAIN_START)
                      & (panel["cutoff_datetime_et"] < cutoff)]
    public = prior.loc[np.isfinite(prior[ACTUAL]) & (prior[RELEASE] < cutoff)]
    excluded = _pandemic_mask(public, pandemic_rule)
    training = public.loc[~excluded].sort_values("anchor_month").copy()
    _require(not training.empty, "No eligible training pairs at " + cutoff.isoformat())
    row_ids = ["{}|{}|{}".format(row.anchor_month, row.horizon, row.target_month)
               for row in training.itertuples()]
    audit = {
        "cutoff_datetime_et": cutoff.isoformat(), "horizon": int(horizon), "pandemic_rule": pandemic_rule,
        "n_prior_origins": len(prior), "n_not_yet_public": len(prior) - len(public),
        "n_public_pairs": len(public), "n_pandemic_excluded": int(excluded.sum()),
        "n_train": len(training), "feature_rows_removed": 0,
        "first_training_anchor": training["anchor_month"].min(),
        "last_training_anchor": training["anchor_month"].max(),
        "max_target_release_datetime_et": training[RELEASE].max().isoformat(),
        "max_training_cutoff_datetime_et": training["cutoff_datetime_et"].max().isoformat(),
        "training_rows_sha256": hashlib.sha256(("\n".join(row_ids) + "\n").encode()).hexdigest(),
    }
    return training, audit


def fit_predict_models(training, prediction_row, p, horizon, model_names):
    """Fit requested models on the common rows; predict one direct horizon."""
    _require(p in CANDIDATE_P and horizon in HORIZONS, "Invalid p or horizon.")
    _require(bool(model_names) and set(model_names).issubset(MODELS), "Unknown or empty model list.")
    _require(len(set(model_names)) == len(model_names), "Duplicate models requested.")
    _check_features(training)
    _check_features(pd.DataFrame([prediction_row]))
    cutoff = _aware_time(prediction_row["cutoff_datetime_et"])
    _require(training["horizon"].eq(horizon).all() and prediction_row["horizon"] == horizon,
             "Direct forecasts require horizon-specific training pairs.")
    _require(np.isfinite(training[ACTUAL]).all() and (training[RELEASE] < cutoff).all()
             and (training["cutoff_datetime_et"] < cutoff).all(), "Training contains unavailable information.")
    if set(model_names) - {"naive"}:
        try:
            from sklearn.linear_model import LinearRegression
        except ImportError as error:
            raise ImportError("scikit-learn is required. Install the approved project dependencies before running forecasts.") from error
    predictions = []
    for model in model_names:
        if model == "naive":
            estimate = float(prediction_row["payroll_change_lag0"])
        else:
            columns = PAYROLL_FEATURES[:p] + (MACRO_FEATURES if model == "full" else [])
            _require(len(training) > len(columns) + 1, "Insufficient observations for regression.")
            estimator = LinearRegression(fit_intercept=True)
            x = training[columns].to_numpy(dtype=float)
            # Preserve the dense rank cutoff used by scikit-learn 1.6.1.
            if "tol" in estimator.get_params():
                estimator.set_params(tol=max(x.shape) * np.finfo(x.dtype).eps)
            estimator.fit(x, training[ACTUAL].to_numpy(dtype=float))
            estimate = float(estimator.predict(prediction_row[columns].to_numpy(dtype=float).reshape(1, -1))[0])
        _require(np.isfinite(estimate), "A model produced a non-finite prediction.")
        predictions.append({"model": model, "prediction": estimate,
                            "n_train": 0 if model == "naive" else len(training)})
    return predictions


def _score_rows(panel, phase):
    _require(phase in ("validation", "test", "training_sensitivity"), "Unknown backtest phase.")
    start, end = VALIDATION_RANGE if phase == "validation" else TEST_RANGE
    mask = panel["target_month"].between(start, end) & panel[ACTUAL].notna() & panel[RELEASE].notna()
    if phase == "validation":
        mask &= ~_pandemic_mask(panel, "primary")
        mask &= (panel["cutoff_datetime_et"] < SELECTION_CUTOFF) & (panel[RELEASE] < SELECTION_CUTOFF)
    return panel.loc[mask].sort_values(["anchor_month", "horizon"])


def run_backtest(panel, phase, p_values, pandemic_rule, model_names):
    """Return row-level predictions and one audit row per origin/horizon."""
    _require(bool(p_values) and len(set(p_values)) == len(p_values)
             and set(p_values).issubset(CANDIDATE_P), "Invalid candidate lag orders.")
    if phase == "training_sensitivity":
        _require(set(model_names) == {"employment_only", "full"}, "Sensitivity excludes the unfitted Naive model.")
    rows = _score_rows(panel, phase)
    predictions, audits = [], []
    for _, row in rows.iterrows():
        horizon = int(row["horizon"])
        training, audit = select_training_rows(panel, row["cutoff_datetime_et"], horizon, pandemic_rule)
        audit_id = "{}|{}|{}|h{}".format(phase, pandemic_rule, audit["cutoff_datetime_et"], horizon)
        audit.update({"phase": phase, "training_audit_id": audit_id})
        audits.append(audit)
        for p in p_values:
            for result in fit_predict_models(training, row, p, horizon, model_names):
                predictions.append({
                    "phase": phase, "pandemic_rule": pandemic_rule, "p": int(p),
                    "origin_id": row["origin_id"], "anchor_month": row["anchor_month"],
                    "cutoff_datetime_et": audit["cutoff_datetime_et"], "horizon": horizon,
                    "target_month": row["target_month"], **result, ACTUAL: float(row[ACTUAL]),
                    RELEASE: row[RELEASE].isoformat(), "days_to_first_release": float(row["days_to_first_release"]),
                    "error": result["prediction"] - float(row[ACTUAL]),
                    "n_common_train": len(training), "training_audit_id": audit_id,
                    "training_rows_sha256": audit["training_rows_sha256"],
                })
    return pd.DataFrame(predictions), pd.DataFrame(audits)


def evaluate_predictions(predictions, actual_column):
    """Compute errors from the named actual column, never from a stored error."""
    groups = ["phase", "pandemic_rule", "p", "model", "horizon"]
    _require(not predictions.empty, "No predictions to evaluate.")
    _require(np.isfinite(predictions[["prediction", actual_column, "days_to_first_release"]].to_numpy(dtype=float)).all(),
             "Evaluation requires finite predictions, actuals and release delays.")
    metrics = []
    for key, rows in predictions.groupby(groups, sort=True):
        error = rows["prediction"].to_numpy() - rows[actual_column].to_numpy()
        days = rows["days_to_first_release"]
        metrics.append({**dict(zip(groups, key)), "actual_column": actual_column, "n_predictions": len(rows),
                        "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))),
                        "mean_days_to_first_release": float(days.mean()),
                        "min_days_to_first_release": float(days.min()), "max_days_to_first_release": float(days.max())})
    return pd.DataFrame(metrics)


def select_lag_order(panel, selection_cutoff):
    """Choose p once from employment-only validation MAEs, before the test period."""
    cutoff = _aware_time(selection_cutoff)
    _require(cutoff == SELECTION_CUTOFF, "Lag selection must use the fixed October 2024 cutoff.")
    bounded = panel.loc[panel["cutoff_datetime_et"] < cutoff].copy()
    unavailable = ~(bounded[RELEASE] < cutoff)
    bounded.loc[unavailable, ACTUAL] = np.nan
    bounded.loc[unavailable, RELEASE] = pd.NaT
    predictions, audit = run_backtest(bounded, "validation", CANDIDATE_P, "primary", ("employment_only",))
    counts = predictions.groupby(["p", "horizon"]).size().to_dict()
    expected = {(p, h): count for p in CANDIDATE_P for h, count in zip(HORIZONS, (32, 31, 30, 29))}
    _require(counts == expected, "Validation counts must be 32/31/30/29 for every p.")
    scores = evaluate_predictions(predictions, ACTUAL)
    mean_mae = {str(p): float(scores.loc[scores["p"] == p, "mae"].mean()) for p in CANDIDATE_P}
    selected = min(CANDIDATE_P, key=lambda p: (mean_mae[str(p)], p))
    scores["equal_weight_mean_mae"] = scores["p"].astype(str).map(mean_mae)
    scores["selected"] = scores["p"].eq(selected)
    selection = {"selected_p": selected, "mean_mae_by_p": mean_mae,
                 "selection_cutoff_datetime_et": cutoff.isoformat()}
    return selection, predictions, scores, audit


def _environment():
    environment = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "scikit-learn"):
        try:
            environment[package] = version(package)
        except PackageNotFoundError:
            environment[package] = "NOT_INSTALLED"
    return environment


def _json_text(payload):
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _write_json(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(_json_text(payload))


def _write_csv(name, frame):
    _require(len(frame) == CSV_COUNTS[name], "Unexpected output row count: " + name)
    frame.to_csv(OUTPUT_DIR / name, index=False, mode="x")


def freeze_specification(selection, source_hashes):
    """Save the validation-only choice before any test-period model is fitted."""
    p = int(selection["selected_p"])
    specification = {
        "schema_version": 1, "status": "FROZEN", **selection,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs_sha256": source_hashes, "code_sha256": _sha256(Path(__file__)), "environment": _environment(),
        "validation_artifacts_sha256": {name: _sha256(OUTPUT_DIR / name)
                                        for name in ("validation_predictions.csv", "validation_scores.csv")},
        "candidate_p": list(CANDIDATE_P), "horizons": list(HORIZONS), "train_anchor_start": TRAIN_START,
        "validation_target_range": list(VALIDATION_RANGE), "test_target_range": list(TEST_RANGE),
        "selection_criterion": "Equal-weight mean of four unrounded employment-only horizon MAEs",
        "tie_break": "Smaller p", "estimator": "sklearn.linear_model.LinearRegression",
        "dense_rank_cutoff": "max(n_training_rows, n_features) * float64 machine epsilon; scikit-learn 1.6.1 behavior",
        "fit_intercept": True, "prediction_method": "Separate direct regression for each horizon",
        "model_variables": {"naive": [PAYROLL_FEATURES[0]], "employment_only": PAYROLL_FEATURES[:p],
                            "full": PAYROLL_FEATURES[:p] + MACRO_FEATURES},
        "feature_units": {**{name: "thousands of persons" for name in PAYROLL_FEATURES},
                          "unrate_monthly_change": "percentage points per month",
                          "claims_reference_change": "persons", "cpi_yoy": "percent"},
        "primary_pandemic_rule": "primary", "pandemic_start": "2020-03", "pandemic_end_by_rule": PANDEMIC_RULES,
        "pandemic_exclusion": "Exclude if either anchor or target month is inside the inclusive interval",
        "training_availability": "Target first-release timestamp < fit cutoff; original origin cutoff < fit cutoff",
        "feature_policy": "Original-origin values; all six features finite; no deletion, filling or revised snapshots",
        "sensitivity_policy": "Same selected p and test rows; only employment_only and full regressions",
        "actual_units": "thousands of persons", "error_definition": "prediction minus actual",
        "revised_actual_scoring": "Deferred to validate_results.py; predictions are not refitted",
        "future_forecasts": "Not generated here; require the linked COMPLETE run manifest",
    }
    path = OUTPUT_DIR / "frozen_model_spec.json"
    _write_json(path, specification)
    return path, _sha256(path)


def _acceptance_checks(panel):
    checks = {"feature_rows_removed": 0}
    _check_features(panel)
    for horizon, expected, public, excluded in [(1, 93, 116, 23), (4, 87, 113, 26)]:
        training, audit = select_training_rows(panel, SELECTION_CUTOFF, horizon, "primary")
        _require((len(training), audit["n_public_pairs"], audit["n_pandemic_excluded"])
                 == (expected, public, excluded), "First-test training count failed for h=" + str(horizon))
        checks["first_test_h{}_n_train".format(horizon)] = len(training)
    training, _ = select_training_rows(panel, pd.Timestamp("2026-11-06T09:00:00-05:00"), 1, "primary")
    same_day = training.loc[(training["anchor_month"] == "2026-09") & (training["target_month"] == "2026-10")]
    _require(len(same_day) == 1 and same_day[RELEASE].iloc[0] == pd.Timestamp("2026-11-06T08:30:00-05:00"),
             "The 08:30 target must enter the same-day 09:00 training set.")
    checks["same_day_0830_target_in_0900_training"] = True
    return checks


def _verify_existing_run(source_hashes):
    present = [name for name in ARTIFACTS + (MANIFEST,) if (OUTPUT_DIR / name).exists()]
    if not present:
        return False
    if len(present) != len(ARTIFACTS) + 1:
        raise FileExistsError("A partial result bundle exists. Preserve it and use a reviewed separate copy; no files were overwritten.")
    path = OUTPUT_DIR / MANIFEST
    raw = path.read_text(encoding="utf-8")
    metadata = json.loads(raw)
    _require(raw == _json_text(metadata), "Run metadata serialization changed.")
    saved_digest = metadata.pop("content_sha256")
    _require(saved_digest == hashlib.sha256(_json_text(metadata).encode()).hexdigest(), "Run metadata hash changed.")
    _require(metadata["status"] == "COMPLETE", "An incomplete forecast run cannot be reused.")
    _require(metadata["inputs_sha256"] == source_hashes, "Inputs changed since the frozen run.")
    _require(metadata["code_sha256"] == _sha256(Path(__file__)), "Forecast code changed since the frozen run.")
    _require(metadata["artifacts_sha256"] == {name: _sha256(OUTPUT_DIR / name) for name in ARTIFACTS},
             "Result artifact hashes changed; no files were overwritten.")
    return True


def main():
    """Create one immutable result bundle, or verify an identical completed run."""
    code_hash = _sha256(Path(__file__))
    panel, targets, source_hashes = load_forecast_data()
    if _verify_existing_run(source_hashes):
        print("Existing forecast results verified; no files changed.")
        return
    checks = _acceptance_checks(panel)
    selection, validation, scores, validation_audit = select_lag_order(panel, SELECTION_CUTOFF)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv("validation_predictions.csv", validation)
    _write_csv("validation_scores.csv", scores)
    spec_path, spec_hash = freeze_specification(selection, source_hashes)
    frozen = json.loads(spec_path.read_text(encoding="utf-8"))
    _require(frozen["code_sha256"] == code_hash, "Code changed before the specification was frozen.")
    selected_p = selection["selected_p"]
    test, test_audit = run_backtest(panel, "test", (selected_p,), "primary", MODELS)
    sensitivities, sensitivity_audits = [], []
    for rule in ("shorter_exclusion", "no_exclusion"):
        predictions, audit = run_backtest(panel, "training_sensitivity", (selected_p,), rule, ("employment_only", "full"))
        sensitivities.append(predictions)
        sensitivity_audits.append(audit)
    sensitivity = pd.concat(sensitivities, ignore_index=True)
    audit = pd.concat([validation_audit, test_audit] + sensitivity_audits, ignore_index=True)
    _require(not audit["training_audit_id"].duplicated().any(), "A fit context has duplicate audit records.")
    _require(test.groupby(["horizon", "model"]).size().eq(21).all(), "Each test model/horizon needs 21 predictions.")
    _require(sensitivity.groupby(["pandemic_rule", "horizon", "model"]).size().eq(21).all(),
             "Each sensitivity rule/model/horizon needs 21 predictions.")
    _write_csv("test_predictions.csv", test)
    _write_csv("test_metrics.csv", evaluate_predictions(test, ACTUAL))
    _write_csv("training_sensitivity_predictions.csv", sensitivity)
    _write_csv("training_sensitivity_metrics.csv", evaluate_predictions(sensitivity, ACTUAL))
    _write_csv("training_audit.csv", audit)
    _require(source_hashes == _input_hashes(DATA_DIR / INPUT_NAMES[0], DATA_DIR / INPUT_NAMES[1]),
             "Inputs changed during forecasting; the run is incomplete.")
    artifact_hashes = {name: _sha256(OUTPUT_DIR / name) for name in ARTIFACTS}
    _require(artifact_hashes["frozen_model_spec.json"] == spec_hash, "Frozen specification changed during forecasting.")
    _require(all(artifact_hashes[name] == expected for name, expected in frozen["validation_artifacts_sha256"].items()),
             "Frozen validation results changed during forecasting.")
    _require(_sha256(Path(__file__)) == code_hash, "Forecast code changed during forecasting.")
    metadata = {
        "schema_version": 1, "status": "COMPLETE", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs_sha256": source_hashes, "code_sha256": code_hash, "environment": _environment(),
        "artifacts_sha256": artifact_hashes,
        "row_counts": CSV_COUNTS, "selected_p": selected_p, "automated_checks": checks,
        "input_target_count": len(targets), "input_panel_count": len(panel),
    }
    metadata["content_sha256"] = hashlib.sha256(_json_text(metadata).encode()).hexdigest()
    _write_json(OUTPUT_DIR / MANIFEST, metadata)
    print("Employment forecast backtest completed.")
    print("Selected lag order:", selected_p)
    print("Validation predictions:", len(validation))
    print("Test predictions:", len(test))
    print("Training sensitivity predictions:", len(sensitivity))
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
