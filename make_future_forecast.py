"""Freeze future payroll forecasts and empirical error intervals once."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import forecast_employment as historical


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "results"
INFO_CUTOFF = pd.Timestamp("2026-11-06T09:00:00-05:00")
DEADLINE = pd.Timestamp("2026-12-04T08:30:00-05:00")
ANCHOR = "2026-10"
TARGET_MONTHS = ("2026-11", "2026-12", "2027-01", "2027-02")
MODELS = ("naive", "employment_only", "full")
EXPECTED_TRAINING = {1: 117, 2: 115, 3: 113, 4: 111}
FORECAST_FILE = "future_forecasts.csv"
AUDIT_FILE = "future_training_audit.csv"
METADATA_FILE = "future_forecast.metadata.json"
FUTURE_FILES = (FORECAST_FILE, AUDIT_FILE, METADATA_FILE)
INTERVAL_COLUMNS = ["test_rmse", "error_q10", "error_q90", "rmse_lower", "rmse_upper",
                    "quantile_lower", "quantile_upper", "interval_n_errors"]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_text(payload):
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _utc_now():
    return datetime.now(timezone.utc)


def _check_time(value):
    stamp = pd.Timestamp(value)
    _require(not pd.isna(stamp) and stamp.tzinfo is not None, "Generation times must include a timezone.")
    _require(INFO_CUTOFF <= stamp < DEADLINE, "New generation must be before the December 4, 08:30 ET deadline.")
    return stamp.tz_convert("UTC")


def _source_snapshot():
    paths = [path for path in (PROJECT_DIR / "data/processed").rglob("*") if path.is_file()]
    paths += [path for path in OUTPUT_DIR.rglob("*")
              if path.is_file() and path.relative_to(OUTPUT_DIR).as_posix() not in FUTURE_FILES]
    paths += [PROJECT_DIR / name for name in ("forecast_employment.py", "make_future_forecast.py", "requirements.txt")]
    return {path.relative_to(PROJECT_DIR).as_posix(): _sha256(path) for path in sorted(paths)}


def _check_sources(provenance):
    _require(_source_snapshot() == provenance["source_files_sha256"],
             "A source or code file changed during generation; the future bundle is incomplete.")


def load_frozen_inputs():
    """Verify the completed historical run and return its frozen forecasting inputs."""
    _require(historical.PROJECT_DIR == PROJECT_DIR, "The historical module must be beside this script.")
    before = _source_snapshot()
    panel, _, input_hashes = historical.load_forecast_data()
    metadata = json.loads((OUTPUT_DIR / "forecast_run.metadata.json").read_text(encoding="utf-8"))
    _require(metadata.get("status") == "COMPLETE", "A COMPLETE historical backtest is required.")
    _require(historical._verify_existing_run(input_hashes), "The frozen historical result bundle is missing.")
    specification = json.loads((OUTPUT_DIR / "frozen_model_spec.json").read_text(encoding="utf-8"))
    p = specification["selected_p"]
    _require(specification["status"] == "FROZEN" and p == metadata["selected_p"]
             and p in (1, 2, 3), "The frozen lag order is inconsistent.")
    expected_variables = {"naive": historical.PAYROLL_FEATURES[:1],
                          "employment_only": historical.PAYROLL_FEATURES[:p],
                          "full": historical.PAYROLL_FEATURES[:p] + historical.MACRO_FEATURES}
    _require(specification["model_variables"] == expected_variables and specification["fit_intercept"] is True,
             "Frozen model variables or intercept differ from the shared fitting code.")
    _require(specification["horizons"] == [1, 2, 3, 4]
             and specification["train_anchor_start"] == "2015-01"
             and specification["primary_pandemic_rule"] == "primary"
             and specification["pandemic_start"] == "2020-03"
             and specification["pandemic_end_by_rule"]["primary"] == "2021-12",
             "The frozen training specification differs from the approved future specification.")
    environment = historical._environment()
    _require(specification["environment"] == metadata["environment"],
             "The frozen specification and backtest environment records disagree.")
    tests = pd.read_csv(OUTPUT_DIR / "test_predictions.csv")
    _require((tests["phase"].eq("test") & tests["pandemic_rule"].eq("primary") & tests["p"].eq(p)).all(),
             "Interval calibration must use the frozen primary test forecasts and selected p.")
    _require((pd.to_datetime(tests[historical.RELEASE], utc=True) < INFO_CUTOFF).all(),
             "A calibration outcome was unavailable at the future information cutoff.")
    _require(before == _source_snapshot(), "Sources changed while the frozen inputs were being read.")
    provenance = {"source_files_sha256": before, "selected_p": int(p), "environment": environment}
    return panel, specification, tests, provenance


def calculate_interval_statistics(test_predictions):
    """Calibrate each interval from 21 errors defined as actual minus prediction."""
    expected = {(model, horizon) for model in MODELS for horizon in EXPECTED_TRAINING}
    keys = set(zip(test_predictions["model"], test_predictions["horizon"]))
    _require(keys == expected, "Interval calibration needs all twelve method/horizon groups.")
    _require(np.isfinite(test_predictions[[historical.ACTUAL, "prediction"]].to_numpy(dtype=float)).all(),
             "Calibration actuals and predictions must all be finite; no rows may be dropped.")
    records = []
    for (model, horizon), group in test_predictions.groupby(["model", "horizon"], sort=True):
        _require(len(group) == 21 and not group["target_month"].duplicated().any(),
                 "Each interval requires exactly 21 unique test forecasts.")
        errors = group[historical.ACTUAL].to_numpy(dtype=float) - group["prediction"].to_numpy(dtype=float)
        q10, q90 = np.quantile(errors, [0.1, 0.9], method="linear")
        records.append({"model": model, "horizon": int(horizon), "interval_n_errors": len(errors),
                        "test_rmse": float(np.sqrt(np.mean(errors ** 2))),
                        "error_q10": float(q10), "error_q90": float(q90)})
    return pd.DataFrame(records)


def select_future_rows(panel):
    """Select only the four common-cutoff future origins, preserving all features."""
    rows = panel.loc[panel["is_future_forecast"].eq(True)].sort_values("horizon").copy()
    _require(len(rows) == 4 and rows["horizon"].tolist() == [1, 2, 3, 4],
             "Exactly four designated future origins are required.")
    _require(rows["anchor_month"].eq(ANCHOR).all()
             and rows["cutoff_datetime_et"].eq(INFO_CUTOFF).all()
             and rows["target_month"].tolist() == list(TARGET_MONTHS), "Unexpected future origin alignment.")
    _require(rows["target_status"].eq("PENDING").all()
             and rows[historical.ACTUAL].isna().all() and rows[historical.RELEASE].isna().all(),
             "Future targets must remain pending in the frozen inputs.")
    _require(np.isfinite(rows[historical.FEATURES].to_numpy(dtype=float)).all(), "Future features must all be finite.")
    return rows


def generate_future_forecasts(panel, rows, specification, interval_statistics):
    """Reuse the historical models and finalize each point and its intervals together."""
    p = int(specification["selected_p"])
    rule = specification["primary_pandemic_rule"]
    scales = interval_statistics.set_index(["model", "horizon"])
    predictions, audits = [], []
    for _, row in rows.iterrows():
        horizon = int(row["horizon"])
        training, audit = historical.select_training_rows(panel, INFO_CUTOFF, horizon, rule)
        _require(len(training) == EXPECTED_TRAINING[horizon], "Unexpected common future training count.")
        audit_id = "future|{}|{}|h{}".format(rule, INFO_CUTOFF.isoformat(), horizon)
        audit.update({"phase": "future", "training_audit_id": audit_id})
        audits.append(audit)
        for model in MODELS:
            _check_time(_utc_now())
            result = historical.fit_predict_models(training, row, p, horizon, (model,))[0]
            point = result["prediction"]
            scale = scales.loc[(model, horizon)]
            intervals = {"test_rmse": float(scale["test_rmse"]),
                         "error_q10": float(scale["error_q10"]), "error_q90": float(scale["error_q90"]),
                         "rmse_lower": point - scale["test_rmse"], "rmse_upper": point + scale["test_rmse"],
                         "quantile_lower": point + scale["error_q10"], "quantile_upper": point + scale["error_q90"],
                         "interval_n_errors": int(scale["interval_n_errors"])}
            generated = _check_time(_utc_now())
            predictions.append({"phase": "future", "origin_id": row["origin_id"], "anchor_month": ANCHOR,
                                "cutoff_datetime_et": INFO_CUTOFF.isoformat(), "horizon": horizon,
                                "target_month": row["target_month"], "p": p, "pandemic_rule": rule, **result,
                                "prediction_units": "thousands of persons", **intervals,
                                "n_common_train": len(training), "training_audit_id": audit_id,
                                "training_rows_sha256": audit["training_rows_sha256"],
                                "generated_at_utc": generated.isoformat()})
    return pd.DataFrame(predictions), pd.DataFrame(audits)


def _validate_bundle(predictions, audit, provenance):
    _require(len(predictions) == 12 and len(audit) == 4, "Future outputs must contain 12 forecasts and 4 audit rows.")
    expected = {(model, horizon) for model in MODELS for horizon in EXPECTED_TRAINING}
    _require(set(zip(predictions["model"], predictions["horizon"])) == expected
             and not predictions.duplicated(["model", "horizon"]).any(), "Future forecast keys are not unique and complete.")
    _require(predictions["p"].eq(provenance["selected_p"]).all()
             and predictions["anchor_month"].eq(ANCHOR).all()
             and predictions["cutoff_datetime_et"].eq(INFO_CUTOFF.isoformat()).all(), "Future specification fields disagree.")
    _require(np.isfinite(predictions[["prediction"] + INTERVAL_COLUMNS].to_numpy(dtype=float)).all(),
             "Future predictions and interval fields must be finite.")
    _require(audit["horizon"].sort_values().tolist() == [1, 2, 3, 4]
             and audit["feature_rows_removed"].eq(0).all(), "Future audit horizons or feature checks failed.")
    calibration = calculate_interval_statistics(pd.read_csv(OUTPUT_DIR / "test_predictions.csv"))
    scales = calibration.set_index(["model", "horizon"])
    indexed_audit = audit.set_index("horizon")
    for _, row in predictions.iterrows():
        horizon = int(row["horizon"])
        count = EXPECTED_TRAINING[horizon]
        shared = indexed_audit.loc[horizon]
        _require(row["target_month"] == TARGET_MONTHS[horizon - 1]
                 and row["n_common_train"] == count and shared["n_train"] == count
                 and row["n_train"] == (0 if row["model"] == "naive" else count)
                 and row["training_rows_sha256"] == shared["training_rows_sha256"]
                 and row["training_audit_id"] == shared["training_audit_id"], "Future training audit does not match forecasts.")
        _require(pd.Timestamp(shared["max_target_release_datetime_et"]) < INFO_CUTOFF,
                 "Future training used an unavailable target.")
        _require(row["model"] != "naive" or row["prediction"] == 165.0, "All four Naive forecasts must equal 165.")
        scale = scales.loc[(row["model"], horizon)]
        point = row["prediction"]
        expected_values = {"test_rmse": scale["test_rmse"], "error_q10": scale["error_q10"],
                           "error_q90": scale["error_q90"], "interval_n_errors": 21,
                           "rmse_lower": point - scale["test_rmse"], "rmse_upper": point + scale["test_rmse"],
                           "quantile_lower": point + scale["error_q10"], "quantile_upper": point + scale["error_q90"]}
        _require(all(np.isclose(row[key], value, atol=1e-9, rtol=0) for key, value in expected_values.items()),
                 "A future interval disagrees with its frozen test-error group.")
        _check_time(row["generated_at_utc"])
    return calibration


def verify_existing_forecasts(provenance):
    """Verify a complete existing bundle without fitting or changing any file."""
    present = [name for name in FUTURE_FILES if (OUTPUT_DIR / name).exists()]
    if not present:
        return False
    if len(present) != 3:
        raise FileExistsError("A partial future bundle exists; preserve it for review. Nothing was overwritten.")
    raw = (OUTPUT_DIR / METADATA_FILE).read_text(encoding="utf-8")
    metadata = json.loads(raw)
    _require(raw == _json_text(metadata), "Future metadata serialization changed.")
    content_hash = metadata.pop("content_sha256")
    _require(content_hash == hashlib.sha256(_json_text(metadata).encode()).hexdigest(), "Future metadata hash changed.")
    _require(metadata["status"] == "COMPLETE", "The future bundle is not COMPLETE.")
    _require(metadata["artifacts_sha256"] == {name: _sha256(OUTPUT_DIR / name) for name in (FORECAST_FILE, AUDIT_FILE)},
             "A future result artifact hash changed.")
    predictions = pd.read_csv(OUTPUT_DIR / FORECAST_FILE)
    audit = pd.read_csv(OUTPUT_DIR / AUDIT_FILE)
    _validate_bundle(predictions, audit, provenance)
    started = _check_time(metadata["generation_started_at_utc"])
    completed = _check_time(metadata["generation_completed_at_utc"])
    generated = pd.to_datetime(predictions["generated_at_utc"], utc=True)
    _require(started <= generated.min() <= generated.max() <= completed, "Future generation timestamps are inconsistent.")
    # Read current disk hashes, allowing unrelated later validation artifacts.
    current = _source_snapshot()
    _require(all(current.get(name) == digest for name, digest in metadata["source_files_sha256"].items()),
             "A frozen future source or code hash changed.")
    if historical._environment() != metadata["environment"]:
        print("Warning: current Python/numerical versions differ from the frozen generation environment; verifying saved results only.")
    return True


def save_future_forecasts(predictions, audit, provenance):
    """Create the two CSVs exclusively, then publish a COMPLETE manifest last."""
    _check_time(_utc_now())
    _require(not any((OUTPUT_DIR / name).exists() for name in FUTURE_FILES), "Future outputs already exist; no overwrite is permitted.")
    _check_sources(provenance)
    calibration = _validate_bundle(predictions, audit, provenance)
    predictions.to_csv(OUTPUT_DIR / FORECAST_FILE, index=False, mode="x")
    audit.to_csv(OUTPUT_DIR / AUDIT_FILE, index=False, mode="x")
    _check_sources(provenance)
    completed = _check_time(_utc_now())
    metadata = {
        "schema_version": 1, "status": "COMPLETE", "selected_p": provenance["selected_p"],
        "anchor_month": ANCHOR, "information_cutoff_datetime_et": INFO_CUTOFF.isoformat(),
        "generation_deadline_datetime_et": DEADLINE.isoformat(),
        "generation_started_at_utc": provenance["generation_started_at_utc"],
        "generation_completed_at_utc": completed.isoformat(),
        "source_files_sha256": provenance["source_files_sha256"], "environment": provenance["environment"],
        "artifacts_sha256": {name: _sha256(OUTPUT_DIR / name) for name in (FORECAST_FILE, AUDIT_FILE)},
        "row_counts": {FORECAST_FILE: 12, AUDIT_FILE: 4}, "prediction_units": "thousands of persons",
        "model_specification_path": "results/frozen_model_spec.json", "primary_pandemic_rule": "primary",
        "training_availability": "Target first-release time < fit cutoff; original origin cutoff < fit cutoff",
        "interval_specification": {
            "calibration_source": "results/test_predictions.csv",
            "calibration_source_sha256": provenance["source_files_sha256"]["results/test_predictions.csv"],
            "group_by": ["model", "horizon"], "interval_n_errors": 21,
            "error_definition": "actual - prediction",
            "actual_column": historical.ACTUAL, "prediction_column": "prediction",
            "stored_backtest_error_definition": "prediction - actual; not used for interval calculation",
            "primary_lower": "prediction - test_rmse", "primary_upper": "prediction + test_rmse",
            "rmse_definition": "sqrt(mean((actual - prediction)**2))",
            "quantiles": [0.1, 0.9], "quantile_method": "linear",
            "supplementary_lower": "prediction + error_q10", "supplementary_upper": "prediction + error_q90",
            "future_actual_check": {"interval": "rmse", "bounds_inclusive": True},
            "interpretation": "Empirical error ranges; no guaranteed future coverage probability",
        },
        "interval_statistics": calibration.to_dict(orient="records"),
        "publication_note": "Actual local generation times are recorded. GitHub submission is performed by the user.",
    }
    generated = pd.to_datetime(predictions["generated_at_utc"], utc=True)
    _require(_check_time(metadata["generation_started_at_utc"]) <= generated.min()
             and generated.max() <= completed, "Future generation timestamps are inconsistent.")
    metadata["content_sha256"] = hashlib.sha256(_json_text(metadata).encode()).hexdigest()
    _check_time(_utc_now())
    with (OUTPUT_DIR / METADATA_FILE).open("x", encoding="utf-8") as handle:
        handle.write(_json_text(metadata))
    return metadata


def main():
    """Generate Task A once, or verify the unchanged existing result bundle."""
    panel, specification, tests, provenance = load_frozen_inputs()
    if verify_existing_forecasts(provenance):
        print("Existing future forecasts verified; no files changed.")
        return
    _require(historical._environment() == specification["environment"],
             "Use the same Python and numerical package versions as the frozen backtest.")
    provenance["generation_started_at_utc"] = _check_time(_utc_now()).isoformat()
    rows = select_future_rows(panel)
    calibration = calculate_interval_statistics(tests)
    predictions, audit = generate_future_forecasts(panel, rows, specification, calibration)
    metadata = save_future_forecasts(predictions, audit, provenance)
    _require(verify_existing_forecasts(provenance), "The saved future bundle failed verification.")
    print("Future employment forecasts completed.")
    print("Selected lag order:", metadata["selected_p"])
    print("Forecast rows:", len(predictions))
    print("Training audit rows:", len(audit))
    print("Actual generation started (UTC):", metadata["generation_started_at_utc"])
    print("Actual generation completed (UTC):", metadata["generation_completed_at_utc"])
    print("Output directory: results")


if __name__ == "__main__":
    main()
