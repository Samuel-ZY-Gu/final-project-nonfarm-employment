"""Clean 12 revised employment snapshots for descriptive analysis."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "origanal"
METADATA_PATH = PROJECT_DIR / "data" / "manifests" / "series_metadata_verified.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

START_DATE = "2013-01-01"
END_DATE = "2026-10-01"
SECTOR_IDS = (
    "USMINE", "USCONS", "MANEMP", "USTPU", "USINFO", "USFIRE",
    "USPBS", "USEHS", "USLAH", "USSERV", "USGOVT",
)
SERIES_IDS = ("PAYEMS",) + SECTOR_IDS


def clean_series(path, series_id, expected_dates):
    """Validate one monthly series and return its data and quality record."""
    data = pd.read_csv(path, encoding="utf-8-sig")
    if list(data.columns) != ["observation_date", series_id]:
        raise ValueError(f"{series_id}: unexpected CSV columns.")

    data["observation_date"] = pd.to_datetime(
        data["observation_date"], format="%Y-%m-%d", errors="raise"
    )
    data[series_id] = pd.to_numeric(data[series_id], errors="raise")

    dates = pd.DatetimeIndex(data["observation_date"])
    missing_dates = expected_dates.difference(dates)
    unexpected_dates = dates.difference(expected_dates)
    missing_values = int(data.isna().sum().sum())
    duplicate_dates = int(dates.duplicated().sum())

    checks = [
        (missing_values > 0, "missing values"),
        (duplicate_dates > 0, "duplicate dates"),
        (not np.isfinite(data[series_id]).all(), "non-finite employment values"),
        ((data[series_id] <= 0).any(), "nonpositive employment levels"),
        (len(missing_dates) > 0, f"missing months: {missing_dates.tolist()}"),
        (len(unexpected_dates) > 0, f"unexpected dates: {unexpected_dates.tolist()}"),
    ]
    for has_error, message in checks:
        if has_error:
            raise ValueError(f"{series_id}: {message}.")

    data = data.sort_values("observation_date", ignore_index=True)
    quality = {
        "series_id": series_id,
        "rows": len(data),
        "first_observation": data["observation_date"].min().strftime("%Y-%m-%d"),
        "last_observation": data["observation_date"].max().strftime("%Y-%m-%d"),
        "missing_values": missing_values,
        "duplicate_dates": duplicate_dates,
        "missing_months": len(missing_dates),
        "unexpected_dates": len(unexpected_dates),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "status": "PASS",
    }
    return data, quality


def main():
    expected_dates = pd.date_range(START_DATE, END_DATE, freq="MS")
    metadata = pd.read_csv(METADATA_PATH, encoding="utf-8-sig")
    metadata = metadata.set_index("series_id", verify_integrity=True)
    frames = []
    quality_records = []

    for series_id in SERIES_IDS:
        info = metadata.loc[series_id]
        units = " ".join(info["units_and_seasonal_adjustment"].replace(",", " ").split())
        if (
            info["verification_status"] != "VERIFIED"
            or info["frequency"] != "Monthly"
            or units != "Thousands of Persons Seasonally Adjusted"
        ):
            raise ValueError(f"{series_id}: unverified or incompatible metadata.")

        path = RAW_DIR / f"{series_id}.csv"
        data, quality = clean_series(path, series_id, expected_dates)
        frames.append(data.set_index("observation_date"))
        quality.update(
            units="Thousands of Persons",
            seasonal_adjustment="Seasonally Adjusted",
            source_url=info["source_url"],
        )
        quality_records.append(quality)

    employment = pd.concat(frames, axis=1, verify_integrity=True).sort_index()
    sector_total = employment[list(SECTOR_IDS)].sum(axis=1)
    difference = sector_total - employment["PAYEMS"]
    max_difference = float(difference.abs().max())
    if not np.allclose(sector_total, employment["PAYEMS"], rtol=0, atol=1e-8):
        raise ValueError(
            f"Sector totals do not match PAYEMS. Maximum difference: {max_difference} thousand."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    monthly_table = employment.reset_index()
    output_path = OUTPUT_DIR / "employment_monthly.csv"
    monthly_table.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    pd.DataFrame(quality_records).to_csv(
        OUTPUT_DIR / "employment_quality.csv", index=False
    )

    provenance = {
        "dataset_role": "descriptive_snapshot",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "observation_start": START_DATE,
        "observation_end": END_DATE,
        "rows": len(monthly_table),
        "employment_series": len(SERIES_IDS),
        "units": "Thousands of Persons",
        "seasonal_adjustment": "Seasonally Adjusted",
        "source_directory": str(RAW_DIR.relative_to(PROJECT_DIR)),
        "source_files": {r["series_id"]: r["source_sha256"] for r in quality_records},
        "metadata_source_sha256": hashlib.sha256(METADATA_PATH.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "max_sector_difference_thousands": max_difference,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "notes": "Revised snapshots; not historical forecasting or FOMC predictors.",
    }
    (OUTPUT_DIR / "employment_monthly.metadata.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )

    print("Employment cleaning completed.")
    print("Series:", len(SERIES_IDS))
    print("Output shape:", monthly_table.shape)
    print("Date range:", START_DATE, "to", END_DATE)
    print("Maximum sector difference (thousands):", max_difference)
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
