"""Normalize historical vintages and preserve publication evidence."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
VINTAGE_DIR = PROJECT_DIR / "data" / "vintages"
MANIFEST_DIR = PROJECT_DIR / "data" / "manifests"
EXCEPTIONS_PATH = PROJECT_DIR / "data/release_records/dol/icsa_source_exceptions.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

SERIES_IDS = ("PAYEMS", "UNRATE", "ICSA", "CPIAUCNS")
KEYS = ["series_id", "observation_date", "vintage_start"]
EXPECTED_UNITS = {
    "PAYEMS": "Thousands of Persons Seasonally Adjusted",
    "UNRATE": "Percent Seasonally Adjusted",
    "ICSA": "Number Seasonally Adjusted",
    "CPIAUCNS": "Index 1982-1984=100 Not Seasonally Adjusted",
}
TEMPORARY_BLANKS = (
    ("2018-10-27", "2018-11-21", "2018-11-22"),
    ("2019-06-08", "2019-07-03", "2019-07-10"),
)


def clean_vintage_series(path, series_id, calendar):
    """Validate one export and attach its matching calendar evidence."""
    data = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    columns = ["period_start_date", series_id, "realtime_start_date", "realtime_end_date"]
    if list(data.columns) != columns:
        raise ValueError(f"{series_id}: unexpected vintage CSV columns.")
    data.columns = ["observation_date", "value", "vintage_start", "vintage_end"]
    data.insert(0, "series_id", series_id)
    for column in ["observation_date", "vintage_start", "vintage_end"]:
        data[column] = pd.to_datetime(data[column], format="%Y-%m-%d", errors="raise")
    data["value"] = pd.to_numeric(
        data["value"].mask(data["value"].isin(["", "."])), errors="raise"
    )
    if data.empty or data[["observation_date", "vintage_start"]].isna().any().any():
        raise ValueError(f"{series_id}: missing required dates or empty export.")
    if not np.isfinite(data["value"].dropna()).all() or data.duplicated(KEYS).any():
        raise ValueError(f"{series_id}: non-finite values or duplicate version keys.")
    valid_dates = (
        data["observation_date"].dt.dayofweek.eq(5)
        if series_id == "ICSA" else data["observation_date"].dt.is_month_start
    )
    if not valid_dates.all():
        raise ValueError(f"{series_id}: observations must be Saturdays or month starts.")

    data = data.sort_values(["observation_date", "vintage_start"], ignore_index=True)
    grouped = data.groupby("observation_date", sort=False)
    next_start = grouped["vintage_start"].shift(-1)
    has_next = next_start.notna()
    open_counts = data["vintage_end"].isna().groupby(data["observation_date"]).sum()
    if (
        not open_counts.eq(1).all()
        or (has_next & data["vintage_end"].isna()).any()
        or (data["vintage_end"] < data["vintage_start"]).any()
        or (has_next & next_start.ne(data["vintage_end"] + pd.Timedelta(days=1))).any()
    ):
        raise ValueError(f"{series_id}: invalid, overlapping or discontinuous version intervals.")

    events = calendar.loc[calendar["series_id"].eq(series_id)].copy()
    events = events.rename(columns={
        "vintage_start_date": "vintage_start", "vintage_end_date": "vintage_end"
    })
    for column in ["observation_date", "vintage_start", "vintage_end", "release_date"]:
        events[column] = pd.to_datetime(events[column], format="%Y-%m-%d", errors="raise")
    if int(events["vintage_start"].notna().sum()) != len(data):
        raise ValueError(f"{series_id}: calendar version keys and export rows differ.")
    events["value"] = pd.to_numeric(
        events["value"].mask(events["value"].isin(["", "."])), errors="raise"
    )
    for event in events.loc[events["release_datetime_et"].ne("")].itertuples():
        stamp = datetime.fromisoformat(event.release_datetime_et)
        if (
            stamp.utcoffset() is None
            or stamp.utcoffset() != stamp.astimezone(ZoneInfo("America/New_York")).utcoffset()
            or pd.Timestamp(stamp.date()) != event.release_date
        ):
            raise ValueError(f"{series_id}: release timestamp must retain a valid ET offset and date.")
    data = data.merge(
        events, on=KEYS, how="left", validate="one_to_one",
        indicator=True, suffixes=("", "_calendar")
    )
    matching_ends = (
        data["vintage_end"].eq(data["vintage_end_calendar"])
        | (data["vintage_end"].isna() & data["vintage_end_calendar"].isna())
    )
    if (
        not data["_merge"].eq("both").all()
        or not matching_ends.all()
        or not np.array_equal(
            data["value"].to_numpy(), data["value_calendar"].to_numpy(), equal_nan=True
        )
    ):
        raise ValueError(f"{series_id}: calendar keys, values or interval ends do not match.")
    data = data.drop(columns=["_merge", "value_calendar", "vintage_end_calendar"])

    data["missing_reason"] = ""
    unpublished = data["event_type"].eq("NOT_PUBLISHED")
    published_fields = (
        data["value"].notna() | data["release_date"].notna()
        | data["release_datetime_et"].ne("")
    )
    if (unpublished & published_fields).any():
        raise ValueError(f"{series_id}: an unpublished observation cannot have a value or release time.")
    data.loc[unpublished, "missing_reason"] = "NOT_PUBLISHED"
    if series_id == "ICSA":
        values = data.groupby("observation_date", sort=False)["value"]
        bounded = values.shift(1).notna() & values.shift(-1).notna()
        for observation, start, end in TEMPORARY_BLANKS:
            temporary = (
                data["value"].isna()
                & data["observation_date"].eq(pd.Timestamp(observation))
                & data["vintage_start"].eq(pd.Timestamp(start))
                & data["vintage_end"].eq(pd.Timestamp(end))
            )
            if (temporary & ~bounded).any():
                raise ValueError("ICSA: temporary blanks must have numeric neighboring versions.")
            data.loc[temporary, "missing_reason"] = "ALFRED_TEMPORARY_BLANK"
    if (data["value"].isna() & data["missing_reason"].eq("")).any():
        raise ValueError(f"{series_id}: an unexplained missing value needs review.")

    quality = {
        "series_id": series_id,
        "rows": len(data),
        "observations": len(open_counts),
        "open_intervals": int(open_counts.sum()),
        "duplicate_version_keys": 0,
        "interval_gaps": 0,
        "interval_overlaps": 0,
        "missing_values": int(data["value"].isna().sum()),
        "not_published_rows": int(data["missing_reason"].eq("NOT_PUBLISHED").sum()),
        "temporary_blank_rows": int(data["missing_reason"].eq("ALFRED_TEMPORARY_BLANK").sum()),
        "missing_release_time_rows": int(data["release_datetime_et"].eq("").sum()),
        "verified_calendar_rows": int(data["verification_status"].eq("VERIFIED").sum()),
        "partial_calendar_rows": int(data["verification_status"].eq("PARTIAL").sum()),
        "missing_calendar_rows": int(data["verification_status"].eq("MISSING").sum()),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "validation_status": "PASS",
    }
    return data, quality


def audit_cutoffs(data, coverage):
    """Count unresolved same-day times for the explicitly supplied cutoffs."""
    cutoffs = set(coverage["cutoff_datetime_et"])
    stamps = [datetime.fromisoformat(value) for value in cutoffs]
    if any(stamp.utcoffset() is None for stamp in stamps):
        raise ValueError("Audited cutoffs must include timezone offsets.")
    dates = {stamp.date() for stamp in stamps}
    same_day = data["release_datetime_et"].eq("") & (
        data["vintage_start"].dt.date.isin(dates)
        | data["release_date"].dt.date.isin(dates)
    )
    return {
        "cutoff_count": len(cutoffs),
        "nonmissing_same_day_unknown_time_rows": int((same_day & data["value"].notna()).sum()),
        "missing_same_day_unknown_time_rows": int((same_day & data["value"].isna()).sum()),
        "scope": "Existing audited cutoffs only; rerun for all cutoffs created by build_realtime_data.py.",
    }


def describe_exceptions(data, exceptions, coverage):
    """Document source differences without inserting or changing vintages."""
    notes = []
    cutoff_dates = {value[:10] for value in coverage["cutoff_datetime_et"]}
    for exception in exceptions.itertuples():
        week = exception.reference_week_ending
        exported = data.loc[
            data["series_id"].eq("ICSA") & data["observation_date"].eq(pd.Timestamp(week))
            & data["value"].notna()
        ]
        first = exported.sort_values("vintage_start").iloc[0]
        start = first["vintage_start"].strftime("%Y-%m-%d")
        if start != exception.alfred_first_date or first["value"] != float(exception.alfred_first_value):
            raise ValueError(f"ICSA {week}: the documented exception no longer matches the export.")
        official = exception.official_release_date
        if official < start:
            end = (first["vintage_start"] - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            issue = "official first release absent from the ALFRED export"
        else:
            end = first["vintage_end"].strftime("%Y-%m-%d")
            issue = "official archived first value differs from the ALFRED first value"
        affected = sum(official <= day <= end for day in cutoff_dates)
        references = coverage.loc[
            coverage["origin_type"].eq("EMPLOYMENT") & coverage["series_id"].eq("ICSA")
            & coverage["observation_date"].eq(week)
            & coverage["role"].eq("claims_reference_week_level")
        ]
        employment_cutoff = min(references["cutoff_datetime_et"], default="")
        notes.append(
            f"ICSA {week}: {issue}; official release {official} value {exception.official_archived_value}; "
            f"first exported version {start} value {first['value']:g}; affected interval {official} through {end}; "
            f"audited cutoff dates in that interval: {affected}; "
            f"first employment reference cutoff {employment_cutoff}; "
            f"source status remains {exception.verification_status}."
        )
    return notes


def _verify_frozen(csv_outputs, metadata_name, provenance):
    """Verify the complete owned bundle without refreshing any file."""
    paths = [OUTPUT_DIR / name for name in (*csv_outputs, metadata_name)]
    present = [path.exists() or path.is_symlink() for path in paths]
    if not any(present):
        return False
    if not all(present):
        raise FileExistsError("Partial cleaning outputs exist; no files will be overwritten.")
    saved = json.loads((OUTPUT_DIR / metadata_name).read_text(encoding="utf-8"))
    volatile = {"created_at_utc", "pandas_version", "numpy_version"}
    if set(saved) != set(provenance) or {
        key: value for key, value in saved.items() if key not in volatile
    } != {key: value for key, value in provenance.items() if key not in volatile}:
        raise ValueError("Frozen cleaning metadata or source hashes differ; no files will be overwritten.")
    for name, content in csv_outputs.items():
        if (OUTPUT_DIR / name).read_bytes() != content:
            raise ValueError(f"Frozen output differs from recomputed CSV: {name}.")
    return True


def main():
    calendar_path = MANIFEST_DIR / "release_calendar.csv"
    metadata_path = MANIFEST_DIR / "series_metadata_verified.csv"
    coverage_path = MANIFEST_DIR / "origin_information_coverage.csv"
    calendar = pd.read_csv(calendar_path, encoding="utf-8-sig", keep_default_na=False)
    metadata = pd.read_csv(metadata_path, encoding="utf-8-sig").set_index(
        "series_id", verify_integrity=True
    )
    coverage = pd.read_csv(coverage_path, encoding="utf-8-sig", keep_default_na=False)
    exceptions = pd.read_csv(EXCEPTIONS_PATH, encoding="utf-8-sig", keep_default_na=False)
    frames, records = [], []
    source_paths = [calendar_path, metadata_path, coverage_path, EXCEPTIONS_PATH]

    for series_id in SERIES_IDS:
        info = metadata.loc[series_id]
        units = " ".join(info["units_and_seasonal_adjustment"].replace(",", " ").split())
        frequency = "Weekly, Ending Saturday" if series_id == "ICSA" else "Monthly"
        if (
            info["verification_status"] != "VERIFIED"
            or info["frequency"] != frequency
            or units != EXPECTED_UNITS[series_id]
        ):
            raise ValueError(f"{series_id}: unverified or incompatible metadata.")
        path = VINTAGE_DIR / f"{series_id}_vintages.csv"
        data, quality = clean_vintage_series(path, series_id, calendar)
        expected = (
            pd.date_range("2013-01-05", "2026-11-14", freq="W-SAT")
            if series_id == "ICSA"
            else pd.date_range("2013-01-01", "2026-10-01", freq="MS")
        )
        if not pd.DatetimeIndex(data["observation_date"].unique()).sort_values().equals(expected):
            raise ValueError(f"{series_id}: missing or unexpected observation periods.")
        audit = audit_cutoffs(data, coverage)
        quality.update({key: value for key, value in audit.items() if key != "scope"})
        quality.update(
            cutoff_audit_status=(
                "PASS" if audit["nonmissing_same_day_unknown_time_rows"] == 0 else "PARTIAL"
            ),
            frequency=frequency, units_and_seasonal_adjustment=units,
            source_exception_notes="", temporary_blank_notes="",
        )
        frames.append(data)
        records.append(quality)
        source_paths.append(path)

    vintages = pd.concat(frames, ignore_index=True)
    exception_notes = describe_exceptions(vintages, exceptions, coverage)
    icsa_quality = next(record for record in records if record["series_id"] == "ICSA")
    icsa_quality["source_exception_notes"] = " | ".join(exception_notes)
    icsa_quality["temporary_blank_notes"] = (
        "2018-10-27 is not the October reference week (2018-10-13); "
        "2019-06-08 is not the June reference week (2019-06-15). "
        "Skip missing values when selecting the latest available observation."
    )
    audit = audit_cutoffs(vintages, coverage)

    csv_outputs = {
        "vintages_long.csv": vintages.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"),
        "vintages_quality.csv": pd.DataFrame(records).to_csv(index=False).encode("utf-8"),
    }
    provenance = {
        "dataset_role": "historical_vintages",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(vintages),
        "series_rows": {record["series_id"]: record["rows"] for record in records},
        "source_files": {
            str(path.relative_to(PROJECT_DIR)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        },
        "output_sha256": hashlib.sha256(csv_outputs["vintages_long.csv"]).hexdigest(),
        "cutoff_audit": audit,
        "source_exception_notes": exception_notes,
        "missing_reason_policy": {
            "": "Numeric value present",
            "NOT_PUBLISHED": "Official observation not published",
            "ALFRED_TEMPORARY_BLANK": "Documented temporary blank bounded by numeric versions",
        },
        "interval_policy": (
            "Inclusive date intervals; next start equals previous end plus one day; "
            "exactly one final open interval per observation."
        ),
        "release_time_policy": (
            "Preserve original offset-bearing ET strings and unknown times. "
            "Date-only availability requires separate cutoff checks."
        ),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "notes": (
            "No filling, feature calculation or information-set selection. "
            "Official supplemental events remain outside ALFRED intervals."
        ),
    }
    metadata_name = "vintages_long.metadata.json"
    if _verify_frozen(csv_outputs, metadata_name, provenance):
        print("Historical vintage cleaning outputs verified; no files changed.")
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in csv_outputs.items():
        with (OUTPUT_DIR / name).open("xb") as stream:
            stream.write(content)
    with (OUTPUT_DIR / metadata_name).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(provenance, indent=2) + "\n")
    print("Historical vintage cleaning completed.")
    print("Series:", len(SERIES_IDS))
    print("Rows:", len(vintages))
    print("Missing values:", int(vintages["value"].isna().sum()))
    print("Missing exact release times:", sum(record["missing_release_time_rows"] for record in records))
    print("Nonmissing unknown-time rows on audited cutoff dates:", audit["nonmissing_same_day_unknown_time_rows"])
    print("Audited cutoffs:", audit["cutoff_count"])
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
