"""Build an immutable baseline of real-time predictors, targets and evidence."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from realtime_utils import (
    claims_reference_week,
    get_observation,
    latest_nonmissing,
    load_vintages,
    select_visible_vintages,
)


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "data/processed"
PROPOSAL = "docs/DATASCI_507_Project_Proposal_Final_Submission.pdf"
PROPOSAL_SHA256 = "e59728732102474a104e318eb11c2418d8182eab98ef81b3c4cace8e09b29c0c"
ET = "America/New_York"
COMMON_CUTOFF = pd.Timestamp("2026-11-06T09:00:00-05:00")
SELECTION_CUTOFF = pd.Timestamp("2024-10-04T09:00:00-04:00")
PREDICTORS = [
    "payroll_change_lag0",
    "payroll_change_lag1",
    "payroll_change_lag2",
    "unrate_monthly_change",
    "claims_reference_change",
    "cpi_yoy",
]
INPUT_FILES = [
    "data/processed/vintages_long.csv",
    "data/processed/vintages_long.metadata.json",
    "data/release_records/bls/bls_first_release_verified.csv",
    "data/release_records/fomc/fomc_decision_verified.csv",
    "data/manifests/release_calendar.csv",
    "data/manifests/cutoff_information_set.csv",
    PROPOSAL,
    "realtime_utils.py",
    "build_realtime_data.py",
]
TABLE_FILES = [
    "first_release_targets.csv",
    "employment_forecast_panel.csv",
    "fomc_information_panel.csv",
    "realtime_data_sources.csv",
    "realtime_build_checks.csv",
]
METADATA_FILE = "realtime_data.metadata.json"


def _month(value, offset=0):
    return (pd.Timestamp(value) + pd.DateOffset(months=offset)).strftime("%Y-%m")


def _source_record(row, input_role):
    record = {
        key: row[key]
        for key in [
            "series_id",
            "event_type",
            "availability_basis",
            "source_url",
            "evidence_file",
            "verification_status",
            "notes",
            "missing_reason",
        ]
    }
    for key in ["observation_date", "vintage_start", "vintage_end", "release_date"]:
        record[key] = row[key].strftime("%Y-%m-%d") if pd.notna(row[key]) else None
    for key in ["release_datetime_et", "cutoff_datetime_et"]:
        record[key] = row[key].isoformat() if pd.notna(row[key]) else None
    record.update(
        value=float(row["value"]),
        input_role=input_role,
        cutoff_inclusive=bool(row["cutoff_inclusive"]),
    )
    return record


def build_first_release_targets(vintages, releases):
    """Recompute adjacent levels at each first publication and check the source."""
    expected = pd.date_range("2015-01-01", "2026-10-01", freq="MS").strftime("%Y-%m").tolist()
    if releases["target_month"].duplicated().any() or sorted(releases["target_month"]) != expected:
        raise ValueError("First-release records must cover the frozen 142-month study range.")
    records, sources = [], []
    for release in releases.sort_values("target_month").to_dict("records"):
        month = release["target_month"]
        cutoff = pd.Timestamp(release["release_datetime_et"])
        snapshot = select_visible_vintages(vintages, cutoff, inclusive=True)
        current = get_observation(snapshot, "PAYEMS", month)
        previous = get_observation(snapshot, "PAYEMS", _month(month, -1))
        change = float(current["value"] - previous["value"])
        if (
            release["verification_status"] != "VERIFIED"
            or current["value"] != float(release["payems_current_level_first_vintage"])
            or previous["value"] != float(release["payems_previous_level_same_vintage"])
            or not np.isclose(
                change, float(release["first_release_change_thousands"]), rtol=0, atol=1e-9
            )
        ):
            raise ValueError(f"{month}: same-vintage first-release verification failed.")
        records.append(
            {
                "target_month": month,
                "target_first_release_datetime_et": cutoff.tz_convert(ET).isoformat(),
                "target_current_payems_level": float(current["value"]),
                "target_previous_payems_level_same_vintage": float(previous["value"]),
                "target_first_release_change_thousands": change,
                "target_current_vintage_start": current["vintage_start"].strftime("%Y-%m-%d"),
                "target_previous_vintage_start": previous["vintage_start"].strftime("%Y-%m-%d"),
                "verification_status": release["verification_status"],
                "source_url": release["source_url"],
                "notes": release["notes"],
            }
        )
        for role, row in [("target_current_level", current), ("target_previous_level", previous)]:
            source = _source_record(row, role)
            source.update(origin_type="TARGET_FIRST_RELEASE", origin_id=month, anchor_month=month)
            sources.append(source)
    return pd.DataFrame(records), sources


def extract_features(snapshot, anchor_month):
    """Extract one context before combining any ordinary records or tables."""
    anchor = _month(anchor_month)
    jobs = latest_nonmissing(snapshot, "PAYEMS").iloc[0]
    rates = latest_nonmissing(snapshot, "UNRATE", n=2)
    if (
        _month(jobs["observation_date"]) != anchor
        or _month(rates.iloc[0]["observation_date"]) != anchor
    ):
        raise ValueError(f"{anchor}: latest PAYEMS and UNRATE must both match the anchor month.")
    cutoff = pd.Timestamp(snapshot.attrs["cutoff_datetime_et"])
    levels = [get_observation(snapshot, "PAYEMS", _month(anchor, -i)) for i in range(4)]
    weeks = [claims_reference_week(_month(anchor, -i)) for i in range(2)]
    claims = [get_observation(snapshot, "ICSA", week) for week in weeks]
    cpi = latest_nonmissing(snapshot, "CPIAUCNS").iloc[0]
    cpi_previous = get_observation(snapshot, "CPIAUCNS", _month(cpi["observation_date"], -12))
    interval = (
        pd.Period(rates.iloc[0]["observation_date"], "M").ordinal
        - pd.Period(rates.iloc[1]["observation_date"], "M").ordinal
    )
    if interval < 1 or cpi_previous["value"] <= 0:
        raise ValueError("Invalid unemployment interval or CPI denominator.")
    report_time = jobs["release_datetime_et"]
    features = {
        "anchor_month": anchor,
        "cutoff_datetime_et": cutoff.isoformat(),
        "cutoff_inclusive": bool(snapshot.attrs["cutoff_inclusive"]),
        **{
            f"payroll_change_lag{i}": float(levels[i]["value"] - levels[i + 1]["value"])
            for i in range(3)
        },
        "payroll_level": float(jobs["value"]),
        "payroll_observation_date": jobs["observation_date"].strftime("%Y-%m-%d"),
        "payroll_report_release_datetime_et": report_time.isoformat()
        if pd.notna(report_time)
        else None,
        "payroll_report_age_days": (cutoff - report_time).total_seconds() / 86400
        if pd.notna(report_time)
        else None,
        "unrate_level": float(rates.iloc[0]["value"]),
        "unrate_previous_level": float(rates.iloc[1]["value"]),
        "unrate_observation_date": rates.iloc[0]["observation_date"].strftime("%Y-%m-%d"),
        "unrate_previous_observation_date": rates.iloc[1]["observation_date"].strftime("%Y-%m-%d"),
        "unrate_interval_months": int(interval),
        "unrate_monthly_change": float(
            (rates.iloc[0]["value"] - rates.iloc[1]["value"]) / interval
        ),
        "claims_reference_week": weeks[0].strftime("%Y-%m-%d"),
        "claims_previous_reference_week": weeks[1].strftime("%Y-%m-%d"),
        "claims_reference_level": float(claims[0]["value"]),
        "claims_previous_reference_level": float(claims[1]["value"]),
        "claims_reference_change": float(claims[0]["value"] - claims[1]["value"]),
        "cpi_observation_date": cpi["observation_date"].strftime("%Y-%m-%d"),
        "cpi_year_earlier_observation_date": cpi_previous["observation_date"].strftime("%Y-%m-%d"),
        "cpi_level": float(cpi["value"]),
        "cpi_year_earlier_level": float(cpi_previous["value"]),
        "cpi_yoy": float(100 * (cpi["value"] / cpi_previous["value"] - 1)),
    }
    for name, observation in [
        ("payroll", jobs),
        ("unrate", rates.iloc[0]),
        ("claims", claims[0]),
        ("cpi", cpi),
    ]:
        period = pd.Period(observation["observation_date"], "M").ordinal
        features[f"{name}_age_cutoff_months"] = (
            pd.Period(cutoff.strftime("%Y-%m"), "M").ordinal - period
        )
        features[f"{name}_age_anchor_months"] = pd.Period(anchor, "M").ordinal - period
    inputs = [(f"payroll_level_lag{i}", row) for i, row in enumerate(levels)]
    inputs += [
        ("unrate_latest", rates.iloc[0]),
        ("unrate_previous", rates.iloc[1]),
        ("claims_reference_current", claims[0]),
        ("claims_reference_previous", claims[1]),
        ("cpi_latest", cpi),
        ("cpi_year_earlier", cpi_previous),
    ]
    return features, [_source_record(row, role) for role, row in inputs]


def build_employment_panel(vintages, releases, targets):
    """Build four horizons per valid anchor while retaining pending outcomes."""
    lookup = targets.set_index("target_month", verify_integrity=True).to_dict("index")
    records, sources = [], []
    anchors = releases.loc[releases["target_month"].ne("2025-10")].sort_values("target_month")
    for release in anchors.to_dict("records"):
        anchor = release["target_month"]
        cutoff = (
            pd.Timestamp(release["release_datetime_et"])
            .tz_convert(ET)
            .replace(hour=9, minute=0, second=0)
        )
        snapshot = select_visible_vintages(vintages, cutoff, inclusive=True)
        features, evidence = extract_features(snapshot, anchor)
        if not np.isclose(
            features["payroll_change_lag0"],
            lookup[anchor]["target_first_release_change_thousands"],
            rtol=0,
            atol=1e-9,
        ):
            raise ValueError(
                f"{anchor}: anchor payroll change differs from its first-release target."
            )
        for source in evidence:
            source.update(origin_type="EMPLOYMENT", origin_id=anchor, anchor_month=anchor)
        sources.extend(evidence)
        for horizon in range(1, 5):
            month = _month(anchor, horizon)
            target = lookup.get(month)
            published = pd.Timestamp(target["target_first_release_datetime_et"]) if target else None
            if published is not None and published <= cutoff:
                continue
            pandemic = "2020-03" <= anchor <= "2021-12" or "2020-03" <= month <= "2021-12"
            records.append(
                {
                    **features,
                    "origin_id": anchor,
                    "horizon": horizon,
                    "target_month": month,
                    "target_status": "RELEASED" if target else "PENDING",
                    "target_first_release_change_thousands": target[
                        "target_first_release_change_thousands"
                    ]
                    if target
                    else None,
                    "target_first_release_datetime_et": published.isoformat() if target else None,
                    "days_to_first_release": (published - cutoff).total_seconds() / 86400
                    if target
                    else None,
                    "is_future_forecast": anchor == "2026-10" and cutoff == COMMON_CUTOFF,
                    "validation_score_eligible": bool(
                        target
                        and "2022-01" <= month <= "2024-09"
                        and not pandemic
                        and published <= SELECTION_CUTOFF
                    ),
                    "test_score_eligible": bool(target and "2025-01" <= month <= "2026-10"),
                }
            )
    return pd.DataFrame(records), sources


def build_fomc_panel(vintages, decisions):
    """Use strictly pre-statement data and keep decisions as outcome fields."""
    records, sources = [], []
    first_2019 = decisions.loc[
        decisions["decision_date"].str.startswith("2019")
        & decisions["scheduled_or_emergency"].eq("Scheduled"),
        "statement_datetime_et",
    ].min()
    for decision in decisions.sort_values("statement_datetime_et").to_dict("records"):
        cutoff = pd.Timestamp(decision["statement_datetime_et"])
        snapshot = select_visible_vintages(vintages, cutoff, inclusive=False)
        anchor = _month(latest_nonmissing(snapshot, "PAYEMS").iloc[0]["observation_date"])
        features, evidence = extract_features(snapshot, anchor)
        lower, upper = (
            float(decision["previous_target_lower"]),
            float(decision["previous_target_upper"]),
        )
        elb = lower == 0 and upper == 0.25
        if str(decision["effective_lower_bound_flag"]) not in ["True", "False"] or elb != (
            str(decision["effective_lower_bound_flag"]) == "True"
        ):
            raise ValueError("FOMC ELB flag must describe the range before the decision.")
        records.append(
            {
                **features,
                "decision_date": decision["decision_date"],
                "target_decision": decision["decision_label"],
                "scheduled_or_emergency": decision["scheduled_or_emergency"],
                "previous_target_lower": lower,
                "previous_target_upper": upper,
                "effective_lower_bound_flag": elb,
                "is_policy_evaluation": cutoff >= pd.Timestamp(first_2019),
                "decision_source_url": decision["source_url"],
            }
        )
        for source in evidence:
            source.update(
                origin_type="FOMC", origin_id=decision["decision_date"], anchor_month=anchor
            )
        sources.extend(evidence)
    return pd.DataFrame(records), sources


def validate_outputs(vintages, calendar, targets, employment, fomc, sources):
    """Validate the new tables and audit their actual query times again."""
    records = []

    def check(name, actual, expected, notes=""):
        records.append(
            {
                "check_name": name,
                "actual": int(actual),
                "expected": int(expected),
                "status": "PASS" if actual == expected else "FAIL",
                "notes": notes,
            }
        )

    check("first_release_targets", len(targets), 142)
    check("employment_rows", len(employment), 564)
    check("fomc_rows", len(fomc), 96)
    check("source_rows", len(sources), 2654)
    check("pending_rows", employment["target_status"].eq("PENDING").sum(), 10)
    check("released_rows", employment["target_status"].eq("RELEASED").sum(), 554)
    check("future_forecast_rows", employment["is_future_forecast"].sum(), 4)
    check("excluded_october2025_anchor", employment["anchor_month"].eq("2025-10").sum(), 0)
    check("fomc_evaluation_rows", fomc["is_policy_evaluation"].sum(), 64)
    check("emergency_decisions", fomc["scheduled_or_emergency"].eq("Emergency").sum(), 2)
    check("fomc_inclusive_errors", fomc["cutoff_inclusive"].sum(), 0)
    check("employment_exclusive_errors", (~employment["cutoff_inclusive"]).sum(), 0)
    check("duplicate_forecast_keys", employment.duplicated(["anchor_month", "horizon"]).sum(), 0)
    check("invalid_horizons", (~employment["horizon"].isin([1, 2, 3, 4])).sum(), 0)
    expected_months = [
        _month(anchor, int(horizon))
        for anchor, horizon in zip(employment["anchor_month"], employment["horizon"])
    ]
    check("incorrect_target_months", employment["target_month"].ne(expected_months).sum(), 0)
    check(
        "duplicate_source_roles",
        sources.duplicated(["origin_type", "origin_id", "input_role"]).sum(),
        0,
    )
    pending = employment.loc[employment["target_status"].eq("PENDING")]
    check(
        "pending_labels_or_actual_times",
        pending[
            [
                "target_first_release_change_thousands",
                "target_first_release_datetime_et",
                "days_to_first_release",
            ]
        ]
        .notna()
        .sum()
        .sum(),
        0,
    )
    check(
        "pending_scored_rows",
        pending[["validation_score_eligible", "test_score_eligible"]].any(axis=1).sum(),
        0,
    )
    future = employment.loc[employment["is_future_forecast"]]
    check(
        "future_origin_errors",
        (
            future["anchor_month"].ne("2026-10")
            | future["cutoff_datetime_et"].ne(COMMON_CUTOFF.isoformat())
        ).sum(),
        0,
    )
    check("other_pending_rows", (~pending["is_future_forecast"]).sum(), 6)
    for horizon, expected in [(1, 32), (2, 31), (3, 30), (4, 29)]:
        check(
            f"validation_h{horizon}",
            (employment["horizon"].eq(horizon) & employment["validation_score_eligible"]).sum(),
            expected,
        )
        check(
            f"test_h{horizon}",
            (employment["horizon"].eq(horizon) & employment["test_score_eligible"]).sum(),
            21,
        )
    anchors = employment.drop_duplicates("anchor_month")
    check("employment_anchors", len(anchors), 141)
    joined = anchors.merge(
        targets[["target_month", "target_first_release_change_thousands"]],
        left_on="anchor_month",
        right_on="target_month",
        suffixes=("", "_anchor"),
        validate="one_to_one",
    )
    check(
        "anchor_first_release_mismatches",
        (
            ~np.isclose(
                joined["payroll_change_lag0"],
                joined["target_first_release_change_thousands_anchor"],
                rtol=0,
                atol=1e-9,
            )
        ).sum(),
        0,
        "141 independent origin/first-release comparisons.",
    )
    for name, panel in [("employment", anchors), ("fomc", fomc)]:
        check(
            f"{name}_unrate_anchor_mismatches",
            panel["unrate_observation_date"].str[:7].ne(panel["anchor_month"]).sum(),
            0,
        )
        check(
            f"{name}_payroll_anchor_mismatches",
            panel["payroll_observation_date"].str[:7].ne(panel["anchor_month"]).sum(),
            0,
        )
    observed = employment.loc[employment["target_status"].eq("RELEASED")]
    labels = observed.merge(
        targets[
            [
                "target_month",
                "target_first_release_change_thousands",
                "target_first_release_datetime_et",
            ]
        ],
        on="target_month",
        how="left",
        suffixes=("", "_expected"),
        indicator=True,
        validate="many_to_one",
    )
    check("unmatched_released_target_months", labels["_merge"].ne("both").sum(), 0)
    check(
        "released_target_value_mismatches",
        (
            ~np.isclose(
                labels["target_first_release_change_thousands"],
                labels["target_first_release_change_thousands_expected"],
                rtol=0,
                atol=1e-9,
            )
        ).sum(),
        0,
    )
    check(
        "released_target_time_mismatches",
        pd.to_datetime(
            labels["target_first_release_datetime_et"],
            utc=True,
        )
        .ne(pd.to_datetime(labels["target_first_release_datetime_et_expected"], utc=True))
        .sum(),
        0,
    )
    target_time = pd.to_datetime(observed["target_first_release_datetime_et"], utc=True)
    origin_time = pd.to_datetime(observed["cutoff_datetime_et"], utc=True)
    check("targets_already_public", target_time.le(origin_time).sum(), 0)
    elapsed = (target_time - origin_time).dt.total_seconds() / 86400
    check(
        "waiting_day_errors",
        (~np.isclose(elapsed, observed["days_to_first_release"], rtol=0, atol=1e-9)).sum(),
        0,
    )

    bound = sources.copy()
    for column in ["observation_date", "vintage_start", "vintage_end", "release_date"]:
        bound[column] = pd.to_datetime(bound[column], format="%Y-%m-%d")
    bound["release_datetime_et"] = pd.to_datetime(bound["release_datetime_et"], utc=True)
    verified = bound.merge(
        vintages,
        on=["series_id", "observation_date", "vintage_start"],
        how="left",
        suffixes=("", "_expected"),
        indicator=True,
        validate="many_to_one",
    )
    check("unmatched_source_keys", verified["_merge"].ne("both").sum(), 0)
    check(
        "source_value_mismatches",
        (~np.isclose(verified["value"], verified["value_expected"], rtol=0, atol=1e-9)).sum(),
        0,
    )
    for field in [
        "vintage_end",
        "release_date",
        "release_datetime_et",
        "source_url",
        "evidence_file",
        "verification_status",
        "event_type",
        "notes",
        "missing_reason",
    ]:
        expected = verified[field + "_expected"]
        matching = verified[field].eq(expected) | (verified[field].isna() & expected.isna())
        check(f"source_{field}_mismatches", (~matching).sum(), 0)
    cutoff = pd.to_datetime(bound["cutoff_datetime_et"], utc=True)
    published = bound["release_datetime_et"]
    known = published.notna()
    expected_basis = np.where(known, "OFFICIAL_RELEASE_TIME", "PRIOR_DATE_BOUND")
    check(
        "source_availability_basis_mismatches",
        bound["availability_basis"].ne(expected_basis).sum(),
        0,
    )
    allowed = published.le(cutoff).where(bound["cutoff_inclusive"], published.lt(cutoff))
    cutoff_days = pd.to_datetime(cutoff.dt.tz_convert(ET).dt.strftime("%Y-%m-%d"))
    prior_day = bound["release_date"].fillna(bound["vintage_start"]).lt(cutoff_days)
    check("ineligible_source_times", ((known & ~allowed) | (~known & ~prior_day)).sum(), 0)

    queries = sources[["cutoff_datetime_et", "cutoff_inclusive"]].drop_duplicates()
    check("constructed_cutoff_queries", len(queries), 378)
    days = set(
        pd.to_datetime(queries["cutoff_datetime_et"], utc=True)
        .dt.tz_convert(ET)
        .dt.strftime("%Y-%m-%d")
    )
    events = calendar.loc[
        calendar["series_id"].isin(["PAYEMS", "UNRATE", "ICSA", "CPIAUCNS"])
    ].copy()
    dates = (
        events["release_date"]
        .mask(events["release_date"].eq(""))
        .fillna(events["vintage_start_date"])
    )
    numeric = pd.to_numeric(
        events["value"].mask(events["value"].isin(["", "."])), errors="raise"
    ).notna()
    unknown = events["release_datetime_et"].eq("")
    check("same_day_unknown_numeric_events", (unknown & numeric & dates.isin(days)).sum(), 0)
    check(
        "same_day_unpublished_markers",
        (unknown & events["event_type"].eq("NOT_PUBLISHED") & dates.isin(days)).sum(),
        1,
        "Missing markers are retained and do not block a snapshot.",
    )
    check("undated_unknown_numeric_events", (unknown & numeric & dates.eq("")).sum(), 0)
    checks = pd.DataFrame(records)
    failed = checks.loc[checks["status"].ne("PASS")]
    if not failed.empty:
        raise ValueError(f"Real-time validation failed: {failed.to_dict('records')}")
    return checks


def _metadata_bytes(metadata):
    """Use deterministic bytes for the manifest's embedded integrity digest."""
    return (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _verify_frozen(source_hashes):
    paths = [OUTPUT_DIR / name for name in TABLE_FILES + [METADATA_FILE]]
    if not any(path.exists() for path in paths):
        return False
    if not all(path.is_file() for path in paths):
        raise FileExistsError("Incomplete frozen bundle; restore it or use a separate output copy.")
    content = (OUTPUT_DIR / METADATA_FILE).read_bytes()
    metadata = json.loads(content)
    zeroed = dict(metadata, metadata_sha256="0" * 64)
    expected_digest = hashlib.sha256(_metadata_bytes(zeroed)).hexdigest()
    if metadata.get("metadata_sha256") != expected_digest or content != _metadata_bytes(metadata):
        raise FileExistsError("Frozen metadata changed; no baseline files will be overwritten.")
    if not metadata.get("frozen") or metadata.get("source_files") != source_hashes:
        raise FileExistsError(
            "Frozen inputs or code changed; this baseline will not be overwritten."
        )
    for name in TABLE_FILES:
        if hashlib.sha256((OUTPUT_DIR / name).read_bytes()).hexdigest() != metadata[
            "output_sha256"
        ].get(name):
            raise FileExistsError(f"Frozen output changed: {name}. No files were overwritten.")
    return True


def main():
    source_hashes = {
        name: hashlib.sha256((PROJECT_DIR / name).read_bytes()).hexdigest() for name in INPUT_FILES
    }
    if source_hashes[PROPOSAL] != PROPOSAL_SHA256:
        raise ValueError("The repository Proposal does not match the approved final submission.")
    if _verify_frozen(source_hashes):
        print("Frozen real-time outputs verified and reused without changes.")
        return
    read = lambda name: pd.read_csv(PROJECT_DIR / name, encoding="utf-8-sig", keep_default_na=False)
    vintages = load_vintages(PROJECT_DIR / INPUT_FILES[0], PROJECT_DIR / INPUT_FILES[1])
    releases, decisions, calendar = read(INPUT_FILES[2]), read(INPUT_FILES[3]), read(INPUT_FILES[4])
    targets, target_sources = build_first_release_targets(vintages, releases)
    employment, employment_sources = build_employment_panel(vintages, releases, targets)
    fomc, fomc_sources = build_fomc_panel(vintages, decisions)
    sources = pd.DataFrame(target_sources + employment_sources + fomc_sources)
    checks = validate_outputs(vintages, calendar, targets, employment, fomc, sources)
    tables = [targets, employment, fomc, sources, checks]
    current_hashes = {
        name: hashlib.sha256((PROJECT_DIR / name).read_bytes()).hexdigest() for name in INPUT_FILES
    }
    if current_hashes != source_hashes:
        raise ValueError("Inputs changed during the build; no baseline outputs were written.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in zip(TABLE_FILES, tables):
        with (OUTPUT_DIR / name).open("x", encoding="utf-8", newline="") as stream:
            table.to_csv(stream, index=False)
    metadata = {
        "dataset_role": "frozen_realtime_baseline",
        "frozen": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "information_cutoff_for_future_forecasts": COMMON_CUTOFF.isoformat(),
        "research_spec": {"path": PROPOSAL, "sha256": source_hashes[PROPOSAL]},
        "repository": ".",
        "source_files": source_hashes,
        "output_sha256": {
            name: hashlib.sha256((OUTPUT_DIR / name).read_bytes()).hexdigest()
            for name in TABLE_FILES
        },
        "table_rows": {name: len(table) for name, table in zip(TABLE_FILES, tables)},
        "predictor_columns": PREDICTORS,
        "units": {
            "payroll_changes": "Thousands of Persons",
            "unrate_monthly_change": "Percentage points per month",
            "claims_reference_change": "Persons",
            "cpi_yoy": "Percent",
        },
        "target_status_definition": {
            "RELEASED": "First-release outcome is present in these frozen inputs",
            "PENDING": "Outcome is absent from these frozen inputs; never substitute this flag for per-fit release-time filtering",
        },
        "future_rows": "Only the four 2026-10 anchor rows serve the common future forecast; other pending rows are not scored.",
        "training_availability": "At each fit require target_first_release_datetime_et <= fitting cutoff; preserve original-origin predictors.",
        "pandemic_policy": "All candidate rows retained. Primary training exclusions and training sensitivities belong in forecasting; validation scoring separately excludes anchor or target2020-03..2021-12.",
        "age_policy": "Month ages are signed differences relative to cutoff and anchor. Report ages and waiting days use elapsed timezone-aware seconds/86400; unknown times stay null.",
        "requires_git_commit_before_future_forecast": True,
        "freeze_policy": "Never overwrite this bundle. Identical input/code/output hashes permit verification and reuse. Later November outcomes require separate validation artifacts.",
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "metadata_hash_policy": "SHA-256 of canonical JSON with metadata_sha256 set to 64 zeros; exact canonical bytes required.",
    }
    metadata["metadata_sha256"] = "0" * 64
    metadata["metadata_sha256"] = hashlib.sha256(_metadata_bytes(metadata)).hexdigest()
    with (OUTPUT_DIR / METADATA_FILE).open("xb") as stream:
        stream.write(_metadata_bytes(metadata))
    print("Frozen real-time baseline built and validated.")
    for name, table in zip(TABLE_FILES, tables):
        print(f"{name}: {len(table)} rows")
    print("Targets: 554 RELEASED, 10 PENDING; future forecast rows: 4.")
    print("Commit this baseline before generating future forecasts.")


if __name__ == "__main__":
    main()
