"""Shared historical-availability utilities for employment and FOMC data."""

import hashlib
import json
from io import BytesIO
from numbers import Integral
from pathlib import Path

import pandas as pd


ET = "America/New_York"
OBSERVATION_KEYS = ["series_id", "observation_date"]
VINTAGE_KEYS = OBSERVATION_KEYS + ["vintage_start"]
REQUIRED_COLUMNS = {
    "series_id", "observation_date", "value", "vintage_start", "vintage_end",
    "event_type", "release_date", "release_datetime_et", "source_url",
    "evidence_file", "verification_status", "notes", "missing_reason",
}


def load_vintages(data_path, metadata_path):
    """Read and verify a historical-vintage CSV without changing any files."""
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8-sig"))
    if metadata.get("dataset_role") != "historical_vintages":
        raise ValueError("Expected historical_vintages metadata.")
    content = Path(data_path).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != metadata.get("output_sha256"):
        raise ValueError("Vintage CSV SHA-256 does not match its metadata.")
    data = pd.read_csv(BytesIO(content), encoding="utf-8-sig", keep_default_na=False)
    if not REQUIRED_COLUMNS.issubset(data.columns) or data.empty:
        raise ValueError("Missing historical-vintage columns or empty input.")
    if "rows" in metadata and metadata["rows"] != len(data):
        raise ValueError("Vintage row count does not match its metadata.")

    for column in ["observation_date", "vintage_start", "vintage_end", "release_date"]:
        data[column] = pd.to_datetime(data[column], format="%Y-%m-%d", errors="raise")
    if data[["observation_date", "vintage_start"]].isna().any().any():
        raise ValueError("Missing observation or vintage-start date.")
    if data.duplicated(VINTAGE_KEYS).any():
        raise ValueError("Duplicate historical version keys.")
    data["value"] = pd.to_numeric(
        data["value"].mask(data["value"].isin(["", "."])), errors="raise"
    )
    if data["value"].abs().eq(float("inf")).any():
        raise ValueError("Vintage values must be finite or explicitly missing.")
    times = data["release_datetime_et"]
    if times.loc[times.ne("")].map(lambda value: pd.Timestamp(value).tzinfo is None).any():
        raise ValueError("Publication timestamps must include timezone offsets.")
    data["release_datetime_et"] = pd.to_datetime(
        times.mask(times.eq("")), format="ISO8601", utc=True, errors="raise"
    ).dt.tz_convert(ET)

    reasons = data["missing_reason"]
    if (
        not reasons.isin(["", "NOT_PUBLISHED", "ALFRED_TEMPORARY_BLANK"]).all()
        or (data["value"].isna() & reasons.eq("")).any()
        or (data["value"].notna() & reasons.ne("")).any()
    ):
        raise ValueError("Missing values and their reason labels are inconsistent.")
    unpublished = reasons.eq("NOT_PUBLISHED")
    if unpublished.ne(data["event_type"].eq("NOT_PUBLISHED")).any():
        raise ValueError("NOT_PUBLISHED event types and missing reasons must agree.")
    if (
        unpublished & (
            data["event_type"].ne("NOT_PUBLISHED")
            | data["release_date"].notna() | data["release_datetime_et"].notna()
        )
    ).any():
        raise ValueError("NOT_PUBLISHED markers cannot contain a publication event.")
    data.attrs.update(dataset_role="historical_vintages", source_sha256=digest)
    return data


def select_visible_vintages(vintages, cutoff, *, inclusive):
    """Select the latest published version of each observation at a cutoff."""
    if not isinstance(inclusive, bool):
        raise TypeError("inclusive must be an explicit boolean keyword.")
    if (
        not isinstance(vintages, pd.DataFrame)
        or vintages.attrs.get("dataset_role") != "historical_vintages"
    ):
        raise ValueError("Use historical vintages returned by load_vintages().")
    cutoff = pd.Timestamp(cutoff)
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("cutoff must include a timezone.")
    cutoff = cutoff.tz_convert(ET)
    cutoff_day = pd.Timestamp(cutoff.date())
    data = vintages.copy()
    published = data["release_datetime_et"]
    known_time = published.notna()
    unpublished = data["missing_reason"].eq("NOT_PUBLISHED")
    publication_day = data["release_date"].fillna(data["vintage_start"])
    unknown_time = ~known_time & ~unpublished
    before_cutoff = published.le(cutoff) if inclusive else published.lt(cutoff)
    eligible = (
        (known_time & before_cutoff)
        | (unknown_time & publication_day.lt(cutoff_day))
        | (unpublished & data["vintage_start"].le(cutoff_day))
    )

    # Availability comes from publication evidence; vintage_end is never a filter.
    snapshot = (
        data.loc[eligible].sort_values(VINTAGE_KEYS)
        .drop_duplicates(OBSERVATION_KEYS, keep="last").copy()
    )
    same_day_can_precede = inclusive or cutoff > cutoff.normalize()
    uncertain = data.loc[
        unknown_time & publication_day.eq(cutoff_day) & same_day_can_precede
    ]
    if not uncertain.empty:
        latest = snapshot.set_index(OBSERVATION_KEYS)["vintage_start"].rename("selected_start")
        uncertain = uncertain.join(latest, on=OBSERVATION_KEYS)
        relevant = (
            uncertain["selected_start"].isna()
            | uncertain["vintage_start"].ge(uncertain["selected_start"])
        )
        if relevant.any():
            keys = uncertain.loc[relevant, VINTAGE_KEYS].head(3).to_dict("records")
            raise ValueError(f"Unknown same-day publication time at {cutoff.isoformat()}: {keys}")

    snapshot["availability_basis"] = "OFFICIAL_RELEASE_TIME"
    snapshot.loc[snapshot["release_datetime_et"].isna(), "availability_basis"] = "PRIOR_DATE_BOUND"
    snapshot.loc[
        snapshot["missing_reason"].eq("NOT_PUBLISHED"), "availability_basis"
    ] = "NOT_PUBLISHED_DATE_MARKER"
    snapshot["cutoff_datetime_et"] = cutoff
    snapshot["cutoff_inclusive"] = inclusive
    snapshot = snapshot.reset_index(drop=True)
    snapshot.attrs.update(
        dataset_role="realtime_snapshot", cutoff_datetime_et=cutoff.isoformat(),
        cutoff_inclusive=inclusive,
    )
    return snapshot


def latest_nonmissing(snapshot, series_id, n=1):
    """Return exactly n nonmissing observations, newest first."""
    if (
        not isinstance(snapshot, pd.DataFrame)
        or snapshot.attrs.get("dataset_role") != "realtime_snapshot"
        or snapshot.duplicated(OBSERVATION_KEYS).any()
    ):
        raise ValueError("Expected a snapshot from select_visible_vintages().")
    if isinstance(n, bool) or not isinstance(n, Integral):
        raise TypeError("n must be a positive integer.")
    if n < 1:
        raise ValueError("n must be a positive integer.")
    result = snapshot.loc[
        snapshot["series_id"].eq(series_id) & snapshot["value"].notna()
    ].sort_values("observation_date", ascending=False).head(n).copy()
    if len(result) != n:
        raise ValueError(
            f"{series_id}: need {n} nonmissing observations, found {len(result)} "
            f"at {snapshot.attrs.get('cutoff_datetime_et')}."
        )
    return result.reset_index(drop=True)


def get_observation(snapshot, series_id, observation_date):
    """Return one exact, nonmissing observation with its source evidence."""
    if (
        not isinstance(snapshot, pd.DataFrame)
        or snapshot.attrs.get("dataset_role") != "realtime_snapshot"
        or snapshot.duplicated(OBSERVATION_KEYS).any()
    ):
        raise ValueError("Expected a snapshot from select_visible_vintages().")
    observation = pd.Timestamp(observation_date)
    if pd.isna(observation) or observation.tzinfo is not None or observation != observation.normalize():
        raise ValueError("observation_date must be an unambiguous calendar date.")
    result = snapshot.loc[
        snapshot["series_id"].eq(series_id) & snapshot["observation_date"].eq(observation)
    ]
    if len(result) != 1:
        raise ValueError(
            f"{series_id}: no unique visible observation for {observation.date()} "
            f"at {snapshot.attrs.get('cutoff_datetime_et')}."
        )
    row = result.iloc[0].copy()
    if pd.isna(row["value"]):
        raise ValueError(f"{series_id} {observation.date()}: missing value ({row['missing_reason']}).")
    return row


def claims_reference_week(anchor_month):
    """Return the Saturday ending the week containing the month's twelfth."""
    month = pd.Timestamp(anchor_month)
    if pd.isna(month) or month.tzinfo is not None:
        raise ValueError("anchor_month must identify a calendar month without a timezone.")
    twelfth = month.normalize().replace(day=12)
    return twelfth + pd.Timedelta(days=(5 - twelfth.dayofweek) % 7)
