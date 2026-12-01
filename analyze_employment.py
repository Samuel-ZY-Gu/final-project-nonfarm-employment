"""Analyze revised employment snapshots without using real-time forecasts."""

import hashlib
import json
import math
import os
import platform
import tempfile
import textwrap
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
INPUTS = ("data/processed/employment_monthly.csv",
          "data/processed/employment_monthly.metadata.json",
          "data/processed/employment_quality.csv")
SECTORS = {
    "USMINE": "Mining and logging", "USCONS": "Construction", "MANEMP": "Manufacturing",
    "USTPU": "Trade, transportation, and utilities", "USINFO": "Information",
    "USFIRE": "Financial activities", "USPBS": "Professional and business services",
    "USEHS": "Private education and health services", "USLAH": "Leisure and hospitality",
    "USSERV": "Other services", "USGOVT": "Government",
}
STUDY_START, STUDY_END = "2015-01-01", "2026-10-01"
BASELINE_MONTH = "2020-02-01"
TROUGH_START, TROUGH_END = "2020-03-01", "2021-12-01"
SNAPSHOT_REFERENCE = "2026-11-21"
BASIS = "revised_snapshot_diagnostic"
TOTAL = "results/employment_analysis_total_summary.csv"
SECTOR = "results/employment_analysis_sector_summary.csv"
NAIVE = "results/employment_analysis_naive_check.csv"
METRICS = "results/employment_analysis_naive_metrics.csv"
DESCRIPTIVE = "results/employment_analysis_descriptive.csv"
CSV_ROWS = {TOTAL: 1, SECTOR: 11, NAIVE: 22, METRICS: 1, DESCRIPTIVE: 6}
FIGURE_SIZES = {
    "figures/employment_analysis_figure1.png": (8.0, 5.0),
    "figures/employment_analysis_sector_indices.png": (8.5, 9.7),
    "figures/employment_analysis_monthly_change.png": (8.0, 6.6),
    "figures/employment_analysis_sector_recovery.png": (8.5, 7.8),
}
METADATA = "results/employment_analysis.metadata.json"
OUTPUTS = tuple(CSV_ROWS) + tuple(FIGURE_SIZES) + (METADATA,)
PERIODS = (("2015-2019", "2015-01-01", "2019-12-01"),
           ("2020-2021", "2020-01-01", "2021-12-01"),
           ("2022-2026.10", "2022-01-01", STUDY_END))
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
BLUE, ORANGE, TEAL = "#315F80", "#B66B3D", "#297D76"
STYLE = {"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 12.5,
         "axes.labelsize": 12, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
         "axes.spines.top": False, "axes.spines.right": False,
         "axes.edgecolor": "#777777", "axes.grid": True, "grid.alpha": 0.18,
         "grid.linewidth": 0.7, "text.usetex": False, "figure.facecolor": "white",
         "axes.facecolor": "white", "savefig.facecolor": "white", "axes.axisbelow": True}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_text(payload):
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _environment():
    result = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "matplotlib", "Pillow"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "NOT_INSTALLED"
    return result


def _input_hashes():
    return {name: _sha256(PROJECT_DIR / name) for name in INPUTS}


def _check_sources(provenance):
    _require(_input_hashes() == provenance["input_sha256"]
             and _sha256(Path(__file__)) == provenance["script_sha256"],
             "An analysis input or script changed during execution; no COMPLETE bundle can be published.")


def load_employment_data():
    """Read and cross-check only the three approved economic input files."""
    hashes = _input_hashes()
    frame = pd.read_csv(PROJECT_DIR / INPUTS[0])
    metadata = json.loads((PROJECT_DIR / INPUTS[1]).read_text(encoding="utf-8"))
    quality = pd.read_csv(PROJECT_DIR / INPUTS[2])
    expected_columns = ["observation_date", "PAYEMS"] + list(SECTORS)
    _require(frame.shape == (166, 13) and frame.columns.tolist() == expected_columns,
             "The employment input must contain 166 months and the twelve expected series.")
    frame["observation_date"] = pd.to_datetime(frame["observation_date"], format="%Y-%m-%d", errors="raise")
    expected_dates = pd.date_range("2013-01-01", STUDY_END, freq="MS")
    _require(pd.DatetimeIndex(frame["observation_date"]).equals(expected_dates),
             "Employment dates must be sorted, unique and complete monthly starts.")
    frame = frame.set_index("observation_date")
    for column in frame:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    values = frame.to_numpy(dtype=float)
    _require(np.isfinite(values).all() and (values > 0).all(), "Employment levels must be positive and finite.")
    _require(metadata["dataset_role"] == "descriptive_snapshot"
             and metadata["units"] == "Thousands of Persons"
             and metadata["seasonal_adjustment"] == "Seasonally Adjusted"
             and metadata["rows"] == 166 and metadata["employment_series"] == 12
             and metadata["output_sha256"] == hashes[INPUTS[0]], "Employment metadata or its output hash is inconsistent.")
    _require(len(quality) == 12 and not quality["series_id"].duplicated().any()
             and set(quality["series_id"]) == set(frame.columns)
             and quality["status"].eq("PASS").all() and quality["rows"].eq(166).all()
             and quality["units"].eq("Thousands of Persons").all()
             and quality["seasonal_adjustment"].eq("Seasonally Adjusted").all(),
             "The twelve quality records must confirm the approved units and passing checks.")
    _require(quality[["missing_values", "duplicate_dates", "missing_months", "unexpected_dates"]].eq(0).all().all(),
             "The employment quality records contain unresolved failures.")
    _require(all(metadata["source_files"].get(row.series_id) == row.source_sha256 for row in quality.itertuples()),
             "Quality and metadata source hashes disagree.")
    provenance = {"input_sha256": hashes, "script_sha256": _sha256(Path(__file__)),
                  "input_processed_created_at_utc": metadata["created_at_utc"], "environment": _environment()}
    _check_sources(provenance)
    return frame, provenance


def prepare_analysis_data(employment):
    """Difference the full history before selecting study or diagnostic months."""
    monthly = employment.copy()
    monthly["payroll_change"] = monthly["PAYEMS"].diff()
    monthly["naive_prediction"] = monthly["payroll_change"].shift(1)
    study = monthly.loc[STUDY_START:STUDY_END].copy()
    _require(len(study) == 142 and np.isfinite(study[["PAYEMS", "payroll_change"]]).all().all(),
             "The 142-month study needs complete levels and changes, including January 2015.")
    indices = study[list(SECTORS)].div(study.loc[STUDY_START, list(SECTORS)], axis="columns") * 100.0
    return monthly, study, indices


def calculate_pandemic_episode(series, *, recovery_rule):
    """Find the earliest trough and a strictly post-trough recovery month."""
    _require(recovery_rule in ("strictly_above", "at_least"), "An explicit supported recovery rule is required.")
    series = series.sort_index()
    baseline = float(series.loc[BASELINE_MONTH])
    window = series.loc[TROUGH_START:TROUGH_END]
    _require(baseline > 0 and not window.empty and np.isfinite(series.to_numpy(dtype=float)).all(),
             "A pandemic episode needs positive baseline and finite observations.")
    trough_date = window.idxmin()
    trough = float(window.loc[trough_date])
    later = series.loc[(series.index > trough_date) & (series.index <= pd.Timestamp(STUDY_END))]
    eligible = later.loc[later > baseline] if recovery_rule == "strictly_above" else later.loc[later >= baseline]
    recovered = not eligible.empty
    recovery = eligible.index[0] if recovered else None
    return {"baseline_month": "2020-02", "baseline_level": baseline,
            "trough_month": trough_date.strftime("%Y-%m"), "trough_level": trough,
            "decline_thousands": baseline - trough, "decline_pct": 100.0 * (baseline - trough) / baseline,
            "boundary_trough": trough_date == pd.Timestamp(TROUGH_END),
            "recovery_month": recovery.strftime("%Y-%m") if recovered else "",
            "recovery_level": float(eligible.iloc[0]) if recovered else None,
            "recovery_months": (recovery.year - 2020) * 12 + recovery.month - 2 if recovered else None,
            "recovered": recovered}


def build_analysis_tables(monthly, study):
    """Build five deterministic tables, keeping the snapshot diagnostic separate."""
    episode = calculate_pandemic_episode(monthly["PAYEMS"], recovery_rule="strictly_above")
    total = pd.DataFrame([{"series_id": "PAYEMS", **episode, "recovery_comparison": ">",
                           "endpoint_month": "2026-10", "endpoint_level": float(study["PAYEMS"].iloc[-1])}])
    sector_rows = [{"sector_code": code, "sector_name": name,
                    **calculate_pandemic_episode(monthly[code], recovery_rule="at_least")}
                   for code, name in SECTORS.items()]
    sectors = pd.DataFrame(sector_rows)
    sectors["recovery_months"] = sectors["recovery_months"].astype("Int64")
    diagnostic = monthly.loc["2025-01-01":STUDY_END, ["payroll_change", "naive_prediction"]].copy()
    _require(len(diagnostic) == 22 and np.isfinite(diagnostic.to_numpy()).all(), "The snapshot diagnostic requires all 22 targets.")
    errors = diagnostic["payroll_change"].to_numpy() - diagnostic["naive_prediction"].to_numpy()
    naive = pd.DataFrame({"target_month": diagnostic.index.strftime("%Y-%m"),
                          "actual_change": diagnostic["payroll_change"].to_numpy(),
                          "prediction_change": diagnostic["naive_prediction"].to_numpy(),
                          "error": errors, "absolute_error": np.abs(errors), "squared_error": errors ** 2,
                          "evaluation_basis": BASIS, "snapshot_reference_date": SNAPSHOT_REFERENCE,
                          "units": "thousands of persons"})
    metrics = pd.DataFrame([{"evaluation_basis": BASIS, "method": "naive_previous_month_change",
                             "target_start": "2025-01", "target_end": "2026-10", "n_predictions": 22,
                             "mae": float(np.mean(np.abs(errors))), "rmse": float(np.sqrt(np.mean(errors ** 2))),
                             "error_definition": "actual - prediction", "snapshot_reference_date": SNAPSHOT_REFERENCE,
                             "units": "thousands of persons"}])
    descriptions = []
    for label, start, end in PERIODS:
        selected = study.loc[start:end]
        for variable, column in (("employment_level", "PAYEMS"), ("monthly_change", "payroll_change")):
            values = selected[column].to_numpy(dtype=float)
            q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
            descriptions.append({"period": label, "variable": variable, "first_month": start[:7], "last_month": end[:7],
                                 "n": len(values), "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)),
                                 "min": float(np.min(values)), "q25": float(q25), "median": float(median),
                                 "q75": float(q75), "max": float(np.max(values)), "units": "thousands of persons"})
    return {TOTAL: total, SECTOR: sectors, NAIVE: naive, METRICS: metrics,
            DESCRIPTIVE: pd.DataFrame(descriptions)}


@contextmanager
def _plotting_context():
    """Initialize headless plotting only for new figures, with a temporary cache."""
    previous = os.environ.get("MPLCONFIGDIR")
    with tempfile.TemporaryDirectory(prefix="employment-analysis-mpl-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            with plt.rc_context(STYLE):
                yield plt
        finally:
            if previous is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = previous


def _pyplot():
    import matplotlib.pyplot as plt
    return plt


def _month_label(value):
    date = pd.Timestamp(value)
    return "{} {}".format(MONTHS[date.month - 1], date.year)


def _time_axis(ax, sparse=False):
    years = [2015, 2020, 2026] if sparse else [2015, 2017, 2019, 2021, 2023, 2025]
    ax.set_xticks([pd.Timestamp(year, 1, 1) for year in years], [str(year) for year in years])
    ax.set_xlim(pd.Timestamp(STUDY_START), pd.Timestamp(STUDY_END))
    ax.yaxis.set_major_formatter("{x:,.0f}")


def _caption(figure, text, x=0.12):
    lines = [textwrap.fill(line, width=84) for line in text.split("\n")]
    figure.text(x, 0.025, "\n".join(lines), ha="left", va="bottom", fontsize=11.2, linespacing=1.3)


def plot_figure1(study, total_summary):
    """Reproduce the proposal's four annotated payroll levels."""
    plt = _pyplot()
    row = total_summary.iloc[0]
    figure, ax = plt.subplots(figsize=FIGURE_SIZES["figures/employment_analysis_figure1.png"])
    figure.subplots_adjust(left=0.17, right=0.97, bottom=0.27, top=0.89)
    figure.suptitle("U.S. total nonfarm payroll employment", y=0.97, fontsize=15)
    ax.plot(study.index, study["PAYEMS"], color=BLUE, linewidth=1.8, label="PAYEMS")
    ax.axhline(row.baseline_level, color="#888888", linestyle="--", linewidth=0.9, alpha=0.65)
    points = [(row.baseline_month, row.baseline_level, (-20,45), "right"),
              (row.trough_month, row.trough_level, (24,22), "left"),
              (row.recovery_month, row.recovery_level, (-12,28), "right"),
              (row.endpoint_month, row.endpoint_level, (-12,-28), "right")]
    for month, level, offset, alignment in points:
        date = pd.Timestamp(month + "-01")
        ax.scatter([date], [level], color=ORANGE, s=32, zorder=4, clip_on=False)
        ax.annotate("{}\n{:,.0f}".format(_month_label(date), level), (date,level),
                    xytext=offset, textcoords="offset points", ha=alignment, fontsize=11.5,
                    arrowprops={"arrowstyle": "-", "color": "#666666", "linewidth": 0.7})
    ax.set_ylim(125000, 165000)
    ax.set_yticks([130000,140000,150000,160000], ["130,000","140,000","150,000","160,000"])
    ax.set_ylabel("Employment\n(thousands of persons)")
    _time_axis(ax)
    ax.legend(loc="upper left", frameon=False)
    _caption(figure, "Source: BLS Current Employment Statistics via FRED (PAYEMS).\n"
             "Monthly, seasonally adjusted; thousands of persons.\n"
             "Revised snapshot reference: November 21, 2026. Vertical axis truncated.\n"
             "Feb-Apr 2020 decline: {:,.0f} thousand ({:.2f}%).".format(row.decline_thousands, row.decline_pct))
    return figure


def plot_monthly_changes(study):
    """Show the full range and an explicitly clipped display-only detail panel."""
    plt = _pyplot()
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=FIGURE_SIZES["figures/employment_analysis_monthly_change.png"])
    figure.subplots_adjust(left=0.18, right=0.97, top=0.88, bottom=0.23, hspace=0.42)
    figure.suptitle("Monthly changes in total nonfarm payroll employment", y=0.97, fontsize=15)
    changes = study["payroll_change"]
    for ax in axes:
        ax.plot(study.index, changes, color=BLUE, linewidth=1.3, label="Monthly change")
        ax.axhline(0, color="#777777", linewidth=0.8)
        ax.axvspan(pd.Timestamp(TROUGH_START), pd.Timestamp("2022-01-01"), color="#999999", alpha=0.10)
        ax.set_ylabel("Change\n(thousands)")
        _time_axis(ax)
    axes[0].set_title("A. Full range", loc="left")
    padding = float(changes.max() - changes.min()) * 0.13
    axes[0].set_ylim(float(changes.min())-padding, float(changes.max())+padding)
    for date, offset in [(changes.idxmin(),(22,20)), (changes.idxmax(),(32,-56))]:
        value = float(changes.loc[date])
        axes[0].annotate("{}: {:+,.0f}".format(_month_label(date), value), (date,value),
                         xytext=offset, textcoords="offset points", fontsize=11.3,
                         arrowprops={"arrowstyle": "-", "color": "#666666", "linewidth": 0.7})
    axes[1].set_title("B. Detail: -1,000 to +1,000 thousand", loc="left")
    axes[1].set_ylim(-1000,1000)
    for mask, boundary, marker in [(changes > 1000, 940, "^"), (changes < -1000, -940, "v")]:
        axes[1].scatter(study.index[mask], np.repeat(boundary,int(mask.sum())), marker=marker,
                        color=ORANGE, s=28, zorder=4)
    _caption(figure, "Source: BLS CES via FRED (PAYEMS). Monthly, seasonally adjusted.\n"
             "Revised snapshot reference: November 21, 2026.\n"
             "Shaded: Mar 2020–Dec 2021.\n"
             "Panel B changes the display range only; triangles mark off-scale months.\n"
             "All actual values remain in panel A and the descriptive statistics.")
    return figure


def plot_sector_indices(indices):
    """Use a common vertical scale for all eleven industry index panels."""
    plt = _pyplot()
    figure, axes = plt.subplots(4, 3, sharex=True, sharey=True,
                               figsize=FIGURE_SIZES["figures/employment_analysis_sector_indices.png"])
    figure.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.13, hspace=0.57, wspace=0.24)
    figure.suptitle("Employment across 11 CES supersectors", y=0.97, fontsize=16)
    low = math.floor(float(indices.to_numpy().min())/10)*10 - 5
    high = math.ceil(float(indices.to_numpy().max())/10)*10 + 5
    ticks = np.arange(math.ceil(low/25)*25, high+1, 25)
    for ax, (code, name) in zip(axes.flat, SECTORS.items()):
        ax.plot(indices.index, indices[code], color=BLUE, linewidth=1.5, label=code)
        ax.axhline(100, color="#777777", linestyle="--", linewidth=0.8)
        ax.axvspan(pd.Timestamp(TROUGH_START), pd.Timestamp("2022-01-01"), color="#999999", alpha=0.12)
        ax.set_title(textwrap.fill(name, 24), loc="left", fontsize=12.3, pad=7)
        ax.set_yticks(ticks)
        ax.set_ylim(low, high)
        _time_axis(ax, sparse=True)
        if code == "USLAH":
            ax.tick_params(axis="x", labelbottom=True)
    axes.flat[-1].set_axis_off()
    axes.flat[-1].text(0, 0.98, "Shared vertical scale\nJan 2015 = 100\nShaded: Mar 2020 to\nDec 2021\n"
                       "Public education is\nincluded in government.", transform=axes.flat[-1].transAxes,
                       va="top", fontsize=11.5, linespacing=1.3)
    figure.supylabel("Employment index (Jan 2015 = 100)", x=0.015, fontsize=12)
    _caption(figure, "Source: BLS CES via FRED. Monthly, seasonally adjusted.\n"
             "Revised snapshot reference: November 21, 2026. All panels use the same scale.", x=0.10)
    return figure


def plot_sector_recovery(sector_summary):
    """Plot the same summary-table losses and calendar recovery durations."""
    plt = _pyplot()
    ordered = sector_summary.sort_values(["decline_pct", "sector_code"], ascending=[False,True]).reset_index(drop=True)
    figure, axes = plt.subplots(1, 2, sharey=True,
                               figsize=FIGURE_SIZES["figures/employment_analysis_sector_recovery.png"])
    figure.subplots_adjust(left=0.34, right=0.98, top=0.86, bottom=0.19, wspace=0.16)
    figure.suptitle("Pandemic employment loss and recovery", y=0.975, fontsize=16)
    figure.text(0.34, 0.925, "Supersectors ranked by decline, largest first", fontsize=11.3)
    positions = np.arange(len(ordered))
    axes[0].barh(positions, ordered["decline_pct"], color=ORANGE, height=0.63)
    axes[0].set_yticks(positions, [textwrap.fill(name,26) for name in ordered["sector_name"]])
    axes[0].invert_yaxis()
    axes[0].set_title("Pandemic decline", loc="left", pad=12)
    axes[0].set_xlabel("Decline (% of Feb 2020 level)")
    largest = float(ordered["decline_pct"].max())
    axes[0].set_xlim(min(0,float(ordered["decline_pct"].min())*1.2), max(5,largest*1.25))
    for y, row in ordered.iterrows():
        axes[0].text(row.decline_pct + largest*0.025, y, "{:.1f}%".format(row.decline_pct),
                     va="center", fontsize=11.3)
        if row.recovered:
            months = int(row.recovery_months)
            axes[1].barh(y, months, color=TEAL, height=0.63)
            axes[1].text(months+2, y, str(months), va="center", fontsize=11.5)
        else:
            axes[1].text(2, y, "Not recovered\nby 2026-10", va="center", fontsize=11.3, color="#555555")
    axes[1].set_xlim(0, 92)
    axes[1].set_xticks([0,20,40,60,80])
    axes[1].set_title("Time to recovery", loc="left", pad=12)
    axes[1].set_xlabel("Months from Feb 2020")
    axes[1].tick_params(axis="y", labelleft=False)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    _caption(figure, "Trough: minimum during Mar 2020-Dec 2021. Recovery: first post-trough\n"
             "month at or above the Feb 2020 level; duration is measured from Feb 2020.\n"
             "Source: BLS CES via FRED. Revised snapshot reference: November 21, 2026.", x=0.045)
    return figure


def _csv_payloads(tables):
    _require(set(tables) == set(CSV_ROWS), "Unexpected analysis table set.")
    for name, rows in CSV_ROWS.items():
        _require(len(tables[name]) == rows, "Unexpected analysis row count: " + name)
    return {name: tables[name].to_csv(index=False, float_format="%.17g", na_rep="", lineterminator="\n").encode("utf-8")
            for name in CSV_ROWS}


def _specification():
    return {"dataset_role": "descriptive_revised_snapshot", "snapshot_reference_date": SNAPSHOT_REFERENCE,
            "study_start": STUDY_START, "study_end": STUDY_END, "baseline_month": BASELINE_MONTH,
            "trough_window": [TROUGH_START, TROUGH_END], "trough_ties": "earliest month",
            "recovery_search": "strictly after trough, through 2026-10",
            "total_recovery_comparison": ">", "sector_recovery_comparison": ">=",
            "recovery_months_from": "2020-02", "unrecovered_values": "blank month/count; recovered=False",
            "diagnostic_basis": BASIS, "diagnostic_targets": ["2025-01","2026-10"],
            "diagnostic_error": "actual - prediction", "difference_policy": "full history before sample selection",
            "descriptive_std_ddof": 1, "quantile_method": "linear", "csv_float_format": "%.17g",
            "figure_dpi": 300, "figure_sizes_inches": {name: list(size) for name,size in FIGURE_SIZES.items()},
            "font_family": "DejaVu Sans", "png_software_metadata": "omitted", "monthly_zoom": [-1000,1000],
            "sector_plot_order": "decline_pct descending, sector_code ascending",
            "png_verification": "existence and nonempty only; creation hashes are provenance, not verification gates"}


def verify_existing_analysis(tables, provenance):
    """Strictly verify CSV/JSON, checking PNG presence without plotting imports."""
    present = [(PROJECT_DIR/name).exists() or (PROJECT_DIR/name).is_symlink() for name in OUTPUTS]
    if not any(present):
        return False
    if not all(present):
        raise FileExistsError("Partial analysis outputs exist; no files will be regenerated or overwritten.")
    path = PROJECT_DIR/METADATA
    raw = path.read_text(encoding="utf-8")
    metadata = json.loads(raw)
    _require(raw == _json_text(metadata), "Analysis metadata serialization changed.")
    expected = metadata.pop("content_sha256")
    _require(expected == hashlib.sha256(_json_text(metadata).encode()).hexdigest(), "Analysis metadata hash changed.")
    _require(metadata["status"] == "COMPLETE" and metadata["specification"] == _specification(),
             "The analysis completion state or specification differs.")
    _require(metadata["input_sha256"] == provenance["input_sha256"]
             and metadata["script_sha256"] == provenance["script_sha256"], "Analysis input or code hashes changed.")
    payloads = _csv_payloads(tables)
    _require(set(metadata["output_sha256"]) == set(CSV_ROWS) | set(FIGURE_SIZES), "Recorded analysis output set differs.")
    for name, content in payloads.items():
        _require((PROJECT_DIR/name).read_bytes() == content
                 and metadata["output_sha256"][name] == hashlib.sha256(content).hexdigest(),
                 "A frozen analysis CSV differs: " + name)
    for name in FIGURE_SIZES:
        image = PROJECT_DIR/name
        _require(image.is_file() and image.stat().st_size > 0, "An analysis image is missing or empty: " + name)
    _check_sources(provenance)
    if _environment() != metadata["environment"]:
        print("Warning: runtime versions differ; the saved analysis was verified without redrawing images.")
    return True


def save_analysis_bundle(tables, figures, provenance):
    """Create ten new outputs exclusively and write COMPLETE metadata last."""
    _require(not any((PROJECT_DIR/name).exists() or (PROJECT_DIR/name).is_symlink() for name in OUTPUTS),
             "Analysis outputs already exist; no overwrite is allowed.")
    _require(set(figures) == set(FIGURE_SIZES), "All four analysis figures are required.")
    _check_sources(provenance)
    payloads = _csv_payloads(tables)
    for name in OUTPUTS:
        (PROJECT_DIR/name).parent.mkdir(parents=True, exist_ok=True)
    for name, content in payloads.items():
        with (PROJECT_DIR/name).open("xb") as stream:
            stream.write(content)
    for name, figure in figures.items():
        with (PROJECT_DIR/name).open("xb") as stream:
            figure.savefig(stream, format="png", dpi=300, metadata={"Software": None})
    _check_sources(provenance)
    metadata = {"schema_version": 1, "status": "COMPLETE", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                **provenance, "specification": _specification(), "row_counts": CSV_ROWS,
                "output_sha256": {name: _sha256(PROJECT_DIR/name) for name in tuple(CSV_ROWS)+tuple(FIGURE_SIZES)},
                "image_hash_role": "Recorded at creation only; existing image hashes are intentionally not compared.",
                "figure_table_sources": {"figures/employment_analysis_sector_recovery.png": SECTOR},
                "snapshot_date_basis": "Proposal reference date; separate from input processing and analysis generation times.",
                "diagnostic_note": "Revised-snapshot diagnostic, not a real-time backtest; no real-time metrics were read or combined."}
    metadata["content_sha256"] = hashlib.sha256(_json_text(metadata).encode()).hexdigest()
    with (PROJECT_DIR/METADATA).open("x", encoding="utf-8") as stream:
        stream.write(_json_text(metadata))
    return metadata


def main():
    """Create the analysis once, otherwise verify the unchanged existing bundle."""
    employment, provenance = load_employment_data()
    monthly, study, indices = prepare_analysis_data(employment)
    tables = build_analysis_tables(monthly, study)
    if verify_existing_analysis(tables, provenance):
        print("Existing employment analysis verified; no files changed.")
        return
    figures = {}
    with _plotting_context() as plt:
        try:
            figures["figures/employment_analysis_figure1.png"] = plot_figure1(study,tables[TOTAL])
            figures["figures/employment_analysis_sector_indices.png"] = plot_sector_indices(indices)
            figures["figures/employment_analysis_monthly_change.png"] = plot_monthly_changes(study)
            figures["figures/employment_analysis_sector_recovery.png"] = plot_sector_recovery(tables[SECTOR])
            save_analysis_bundle(tables, figures, provenance)
        finally:
            for figure in figures.values():
                plt.close(figure)
    _require(verify_existing_analysis(tables, provenance), "Saved analysis verification failed.")
    print("Revised-snapshot employment analysis completed.")
    print("Figures: 4; result CSVs: 5; metadata JSON: 1")
    print("Naive diagnostic MAE:", tables[METRICS].iloc[0]["mae"])
    print("Naive diagnostic RMSE:", tables[METRICS].iloc[0]["rmse"])
    print("Output directories: figures and results")


if __name__ == "__main__":
    main()
