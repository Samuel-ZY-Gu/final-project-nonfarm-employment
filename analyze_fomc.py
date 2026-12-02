"""Describe frozen FOMC information sets and evaluate chronological baselines."""

import csv
import hashlib
import json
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
INPUT = 'data/processed/fomc_information_panel.csv'
CLASSES = ('Hike', 'Cut', 'Hold')
TIE_ORDER = ('Hold', 'Cut', 'Hike')
METHODS = ('expanding_majority', 'previous_decision')
FEATURES = {'payroll_change_lag0': 'thousands of persons',
            'unrate_monthly_change': 'percentage points per month',
            'cpi_yoy': 'percent', 'claims_reference_change': 'persons'}
THRESHOLDS = {'observation_months': 3, 'release_days': 35}
THRESHOLD_NOTE = ('Thresholds were set after inspecting the panel; they are descriptive flags only '
                  'and do not affect predictions, scoring or sample selection.')
GROUP_COUNTS = 'results/fomc_group_counts.csv'
FEATURE_SUMMARY = 'results/fomc_feature_summary.csv'
INFORMATION_AGE = 'results/fomc_information_age.csv'
PREDICTIONS = 'results/fomc_baseline_predictions.csv'
METRICS = 'results/fomc_baseline_metrics.csv'
CONFUSION = 'results/fomc_confusion_matrices.csv'
CSV_ROWS = {GROUP_COUNTS: 12, FEATURE_SUMMARY: 24, INFORMATION_AGE: 96,
            PREDICTIONS: 128, METRICS: 4, CONFUSION: 36}
FIGURE = 'figures/fomc_policy_timeline.png'
METADATA = 'results/fomc_analysis.metadata.json'
OUTPUTS = tuple(CSV_ROWS) + (FIGURE, METADATA)
CSV_TOLERANCES = {'rtol': 1e-12, 'atol': 1e-12}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_text(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'


def _environment():
    result = {'python': platform.python_version()}
    for package in ('numpy', 'pandas', 'matplotlib', 'scikit-learn'):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = 'NOT_INSTALLED'
    return result


def _check_sources(provenance):
    _require({INPUT: _sha256(PROJECT_DIR / INPUT)} == provenance['input_sha256']
             and _sha256(Path(__file__)) == provenance['script_sha256'],
             'The frozen input or analysis script changed during execution.')


def _groups(frame):
    return (('all', frame), ('exclude_elb', frame.loc[~frame['effective_lower_bound_flag']]))


def load_fomc_panel():
    """Read the sole approved panel and validate its existing information fields."""
    provenance = {'input_sha256': {INPUT: _sha256(PROJECT_DIR / INPUT)},
                  'script_sha256': _sha256(Path(__file__)), 'environment': _environment()}
    flags = ('cutoff_inclusive', 'effective_lower_bound_flag', 'is_policy_evaluation')
    frame = pd.read_csv(PROJECT_DIR / INPUT, dtype={name: 'string' for name in flags})
    required = set(FEATURES) | set(flags) | {
        'decision_date', 'cutoff_datetime_et', 'target_decision', 'scheduled_or_emergency',
        'previous_target_lower', 'previous_target_upper', 'payroll_observation_date',
        'payroll_report_release_datetime_et', 'payroll_report_age_days', 'payroll_age_cutoff_months'}
    _require(len(frame) == 96 and required.issubset(frame.columns),
             'The frozen FOMC panel must contain 96 meetings and all required columns.')
    for name in flags:
        _require(frame[name].isin(['True', 'False']).all(), 'Invalid Boolean field: ' + name)
        frame[name] = frame[name].map({'True': True, 'False': False}).astype(bool)
    for name in ('cutoff_datetime_et', 'payroll_report_release_datetime_et'):
        _require(frame[name].map(lambda value: isinstance(value, str)
                                 and datetime.fromisoformat(value).utcoffset() is not None).all(),
                 'Every statement and payroll-release timestamp must include its time zone.')
    statements = pd.to_datetime(frame['cutoff_datetime_et'], utc=True, errors='raise')
    releases = pd.to_datetime(frame['payroll_report_release_datetime_et'], utc=True, errors='raise')
    dates = pd.to_datetime(frame['decision_date'], format='%Y-%m-%d', errors='raise')
    observation = pd.to_datetime(frame['payroll_observation_date'], format='%Y-%m-%d', errors='raise')
    _require(not dates.duplicated().any() and not statements.duplicated().any()
             and statements.dt.tz_convert('America/New_York').dt.strftime('%Y-%m-%d').eq(frame['decision_date']).all(),
             'Decision dates and statement timestamps must be unique and agree in Eastern Time.')
    _require((releases < statements).all() and not frame['cutoff_inclusive'].any(),
             'The panel must describe information strictly before each statement.')
    numeric = list(FEATURES) + ['previous_target_lower', 'previous_target_upper',
                              'payroll_report_age_days', 'payroll_age_cutoff_months']
    for name in numeric:
        frame[name] = pd.to_numeric(frame[name], errors='raise')
    _require(np.isfinite(frame[numeric].to_numpy(dtype=float)).all(),
             'Required features and age/rate fields must be finite; no rows may be dropped.')
    month_ages = ((dates.dt.year - observation.dt.year) * 12 + dates.dt.month - observation.dt.month)
    elapsed = (statements - releases).dt.total_seconds() / 86400.0
    _require(observation.dt.day.eq(1).all() and frame['payroll_age_cutoff_months'].eq(month_ages).all()
             and np.allclose(frame['payroll_report_age_days'], elapsed, rtol=0, atol=1e-9),
             'Recorded payroll information ages disagree with the supplied dates.')
    lower, upper = frame['previous_target_lower'], frame['previous_target_upper']
    _require((lower >= 0).all() and (upper >= lower).all()
             and frame['effective_lower_bound_flag'].eq(lower.eq(0) & upper.eq(0.25)).all(),
             'The ELB flag must describe the target range before the decision.')
    _require(frame['target_decision'].isin(CLASSES).all()
             and frame['scheduled_or_emergency'].isin(['Scheduled', 'Emergency']).all(),
             'Unknown decision or meeting type.')
    first_2019 = statements.loc[dates.dt.year.eq(2019) & frame['scheduled_or_emergency'].eq('Scheduled')].min()
    _require(pd.notna(first_2019) and frame['is_policy_evaluation'].eq(statements >= first_2019).all(),
             'Evaluation must start with the first scheduled meeting of 2019.')
    frame['_statement_utc'] = statements
    frame = frame.sort_values('_statement_utc').reset_index(drop=True)
    _require(frame['decision_date'].iloc[0] == '2015-01-28'
             and frame['decision_date'].iloc[-1] == '2026-10-28'
             and frame.loc[frame['is_policy_evaluation'], 'decision_date'].iloc[0] == '2019-01-30',
             'The frozen historical or evaluation date range differs.')
    emergencies = frame.loc[frame['scheduled_or_emergency'].eq('Emergency')]
    _require(set(emergencies['decision_date']) == {'2020-03-03', '2020-03-15'}
             and emergencies['target_decision'].eq('Cut').all()
             and not emergencies['effective_lower_bound_flag'].any(), 'Emergency decision records differ.')
    _check_sources(provenance)
    return frame, provenance


def build_group_counts(panel):
    """Report class supports for both populations and both ELB groups."""
    records = []
    for population, frame in (('historical', panel), ('evaluation', panel.loc[panel['is_policy_evaluation']])):
        for group, selected in _groups(frame):
            for label in CLASSES:
                part = selected.loc[selected['target_decision'].eq(label)]
                emergency = int(part['scheduled_or_emergency'].eq('Emergency').sum())
                records.append({'population': population, 'group': group, 'decision_class': label,
                                'n': len(part), 'group_n': len(selected),
                                'share': len(part) / len(selected) if len(selected) else np.nan,
                                'n_scheduled': len(part) - emergency, 'n_emergency': emergency})
    return pd.DataFrame(records)


def summarize_features(panel):
    """Describe all original historical feature values by decision and ELB group."""
    records = []
    for group, selected in _groups(panel):
        for label in CLASSES:
            for feature, units in FEATURES.items():
                values = selected.loc[selected['target_decision'].eq(label), feature].to_numpy(dtype=float)
                _require(len(values) > 0 and np.isfinite(values).all(), 'A descriptive group is empty or has missing features.')
                q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75], method='linear')
                records.append({'group': group, 'decision_class': label, 'feature': feature, 'units': units,
                                'n': len(values), 'mean_value': float(np.mean(values)),
                                'std': float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                                'min': float(np.min(values)), 'q25': float(q25), 'median': float(median),
                                'q75': float(q75), 'max': float(np.max(values))})
    return pd.DataFrame(records)


def summarize_information_age(panel, thresholds):
    """Preserve recorded ages; add descriptive flags chosen after panel inspection."""
    columns = ['decision_date', 'cutoff_datetime_et', 'target_decision', 'scheduled_or_emergency',
               'effective_lower_bound_flag', 'is_policy_evaluation', 'payroll_observation_date',
               'payroll_report_release_datetime_et', 'payroll_age_cutoff_months', 'payroll_report_age_days']
    result = panel[columns].copy()
    result['stale_observation_month'] = result['payroll_age_cutoff_months'] >= thresholds['observation_months']
    result['stale_report_release'] = result['payroll_report_age_days'] > thresholds['release_days']
    result['is_stale'] = result['stale_observation_month'] | result['stale_report_release']
    result['stale_reason'] = [
        '; '.join(reason for condition, reason in ((month, 'observation_month_age'), (release, 'report_release_age')) if condition)
        for month, release in zip(result['stale_observation_month'], result['stale_report_release'])]
    return result


def predict_baselines(panel):
    """Predict from all earlier decisions, then admit the current outcome to history."""
    _require(panel['_statement_utc'].is_monotonic_increasing and not panel['_statement_utc'].duplicated().any(),
             'Baseline history must be strictly chronological.')
    counts = dict.fromkeys(CLASSES, 0)
    previous, records = None, []
    for index, row in enumerate(panel.to_dict('records')):
        if row['is_policy_evaluation']:
            _require(previous is not None, 'An evaluation meeting requires earlier decision history.')
            tied = [label for label in CLASSES if counts[label] == max(counts.values())]
            majority = next(label for label in TIE_ORDER if label in tied)
            audit = {name: row[name] for name in ('decision_date', 'cutoff_datetime_et', 'target_decision',
                                                'effective_lower_bound_flag', 'scheduled_or_emergency')}
            audit['actual_decision'] = audit.pop('target_decision')
            audit.update({'n_history': index, 'history_last_statement_datetime_et': previous['cutoff_datetime_et'],
                          'previous_decision_date': previous['decision_date'], 'previous_decision': previous['target_decision'],
                          'majority_tie': len(tied) > 1,
                          **{'history_' + label.lower() + '_n': counts[label] for label in CLASSES}})
            for method, prediction in zip(METHODS, (majority, previous['target_decision'])):
                records.append({**audit, 'method': method, 'predicted_decision': prediction,
                                'correct': prediction == row['target_decision']})
        counts[row['target_decision']] += 1
        previous = row
    return pd.DataFrame(records)


def evaluate_baselines(predictions, class_order):
    """Score the same predictions twice; absent true classes have undefined recall."""
    _require(tuple(class_order) == CLASSES, 'Confusion matrices require Hike, Cut, Hold order.')
    _require(len(predictions) > 0 and predictions['actual_decision'].isin(CLASSES).all()
             and predictions['predicted_decision'].isin(CLASSES).all(), 'Evaluation needs valid nonempty predictions.')
    metrics, cells = [], []
    lookup = {label: index for index, label in enumerate(class_order)}
    for method in predictions['method'].drop_duplicates():
        for group, selected in _groups(predictions.loc[predictions['method'].eq(method)]):
            _require(len(selected) > 0, 'An evaluation group is empty.')
            matrix = np.zeros((3, 3), dtype=int)
            for actual, predicted in zip(selected['actual_decision'], selected['predicted_decision']):
                matrix[lookup[actual], lookup[predicted]] += 1
            support = matrix.sum(axis=1)
            present = support > 0
            recalls = np.divide(np.diag(matrix), support, out=np.full(3, np.nan), where=present)
            metrics.append({'method': method, 'group': group, 'n': len(selected),
                            'n_hike': int(support[0]), 'n_cut': int(support[1]), 'n_hold': int(support[2]),
                            'n_emergency': int(selected['scheduled_or_emergency'].eq('Emergency').sum()),
                            'n_classes_present': int(present.sum()), 'balanced_accuracy': float(np.mean(recalls[present])),
                            'accuracy': float(np.trace(matrix) / len(selected)),
                            'primary_metric': 'balanced_accuracy', 'accuracy_role': 'auxiliary'})
            for i, actual in enumerate(class_order):
                for j, predicted in enumerate(class_order):
                    cells.append({'method': method, 'group': group, 'actual_class': actual,
                                  'predicted_class': predicted, 'count': int(matrix[i, j]),
                                  'actual_support': int(support[i]),
                                  'row_fraction': float(matrix[i, j] / support[i]) if support[i] else np.nan})
    return pd.DataFrame(metrics), pd.DataFrame(cells)


@contextmanager
def _plotting_context():
    """Load plotting only when creating a new bundle, using a temporary font cache."""
    previous = os.environ.get('MPLCONFIGDIR')
    with tempfile.TemporaryDirectory(prefix='fomc-analysis-mpl-') as cache:
        os.environ['MPLCONFIGDIR'] = cache
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            style = {'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.titlesize': 13,
                     'axes.labelsize': 12, 'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#777777', 'axes.grid': True, 'axes.axisbelow': True,
                     'grid.alpha': 0.18, 'grid.linewidth': 0.7, 'text.usetex': False,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'}
            with plt.rc_context(style):
                yield plt
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR', None)
            else:
                os.environ['MPLCONFIGDIR'] = previous


def plot_policy_timeline(panel, information_age):
    """Show discrete pre-statement target intervals and the corresponding decisions."""
    import matplotlib.pyplot as plt
    figure, ax = plt.subplots(figsize=(8.5, 6.2))
    figure.subplots_adjust(left=0.17, right=0.94, bottom=0.33, top=0.87)
    figure.suptitle('FOMC decisions and pre-statement target ranges', y=0.975, fontsize=15)
    figure.text(0.17, 0.915, 'January 2015-October 2026; 96 decisions', fontsize=11.5)
    dates = pd.to_datetime(panel['decision_date'], format='%Y-%m-%d')
    midpoint = (panel['previous_target_lower'] + panel['previous_target_upper']) / 2.0
    colors = {'Hike': '#B66B3D', 'Cut': '#315F80', 'Hold': '#777777'}
    markers = {'Hike': '^', 'Cut': 'v', 'Hold': 'o'}
    for label in CLASSES:
        selected = panel['target_decision'].eq(label)
        ax.vlines(dates[selected], panel.loc[selected, 'previous_target_lower'],
                  panel.loc[selected, 'previous_target_upper'], color=colors[label], linewidth=2.2, alpha=0.8)
        ax.scatter(dates[selected], midpoint[selected], marker=markers[label], color=colors[label],
                   s=27, label=label, zorder=3)
    emergency = panel['scheduled_or_emergency'].eq('Emergency')
    stale = panel['decision_date'].isin(information_age.loc[information_age['is_stale'], 'decision_date'])
    ax.scatter(dates[emergency], midpoint[emergency], facecolors='none', edgecolors='#111111',
               s=92, linewidths=1.3, label='Emergency decision', zorder=4)
    ax.scatter(dates[stale], midpoint[stale], marker='D', facecolors='none', edgecolors='#B66B3D',
               s=85, linewidths=1.3, label='Older employment data', zorder=4)
    months = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
    for flag, kind in ((emergency, 'emergency'), (stale, 'stale')):
        for index, position in enumerate(np.flatnonzero(flag.to_numpy())):
            date = dates.iloc[position]
            text = '{} {}, {}'.format(months[date.month-1], date.day, date.year)
            if kind == 'emergency':
                offset, alignment = ((-32, 75), 'right') if index == 0 else ((18, 112), 'center')
                text += '\nEmergency cut'
            else:
                offset, alignment = ((8, 24), 'left') if index % 2 == 0 else ((-2, -100), 'right')
                observation = pd.Timestamp(panel.iloc[position]['payroll_observation_date'])
                details = '{} {} payroll data'.format(months[observation.month-1], observation.year)
                text += '\n' + textwrap.fill(details, width=12 if index % 2 == 0 else 80)
            ax.annotate(text, (date, midpoint.iloc[position]), xytext=offset, textcoords='offset points',
                        ha=alignment, fontsize=10.8,
                        arrowprops={'arrowstyle': '-', 'color': '#555555', 'linewidth': 0.7})
    ax.set_ylabel('Target range before statement\n(percent)')
    ax.set_ylim(-0.15, 6.4)
    ax.set_yticks(np.arange(0, 7))
    ax.yaxis.set_major_formatter('{x:,.2f}')
    years = range(2015, 2028, 2)
    ax.set_xticks([pd.Timestamp(year, 1, 1) for year in years], [str(year) for year in years])
    ax.set_xlim(dates.min()-pd.Timedelta(days=40), pd.Timestamp(years[-1], 1, 1)+pd.Timedelta(days=35))
    figure.legend(*ax.get_legend_handles_labels(), loc='center', bbox_to_anchor=(0.55, 0.245),
                  ncol=3, frameon=False, fontsize=10.8, handletextpad=0.5, columnspacing=1.2)
    caption = ('Source: Federal Reserve FOMC statements; payroll release dates from BLS/ALFRED.\n'
               'Age flags were set after inspecting the panel: >=3 calendar months or >35 days.\n'
               'Flags are descriptive only and do not affect predictions or scores.\n'
               'Associations are descriptive; no causal interpretation.')
    figure.text(0.07, 0.025, '\n'.join(textwrap.fill(line, 91) for line in caption.split('\n')),
                ha='left', va='bottom', fontsize=10.7, linespacing=1.3)
    return figure


def _build_tables(panel):
    counts = build_group_counts(panel)
    expected = {('historical', 'all'): [21, 11, 64], ('historical', 'exclude_elb'): [19, 11, 42],
                ('evaluation', 'all'): [12, 11, 41], ('evaluation', 'exclude_elb'): [11, 11, 26]}
    for (population, group), support in expected.items():
        selected = counts.loc[counts['population'].eq(population) & counts['group'].eq(group)]
        _require(selected['n'].tolist() == support, 'Frozen meeting class counts differ.')
    predictions = predict_baselines(panel)
    metrics, confusion = evaluate_baselines(predictions, CLASSES)
    _require(predictions.groupby('method')['decision_date'].nunique().eq(64).all()
             and not predictions.duplicated(['method', 'decision_date']).any(),
             'Both methods must evaluate the same 64 unique meetings.')
    return {GROUP_COUNTS: counts, FEATURE_SUMMARY: summarize_features(panel),
            INFORMATION_AGE: summarize_information_age(panel, THRESHOLDS), PREDICTIONS: predictions,
            METRICS: metrics, CONFUSION: confusion}


def _csv_bytes(tables):
    _require(set(tables) == set(CSV_ROWS), 'Unexpected FOMC result table set.')
    for name, rows in CSV_ROWS.items():
        _require(len(tables[name]) == rows, 'Unexpected FOMC result row count: ' + name)
    return {name: tables[name].to_csv(index=False, float_format='%.17g', na_rep='', lineterminator='\n').encode('utf-8')
            for name in CSV_ROWS}


def _verify_csv_values(path, expected):
    """Require exact table structure and text, allowing numeric roundoff only."""
    name = path.relative_to(PROJECT_DIR).as_posix()
    try:
        with path.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.reader(stream, strict=True))
    except (csv.Error, UnicodeError) as error:
        raise ValueError('Invalid frozen FOMC CSV: ' + name) from error
    _require(len(rows) == len(expected) + 1 and rows[0] == expected.columns.tolist()
             and all(len(row) == len(expected.columns) for row in rows[1:]),
             'Frozen FOMC CSV structure differs: ' + name)
    for index, column in enumerate(expected.columns):
        actual = [row[index] for row in rows[1:]]
        values = expected[column]
        numeric = pd.api.types.is_numeric_dtype(values.dtype) and not pd.api.types.is_bool_dtype(values.dtype)
        if numeric:
            try:
                numbers = np.array([float(value) if value != '' else np.nan for value in actual])
            except (ValueError, OverflowError) as error:
                raise ValueError('Nonnumeric FOMC CSV value: ' + name + ' / ' + column) from error
            matches = np.allclose(numbers, values.to_numpy(dtype=float, na_value=np.nan),
                                  equal_nan=True, **CSV_TOLERANCES)
        else:
            matches = actual == [str(value) if pd.notna(value) else '' for value in values]
        _require(matches, 'Frozen FOMC CSV values differ: ' + name + ' / ' + column)


def _specification():
    return {'historical_meetings': 96, 'historical_start': '2015-01-28', 'historical_end': '2026-10-28',
            'evaluation_start': '2019-01-30', 'evaluation_meetings': 64, 'evaluation_non_elb_meetings': 48,
            'feature_units': FEATURES, 'class_order': list(CLASSES), 'majority_tie_priority': list(TIE_ORDER),
            'history_policy': 'All earlier meetings from 2015, including ELB and emergency decisions; strict statement-time ordering.',
            'group_policy': 'Generate one prediction set, then filter scores by the BEFORE-decision ELB flag.',
            'elb_before_range_percent': [0, 0.25], 'emergencies': ['2020-03-03', '2020-03-15'],
            'primary_metric': 'balanced_accuracy', 'auxiliary_metric': 'accuracy',
            'absent_true_class_recall': 'undefined; omit from balanced-accuracy mean, preserve matrix zero row',
            'confusion_orientation': 'actual rows, predicted columns; fixed Hike, Cut, Hold order',
            'age_flag_thresholds': THRESHOLDS, 'age_flag_comparisons': ['month age >= 3', 'release age > 35 days'],
            'thresholds_chosen_after_inspection': True, 'threshold_selection_note': THRESHOLD_NOTE,
            'threshold_effect_on_scores': 'none', 'descriptive_std_ddof': 1, 'quantile_method': 'linear',
            'csv_float_format': '%.17g',
            'csv_verification': {**CSV_TOLERANCES, 'structure': 'exact row/column order, headers and cell counts',
                                 'text_and_boolean_values': 'exact', 'numeric_missing_values': 'same positions'},
            'figure_dpi': 300, 'figure_size_inches': [8.5, 6.2],
            'font_family': 'DejaVu Sans', 'png_software_metadata': 'omitted',
            'png_verification': 'file existence only; creation hash is provenance',
            'interpretation': 'Statistical associations only; no causal interpretation.'}


def verify_existing_outputs(tables, provenance):
    """Recompute and verify existing tables without writing or loading plotting."""
    present = [(PROJECT_DIR/name).exists() or (PROJECT_DIR/name).is_symlink() for name in OUTPUTS]
    if not any(present):
        return False
    if not all(present):
        raise FileExistsError('Partial FOMC analysis outputs exist; no files will be regenerated or overwritten.')
    raw = (PROJECT_DIR/METADATA).read_bytes()
    metadata = json.loads(raw)
    _require(raw == _json_text(metadata).encode('utf-8'), 'FOMC metadata serialization changed.')
    expected = metadata.pop('content_sha256')
    _require(expected == hashlib.sha256(_json_text(metadata).encode()).hexdigest(), 'FOMC metadata hash changed.')
    _require(metadata['status'] == 'COMPLETE' and metadata['specification'] == _specification()
             and metadata['input_sha256'] == provenance['input_sha256']
             and metadata['script_sha256'] == provenance['script_sha256'], 'Frozen FOMC specification, input or code differs.')
    _require(set(tables) == set(CSV_ROWS), 'Unexpected FOMC result table set.')
    _require(set(metadata['output_sha256']) == set(CSV_ROWS) | {FIGURE}, 'Recorded FOMC output set differs.')
    for name, rows in CSV_ROWS.items():
        _require(len(tables[name]) == rows, 'Unexpected FOMC result row count: ' + name)
        _verify_csv_values(PROJECT_DIR/name, tables[name])
    _require((PROJECT_DIR/FIGURE).is_file(), 'The FOMC timeline image is missing.')
    _check_sources(provenance)
    if _environment() != metadata['environment']:
        print('Warning: runtime versions differ; saved tables were verified without redrawing the image.')
    return True


def save_outputs(tables, figure, provenance):
    """Create eight new files exclusively, with COMPLETE metadata written last."""
    _require(not any((PROJECT_DIR/name).exists() or (PROJECT_DIR/name).is_symlink() for name in OUTPUTS),
             'FOMC analysis outputs already exist; overwriting is forbidden.')
    _check_sources(provenance)
    payloads = _csv_bytes(tables)
    for name in OUTPUTS:
        (PROJECT_DIR/name).parent.mkdir(parents=True, exist_ok=True)
    for name, content in payloads.items():
        with (PROJECT_DIR/name).open('xb') as stream:
            stream.write(content)
    with (PROJECT_DIR/FIGURE).open('xb') as stream:
        figure.savefig(stream, format='png', dpi=300, metadata={'Software': None})
    _check_sources(provenance)
    metadata = {'schema_version': 1, 'status': 'COMPLETE', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                **provenance, 'specification': _specification(), 'row_counts': CSV_ROWS,
                'output_sha256': {name: _sha256(PROJECT_DIR/name) for name in tuple(CSV_ROWS)+(FIGURE,)},
                'threshold_selection_note': THRESHOLD_NOTE,
                'csv_hash_role': 'Generation provenance only; verification compares exact structure/text and numeric values within the recorded tolerance.',
                'image_hash_role': 'Creation provenance only; verification checks file existence, not image bytes.',
                'interpretation': 'Statistical associations only; no causal interpretation.'}
    metadata['content_sha256'] = hashlib.sha256(_json_text(metadata).encode()).hexdigest()
    with (PROJECT_DIR/METADATA).open('xb') as stream:
        stream.write(_json_text(metadata).encode('utf-8'))
    return metadata


def main():
    """Create a new FOMC analysis once, or verify the complete existing bundle."""
    panel, provenance = load_fomc_panel()
    tables = _build_tables(panel)
    if verify_existing_outputs(tables, provenance):
        print('Existing FOMC analysis verified; no files changed.')
        return
    with _plotting_context() as plt:
        figure = None
        try:
            figure = plot_policy_timeline(panel, tables[INFORMATION_AGE])
            save_outputs(tables, figure, provenance)
        finally:
            if figure is not None:
                plt.close(figure)
    _require(verify_existing_outputs(tables, provenance), 'Saved FOMC verification failed.')
    print('FOMC analysis completed: six CSVs, one timeline PNG and one metadata JSON.')
    print(tables[METRICS][['method', 'group', 'n', 'balanced_accuracy', 'accuracy']].to_string(index=False))
    print('Information-age thresholds were set after inspecting the panel; descriptive flags only.')


if __name__ == '__main__':
    main()
