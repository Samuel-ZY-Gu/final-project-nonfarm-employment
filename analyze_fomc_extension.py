"""Explore FOMC decision changes, chronological logit models and fixed Taylor rules."""

import csv
import hashlib
import io
import json
import os
import platform
import tempfile
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
# Preserved from the private specification lock, before any extension scores.
SETTINGS_LOCKED_AT_UTC = '2026-12-02T07:38:03.250625+00:00'
INPUTS = {
    'data/processed/fomc_information_panel.csv':
        'c2520d2e9f7da5168dd2374326289927247d6b26cf1e3a6baed69d6944512e91',
    'results/fomc_baseline_predictions.csv':
        '5623207d9de5a7f435bf80845b403f41c545373ff298947bbb041d4acdcb6d71',
}
CLASSES = ('Hike', 'Cut', 'Hold')
FEATURES = ('payroll_change_lag0', 'unrate_monthly_change', 'cpi_yoy',
            'claims_reference_change')
LOGIT_METHODS = ('logit_m1', 'logit_m2', 'logit_m1_noelb', 'logit_m2_noelb')
METHODS = ('expanding_majority', 'previous_decision', 'logit_m1', 'logit_m2',
           'taylor_r1', 'taylor_r2', 'logit_m1_noelb', 'logit_m2_noelb')
PREFIX = 'results/fomc_extension_'
TURNING = PREFIX + 'turning_points.csv'
AUDIT = PREFIX + 'training_audit.csv'
TAYLOR = PREFIX + 'taylor_rules.csv'
PREDICTIONS = PREFIX + 'predictions.csv'
COMPARISON = PREFIX + 'comparison.csv'
CONFUSION = PREFIX + 'confusion_matrices.csv'
MCNEMAR = PREFIX + 'mcnemar.csv'
CSV_ROWS = {TURNING: 15, AUDIT: 224, TAYLOR: 192, PREDICTIONS: 480,
            COMPARISON: 14, CONFUSION: 126, MCNEMAR: 12}
FIGURES = ('figures/fomc_extension_turning_points.png',
           'figures/fomc_extension_taylor_rules.png')
METADATA = 'results/fomc_extension.metadata.json'
OUTPUTS = tuple(CSV_ROWS) + FIGURES + (METADATA,)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def _environment():
    result = {'python': platform.python_version()}
    for package in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib'):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = 'NOT_INSTALLED'
    return result


def prepare_meeting_history(frame):
    """Validate the supplied panel, then shift decisions before any ELB filtering."""
    frame = frame.copy().reset_index(drop=True)
    flags = ('cutoff_inclusive', 'effective_lower_bound_flag', 'is_policy_evaluation')
    required = set(FEATURES) | set(flags) | {
        'decision_date', 'cutoff_datetime_et', 'target_decision', 'scheduled_or_emergency',
        'previous_target_lower', 'previous_target_upper', 'unrate_level',
        'payroll_observation_date', 'payroll_report_release_datetime_et',
        'payroll_report_age_days', 'payroll_age_cutoff_months'}
    _require(len(frame) == 96 and required.issubset(frame.columns),
             'The approved panel must contain 96 meetings and all required fields.')
    for name in flags:
        values = frame[name].astype(str)
        _require(values.isin(['True', 'False']).all(), 'Invalid Boolean field: ' + name)
        frame[name] = values.eq('True')
    for name in ('cutoff_datetime_et', 'payroll_report_release_datetime_et'):
        _require(frame[name].map(lambda x: isinstance(x, str) and
                                 datetime.fromisoformat(x).utcoffset() is not None).all(),
                 'Every release and statement timestamp must include its time zone.')
    statements = pd.to_datetime(frame['cutoff_datetime_et'], utc=True, errors='raise')
    releases = pd.to_datetime(frame['payroll_report_release_datetime_et'], utc=True, errors='raise')
    dates = pd.to_datetime(frame['decision_date'], format='%Y-%m-%d', errors='raise')
    observations = pd.to_datetime(frame['payroll_observation_date'], format='%Y-%m-%d', errors='raise')
    _require(statements.is_monotonic_increasing and not statements.duplicated().any()
             and dates.is_monotonic_increasing and not dates.duplicated().any()
             and statements.dt.tz_convert('America/New_York').dt.strftime('%Y-%m-%d')
             .eq(frame['decision_date']).all(), 'Meetings must be unique and chronological in ET.')
    _require((releases < statements).all() and not frame['cutoff_inclusive'].any(),
             'Information must be strictly before the statement.')
    numeric = list(FEATURES) + ['unrate_level', 'previous_target_lower', 'previous_target_upper',
                              'payroll_report_age_days', 'payroll_age_cutoff_months']
    for name in numeric:
        frame[name] = pd.to_numeric(frame[name], errors='raise')
    _require(np.isfinite(frame[numeric].to_numpy(dtype=float)).all(),
             'All required features must be finite; no rows may be silently dropped.')
    lower, upper = frame['previous_target_lower'], frame['previous_target_upper']
    _require((lower >= 0).all() and (upper >= lower).all()
             and frame['effective_lower_bound_flag'].eq(lower.eq(0) & upper.eq(.25)).all(),
             'ELB flags must describe the pre-statement 0-0.25% range.')
    age_months = (dates.dt.year - observations.dt.year) * 12 + dates.dt.month - observations.dt.month
    age_days = (statements - releases).dt.total_seconds() / 86400
    _require(observations.dt.day.eq(1).all() and (age_months >= 0).all()
             and frame['payroll_age_cutoff_months'].eq(age_months).all()
             and np.allclose(frame['payroll_report_age_days'], age_days, rtol=0, atol=1e-9),
             'Payroll information ages disagree with their supplied timestamps.')
    _require(frame['target_decision'].isin(CLASSES).all()
             and frame['scheduled_or_emergency'].isin(['Scheduled', 'Emergency']).all(),
             'Unknown decision or meeting type.')
    expected_eval = dates.between('2019-01-01', '2026-10-31')
    _require(frame['is_policy_evaluation'].eq(expected_eval).all()
             and int(expected_eval.sum()) == 64
             and int((expected_eval & ~frame['effective_lower_bound_flag']).sum()) == 48,
             'The fixed evaluation groups must contain 64 and 48 meetings.')
    frame['_statement_utc'] = statements
    frame['previous_decision'] = frame['target_decision'].shift()
    frame['previous_decision_date'] = frame['decision_date'].shift()
    return frame


def _validate_baselines(history, baseline):
    _require(len(baseline) == 128 and not baseline.duplicated(['method', 'decision_date']).any()
             and set(baseline['method']) == set(METHODS[:2]), 'Invalid frozen baseline keys.')
    lookup = history.set_index('decision_date')
    evaluation_dates = set(history.loc[history['is_policy_evaluation'], 'decision_date'])
    for method, group in baseline.groupby('method', sort=False):
        _require(set(group['decision_date']) == evaluation_dates, 'Baseline evaluation dates differ.')
        for row in group.to_dict('records'):
            current = lookup.loc[row['decision_date']]
            prior = history.loc[history['_statement_utc'] < current['_statement_utc']]
            counts = prior['target_decision'].value_counts()
            winners = [label for label in ('Hold', 'Cut', 'Hike')
                       if counts.get(label, 0) == counts.max()]
            expected = winners[0] if method == 'expanding_majority' else current['previous_decision']
            _require(row['actual_decision'] == current['target_decision']
                     and row['cutoff_datetime_et'] == current['cutoff_datetime_et']
                     and bool(row['effective_lower_bound_flag']) == current['effective_lower_bound_flag']
                     and row['scheduled_or_emergency'] == current['scheduled_or_emergency']
                     and row['previous_decision'] == current['previous_decision']
                     and row['previous_decision_date'] == current['previous_decision_date']
                     and row['n_history'] == len(prior)
                     and row['history_last_statement_datetime_et'] == prior.iloc[-1]['cutoff_datetime_et']
                     and row['predicted_decision'] == expected
                     and bool(row['correct']) == (expected == current['target_decision'])
                     and bool(row['majority_tie']) == (len(winners) > 1),
                     'Frozen baseline disagrees with the meeting history: ' + row['decision_date'])
            for label in CLASSES:
                _require(row['history_' + label.lower() + '_n'] == counts.get(label, 0),
                         'Baseline training class counts differ.')


def load_inputs():
    """Read only the two approved frozen inputs and capture their provenance."""
    hashes = {name: _sha256(PROJECT_DIR / name) for name in INPUTS}
    _require(hashes == INPUTS, 'An approved frozen input has changed.')
    history = prepare_meeting_history(pd.read_csv(PROJECT_DIR / next(iter(INPUTS)),
                                                float_precision='round_trip'))
    baseline = pd.read_csv(PROJECT_DIR / list(INPUTS)[1], float_precision='round_trip')
    _validate_baselines(history, baseline)
    provenance = {'input_sha256': hashes, 'script_sha256': _sha256(Path(__file__)),
                  'environment': _environment()}
    return history, baseline, provenance


def build_turning_points(history):
    """Describe class changes using the preceding three complete-sequence meetings."""
    rows = []
    for index, current in history.loc[history['is_policy_evaluation']].iterrows():
        if current['target_decision'] == current['previous_decision']:
            continue
        prior = history.iloc[index - 3:index]
        _require(len(prior) == 3, 'A turning point lacks three earlier meetings.')
        record = {'decision_date': current['decision_date'],
                  'cutoff_datetime_et': current['cutoff_datetime_et'],
                  'previous_decision_date': current['previous_decision_date'],
                  'from_decision': current['previous_decision'],
                  'to_decision': current['target_decision'],
                  'scheduled_or_emergency': current['scheduled_or_emergency'],
                  'effective_lower_bound_flag': bool(current['effective_lower_bound_flag']),
                  'previous_three_dates': '|'.join(prior['decision_date']),
                  'payroll_observation_date': current['payroll_observation_date'],
                  'payroll_age_cutoff_months': int(current['payroll_age_cutoff_months']),
                  'payroll_report_age_days': float(current['payroll_report_age_days'])}
        for feature in FEATURES:
            record[feature] = float(current[feature])
            record[feature + '_previous3_mean'] = float(prior[feature].mean())
            record[feature + '_difference'] = record[feature] - record[feature + '_previous3_mean']
        rows.append(record)
    return pd.DataFrame(rows)


def _taylor_action(rule_rate, midpoint, elb):
    gap = rule_rate - midpoint
    raw = 'Hike' if gap > .25 else 'Cut' if gap < -.25 else 'Hold'
    return raw, 'Hold' if elb and raw == 'Cut' else raw


def build_taylor_rules(history):
    """Keep raw illustrative rates separate from their gap-based decision labels."""
    rows = []
    for rstar, method in ((1., 'taylor_r1'), (2., 'taylor_r2')):
        for current in history.to_dict('records'):
            pi, unemployment = current['cpi_yoy'], current['unrate_level']
            rate = rstar + pi + .5 * (pi - 2.) + .5 * 2. * (4. - unemployment)
            midpoint = (current['previous_target_lower'] + current['previous_target_upper']) / 2
            raw, predicted = _taylor_action(rate, midpoint, current['effective_lower_bound_flag'])
            rows.append({'decision_date': current['decision_date'], 'method': method,
                         'cutoff_datetime_et': current['cutoff_datetime_et'],
                         'is_policy_evaluation': bool(current['is_policy_evaluation']),
                         'effective_lower_bound_flag': bool(current['effective_lower_bound_flag']),
                         'scheduled_or_emergency': current['scheduled_or_emergency'],
                         'actual_decision': current['target_decision'], 'r_star': rstar,
                         'u_star': 4., 'inflation_target': 2., 'cpi_yoy': pi,
                         'unrate_level': unemployment, 'rule_rate': rate,
                         'pre_target_lower': current['previous_target_lower'],
                         'pre_target_upper': current['previous_target_upper'],
                         'pre_target_midpoint': midpoint, 'rate_gap': rate - midpoint,
                         'raw_decision': raw, 'predicted_decision': predicted,
                         'elb_override': raw != predicted})
    return pd.DataFrame(rows)


def select_training_rows(history, current, *, noelb):
    """Use strictly earlier meetings with a known full-sequence predecessor."""
    eligible = ((history['_statement_utc'] < current['_statement_utc'])
                & history['previous_decision'].notna())
    if noelb:
        eligible &= ~history['effective_lower_bound_flag']
    training = history.loc[eligible].copy()
    _require(len(training) > 0 and training['target_decision'].nunique() >= 2,
             'At least two observed training classes are required; no origin may be skipped.')
    return training


def _design_matrices(training, current, *, use_previous):
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    x = scaler.fit_transform(training[list(FEATURES)].to_numpy(dtype=float))
    test_x = scaler.transform(current[list(FEATURES)].to_numpy(dtype=float).reshape(1, -1))
    if use_previous:
        _require(training['previous_decision'].isin(CLASSES).all()
                 and current['previous_decision'] in CLASSES, 'A previous decision is missing.')
        # The three theoretical categories are fixed, never learned from future meetings.
        dummies = np.column_stack([training['previous_decision'].eq(label) for label in CLASSES])
        current_dummies = np.array([[current['previous_decision'] == label for label in CLASSES]])
        x = np.column_stack((x, dummies.astype(float)))
        test_x = np.column_stack((test_x, current_dummies.astype(float)))
    return x, test_x, scaler


def _fit_one_logit(training, current, *, use_previous):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    x, test_x, scaler = _design_matrices(training, current, use_previous=use_previous)
    estimator = LogisticRegression(penalty='l2', C=1., class_weight='balanced',
                                   solver='lbfgs', multi_class='multinomial',
                                   fit_intercept=True, max_iter=5000, tol=1e-8, warm_start=False)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=FutureWarning,
                                message="^'multi_class' was deprecated in version 1.5 and will be removed in 1.7\\.",
                                module=r'^sklearn\.linear_model\._logistic$')
        warnings.simplefilter('error', ConvergenceWarning)
        estimator.fit(x, training['target_decision'].to_numpy())
    _require(int(estimator.n_iter_.max()) < estimator.max_iter, 'The logit fit did not converge.')
    probability = dict(zip(estimator.classes_, estimator.predict_proba(test_x)[0]))
    predicted = str(estimator.predict(test_x)[0])
    _require(predicted in probability and np.isfinite(list(probability.values())).all()
             and np.isclose(sum(probability.values()), 1., rtol=0, atol=1e-12),
             'Invalid fitted probabilities.')
    record = {'predicted_decision': predicted}
    for label in CLASSES:
        record['probability_' + label.lower()] = float(probability.get(label, 0.))
    audit = {'n_training': len(training), 'training_class_n': len(estimator.classes_),
             'training_classes': '|'.join(label for label in CLASSES if label in probability),
             'absent_training_classes': '|'.join(label for label in CLASSES if label not in probability),
             'fitted_class_order': '|'.join(estimator.classes_),
             'training_first_date': training.iloc[0]['decision_date'],
             'training_last_date': training.iloc[-1]['decision_date'],
             'training_first_cutoff_et': training.iloc[0]['cutoff_datetime_et'],
             'training_last_cutoff_et': training.iloc[-1]['cutoff_datetime_et'],
             'n_features': x.shape[1], 'iterations': int(estimator.n_iter_.max()), 'converged': True}
    for label in CLASSES:
        audit['training_' + label.lower() + '_n'] = int(training['target_decision'].eq(label).sum())
    for index, feature in enumerate(FEATURES):
        audit[feature + '_training_mean'] = float(scaler.mean_[index])
        audit[feature + '_training_scale'] = float(scaler.scale_[index])
    return record, audit


def _prediction_record(current, method, predicted):
    return {'decision_date': current['decision_date'], 'method': method,
            'cutoff_datetime_et': current['cutoff_datetime_et'],
            'effective_lower_bound_flag': bool(current['effective_lower_bound_flag']),
            'scheduled_or_emergency': current['scheduled_or_emergency'],
            'previous_decision': current['previous_decision'],
            'actual_decision': current['target_decision'], 'predicted_decision': predicted,
            'correct': predicted == current['target_decision'], 'n_training': 0,
            'training_classes': '', 'probability_hike': np.nan,
            'probability_cut': np.nan, 'probability_hold': np.nan}


def run_logit_backtest(history):
    """Fit 224 chronological models; never use the current meeting's decision."""
    predictions, audits = [], []
    for method in LOGIT_METHODS:
        noelb, use_previous = method.endswith('_noelb'), method.startswith('logit_m2')
        origins = history.loc[history['is_policy_evaluation'] &
                              (~history['effective_lower_bound_flag'] if noelb else True)]
        for _, current in origins.iterrows():
            training = select_training_rows(history, current, noelb=noelb)
            fitted, audit = _fit_one_logit(training, current, use_previous=use_previous)
            record = _prediction_record(current, method, fitted['predicted_decision'])
            record.update(fitted)
            record.update(n_training=len(training), training_classes=audit['training_classes'])
            predictions.append(record)
            audits.append({'decision_date': current['decision_date'], 'method': method,
                           'cutoff_datetime_et': current['cutoff_datetime_et'],
                           'training_scope': 'exclude_elb' if noelb else 'all', **audit})
    return pd.DataFrame(predictions), pd.DataFrame(audits)


def combine_predictions(history, baseline, logit, rules):
    """Import the two frozen baselines unchanged and add four logits and two rules."""
    lookup = history.set_index('decision_date', drop=False)
    records = []
    for row in baseline.to_dict('records'):
        current = lookup.loc[row['decision_date']]
        record = _prediction_record(current, row['method'], row['predicted_decision'])
        record['n_training'] = int(row['n_history'])
        record['training_classes'] = '|'.join(label for label in CLASSES
                                              if row['history_' + label.lower() + '_n'] > 0)
        records.append(record)
    for row in rules.loc[rules['is_policy_evaluation']].to_dict('records'):
        records.append(_prediction_record(lookup.loc[row['decision_date']], row['method'],
                                          row['predicted_decision']))
    combined = pd.concat([pd.DataFrame(records), logit], ignore_index=True)
    combined['_order'] = combined['method'].map(dict(zip(METHODS, range(len(METHODS)))))
    return combined.sort_values(['_order', 'decision_date']).drop(columns='_order').reset_index(drop=True)


def _score_one(actual, predicted):
    matrix = np.zeros((3, 3), dtype=int)
    for truth, guess in zip(actual, predicted):
        _require(truth in CLASSES and guess in CLASSES, 'An unknown class cannot be scored.')
        matrix[CLASSES.index(truth), CLASSES.index(guess)] += 1
    support = matrix.sum(axis=1)
    _require(int(support.sum()) > 0, 'An empty evaluation group cannot be scored.')
    recall = np.divide(np.diag(matrix), support, out=np.full(3, np.nan), where=support > 0)
    score = {'n': int(support.sum()), 'balanced_accuracy': float(np.nanmean(recall)),
             'accuracy': float(np.trace(matrix) / support.sum())}
    for index, label in enumerate(CLASSES):
        score[label.lower() + '_n'] = int(support[index])
        score[label.lower() + '_recall'] = float(recall[index])
    return score, matrix


def _evaluation_groups(method, frame):
    if not method.endswith('_noelb'):
        yield 'all', frame
    yield 'exclude_elb', frame.loc[~frame['effective_lower_bound_flag']]


def evaluate_predictions(predictions):
    """Score shared predictions; absent true classes are excluded from mean recall."""
    scores, cells = [], []
    for method in METHODS:
        for group_name, group in _evaluation_groups(method, predictions.loc[predictions['method'].eq(method)]):
            score, matrix = _score_one(group['actual_decision'], group['predicted_decision'])
            scores.append({'method': method, 'group': group_name, **score,
                           'emergency_n': int(group['scheduled_or_emergency'].eq('Emergency').sum()),
                           'primary_metric': 'balanced_accuracy', 'auxiliary_metric': 'accuracy'})
            for i, actual in enumerate(CLASSES):
                for j, predicted in enumerate(CLASSES):
                    cells.append({'method': method, 'group': group_name, 'actual': actual,
                                  'predicted': predicted, 'count': int(matrix[i, j])})
    return pd.DataFrame(scores), pd.DataFrame(cells)


def _mcnemar_pvalue(b, c):
    from scipy.stats import binomtest
    return 1. if b + c == 0 else float(binomtest(b, b + c, p=.5, alternative='two-sided').pvalue)


def _holm_adjust(pvalues):
    values = np.asarray(pvalues, dtype=float)
    _require(np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all(), 'Invalid p values.')
    order = np.argsort(values, kind='stable')
    adjusted = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    result = np.empty(len(values))
    result[order] = adjusted
    return result


def run_paired_tests(predictions):
    """Compare correctness against continuation, correcting one family of 12 tests."""
    reference = predictions.loc[predictions['method'].eq('previous_decision')].set_index('decision_date')
    records = []
    for method in METHODS:
        if method == 'previous_decision':
            continue
        method_rows = predictions.loc[predictions['method'].eq(method)]
        for group_name, group in _evaluation_groups(method, method_rows):
            aligned = reference.loc[group['decision_date']]
            _require(aligned['actual_decision'].tolist() == group['actual_decision'].tolist()
                     and aligned['cutoff_datetime_et'].tolist() == group['cutoff_datetime_et'].tolist(),
                     'Paired tests must use identical meetings and truths.')
            model_ok = group['actual_decision'].eq(group['predicted_decision']).to_numpy()
            reference_ok = aligned['actual_decision'].eq(aligned['predicted_decision']).to_numpy()
            a, b = int((model_ok & reference_ok).sum()), int((model_ok & ~reference_ok).sum())
            c, d = int((~model_ok & reference_ok).sum()), int((~model_ok & ~reference_ok).sum())
            records.append({'method': method, 'reference': 'previous_decision', 'group': group_name,
                            'n': len(group), 'both_correct_a': a, 'model_only_correct_b': b,
                            'reference_only_correct_c': c, 'both_wrong_d': d,
                            'discordant_n': b + c, 'accuracy_difference': (b - c) / len(group),
                            'p_raw': _mcnemar_pvalue(b, c)})
    result = pd.DataFrame(records)
    result['p_holm'] = _holm_adjust(result['p_raw'])
    result['reject_raw_0_05'] = result['p_raw'] <= .05
    result['reject_holm_0_05'] = result['p_holm'] <= .05
    return result


def _specification():
    return {
        'status': 'Retrospective exploratory extension, not preregistered.',
        'timing_note': ('Settings were chosen after seeing baseline results and a score-free '
                        'fitting preflight, before formal extension evaluation. No settings '
                        'are selected using extension accuracy or significance.'),
        'features': dict(zip(FEATURES, ('thousands of persons', 'percentage points per month',
                                      'percent', 'persons'))),
        'training': {'cutoff': 'strictly earlier statement timestamps; expanding history from 2015',
                     'first_row': 'excluded from M1 and M2 because its predecessor is unknown',
                     'previous_decision': 'shift on all 96 meetings before any filtering',
                     'noelb': 'filter both training and evaluation by the pre-statement ELB flag',
                     'scaling': 'training-only StandardScaler on four continuous features; ddof=0',
                     'dummies': list(CLASSES), 'dummy_scaling': 'none; all three retained',
                     'missing_class': 'cannot be predicted; probability zero; actual remains scored',
                     'missing_features_or_failed_fit': 'error, never silently skip'},
        'logit': {'solver': 'lbfgs', 'penalty': 'l2', 'C': 1., 'class_weight': 'balanced',
                  'multi_class': 'multinomial', 'fit_intercept': True,
                  'tol': 1e-8, 'max_iter': 5000, 'warm_start': False,
                  'probability_ties': 'sklearn predict order, not reordered probability argmax'},
        'warning_policy': ('Only sklearn.linear_model._logistic FutureWarning for multi_class '
                           'deprecation in 1.6.1 is suppressed. Explicit multinomial preserves '
                           'multinomial two-class fitting. Other warnings remain visible; '
                           'ConvergenceWarning aborts generation.'),
        'turning_points': 'evaluation-period actual class changes, including pauses; prior three full meetings',
        'taylor': {'formula': 'r_star + pi + 0.5*(pi-2) + 0.5*2*(4-u)',
                   'r_star_main': 1., 'r_star_sensitivity': 2., 'u_star': 4.,
                   'inflation_target': 2., 'action_gap_threshold_pp': .25,
                   'threshold_equality': 'Hold', 'elb_action': 'raw Cut becomes Hold',
                   'raw_rate': 'not floored or bounded',
                   'limitations': ('CPI proxies for the PCE objective. The gap-to-action mapping '
                                   'omits interest-rate smoothing and may repeatedly predict Hike '
                                   'or Cut while a gap persists. Parameters are illustrative.')},
        'evaluation': {'primary': 'balanced accuracy: mean recall over present true classes only',
                       'auxiliary': 'ordinary unweighted accuracy',
                       'classes_and_matrix_order': list(CLASSES),
                       'groups': {'all': 64, 'exclude_elb': 48},
                       'emergencies': 'both March 2020 cuts retained in both groups',
                       'baselines': 'imported unchanged; majority ties prefer Hold, then Cut, then Hike'},
        'paired_tests': {'reference': 'previous_decision', 'family_size': 12, 'alpha': .05,
                         'test': 'scipy.stats.binomtest(b, b+c, p=0.5, alternative=two-sided)',
                         'zero_discordant': 'p=1', 'adjustment': 'Holm across all 12 tests together',
                         'cells': {'a': 'both correct', 'b': 'model correct, reference wrong',
                                   'c': 'model wrong, reference correct', 'd': 'both wrong'},
                         'limitations': ('Tests compare ordinary correctness, not balanced accuracy. '
                                         'Small samples limit power; serial dependence may violate '
                                         'the conditional binomial assumptions. Nonsignificance '
                                         'does not establish equivalence.')},
        'interpretation': 'Statistical associations and descriptive comparisons only; no causal claims.',
        'verification': {'fitted_artifacts': 'strict generation SHA256 for predictions and training audit',
                         'derived_csv': 'exact structure/text/Boolean; numeric rtol=1e-12, atol=1e-12',
                         'metadata': 'canonical bytes and payload SHA256',
                         'png': 'existence only; generation hashes are provenance, not verification gates',
                         'runtime': 'version differences warn; no sklearn or matplotlib import or refit',
                         'writes': 'exclusive creation only; no overwrite or partial-bundle repair'},
        'figures': {'dpi': 300, 'font': 'bundled DejaVu Sans', 'software_metadata': 'omitted',
                    'payroll_detail_ylim': [-500, 700], 'units': 'thousands of persons'},
    }


def _check_sources(provenance):
    _require({name: _sha256(PROJECT_DIR / name) for name in INPUTS} == provenance['input_sha256']
             and _sha256(Path(__file__)) == provenance['script_sha256'],
             'An input or the script changed during execution.')


def _csv_bytes(frame):
    return frame.to_csv(index=False, float_format='%.17g', lineterminator='\n').encode('utf-8')


def _verify_csv_values(name, expected):
    with (PROJECT_DIR / name).open(encoding='utf-8', newline='') as handle:
        actual_rows = list(csv.reader(handle, strict=True))
    expected_rows = list(csv.reader(io.StringIO(_csv_bytes(expected).decode('utf-8')), strict=True))
    _require(len(actual_rows) == len(expected_rows) and actual_rows[0] == expected_rows[0]
             and all(len(row) == len(expected.columns) for row in actual_rows),
             'Frozen CSV structure differs: ' + name)
    for index, column in enumerate(expected.columns):
        observed = [row[index] for row in actual_rows[1:]]
        desired = [row[index] for row in expected_rows[1:]]
        if pd.api.types.is_numeric_dtype(expected[column]) and not pd.api.types.is_bool_dtype(expected[column]):
            numbers = np.array([float(cell) if cell else np.nan for cell in observed])
            wanted = np.array([float(cell) if cell else np.nan for cell in desired])
            _require(np.allclose(numbers, wanted, rtol=1e-12, atol=1e-12, equal_nan=True),
                     'Frozen CSV numerical values differ: ' + name + ' / ' + column)
        else:
            _require(observed == desired, 'Frozen CSV text differs: ' + name + ' / ' + column)


def _expected_audit(history, audit):
    """Recheck training membership and scaler statistics without importing sklearn."""
    expected_keys = {(method, row['decision_date']) for method in LOGIT_METHODS
                     for row in history.loc[history['is_policy_evaluation']].to_dict('records')
                     if not method.endswith('_noelb') or not row['effective_lower_bound_flag']}
    _require(len(audit) == 224 and not audit.duplicated(['method', 'decision_date']).any()
             and set(zip(audit['method'], audit['decision_date'])) == expected_keys,
             'The fitted training audit has invalid keys.')
    lookup = history.set_index('decision_date', drop=False)
    expected = []
    for row in audit.to_dict('records'):
        current, method = lookup.loc[row['decision_date']], row['method']
        train = select_training_rows(history, current, noelb=method.endswith('_noelb'))
        classes = [label for label in CLASSES if train['target_decision'].eq(label).any()]
        _require(isinstance(row['converged'], bool) and row['converged']
                 and float(row['iterations']).is_integer() and 0 < row['iterations'] < 5000,
                 'A stored logit fit failed convergence checks.')
        item = {'decision_date': current['decision_date'], 'method': method,
                'cutoff_datetime_et': current['cutoff_datetime_et'],
                'training_scope': 'exclude_elb' if method.endswith('_noelb') else 'all',
                'n_training': len(train), 'training_class_n': len(classes),
                'training_classes': '|'.join(classes),
                'absent_training_classes': '|'.join(label for label in CLASSES if label not in classes),
                'fitted_class_order': '|'.join(sorted(classes)),
                'training_first_date': train.iloc[0]['decision_date'],
                'training_last_date': train.iloc[-1]['decision_date'],
                'training_first_cutoff_et': train.iloc[0]['cutoff_datetime_et'],
                'training_last_cutoff_et': train.iloc[-1]['cutoff_datetime_et'],
                'n_features': 7 if method.startswith('logit_m2') else 4,
                'iterations': int(row['iterations']), 'converged': True}
        for label in CLASSES:
            item['training_' + label.lower() + '_n'] = int(train['target_decision'].eq(label).sum())
        means = train[list(FEATURES)].to_numpy(dtype=float).mean(axis=0)
        scales = train[list(FEATURES)].to_numpy(dtype=float).std(axis=0, ddof=0)
        for index, feature in enumerate(FEATURES):
            item[feature + '_training_mean'] = float(means[index])
            item[feature + '_training_scale'] = float(scales[index]) if scales[index] else 1.
        expected.append(item)
    return pd.DataFrame(expected, columns=audit.columns)


def _expected_logit(history, predictions, audit):
    fitted = predictions.loc[predictions['method'].isin(LOGIT_METHODS)]
    _require(len(fitted) == 224 and not fitted.duplicated(['method', 'decision_date']).any(),
             'Invalid fitted prediction keys.')
    lookup = history.set_index('decision_date', drop=False)
    training = audit.set_index(['method', 'decision_date'])
    records = []
    for row in fitted.to_dict('records'):
        current = lookup.loc[row['decision_date']]
        fit = training.loc[(row['method'], row['decision_date'])]
        classes = fit['training_classes'].split('|')
        probabilities = [row['probability_' + label.lower()] for label in CLASSES]
        _require(row['predicted_decision'] in classes and np.isfinite(probabilities).all()
                 and all(0 <= p <= 1 for p in probabilities)
                 and np.isclose(sum(probabilities), 1., rtol=0, atol=1e-12),
                 'Invalid frozen fitted probabilities or class.')
        item = _prediction_record(current, row['method'], row['predicted_decision'])
        item.update(n_training=int(fit['n_training']), training_classes=fit['training_classes'])
        for label, probability in zip(CLASSES, probabilities):
            _require(label in classes or probability == 0., 'An unseen class has nonzero probability.')
            item['probability_' + label.lower()] = float(probability)
        records.append(item)
    return pd.DataFrame(records)


def _build_tables(history, baseline, logit, audit):
    rules = build_taylor_rules(history)
    predictions = combine_predictions(history, baseline, logit, rules)
    comparison, confusion = evaluate_predictions(predictions)
    tables = {TURNING: build_turning_points(history), AUDIT: audit, TAYLOR: rules,
              PREDICTIONS: predictions, COMPARISON: comparison, CONFUSION: confusion,
              MCNEMAR: run_paired_tests(predictions)}
    _require(all(len(tables[name]) == count for name, count in CSV_ROWS.items()),
             'An extension output has an unexpected row count.')
    _require(not predictions.duplicated(['method', 'decision_date']).any(), 'Duplicate predictions.')
    for row in comparison.to_dict('records'):
        _require((row['hike_n'], row['cut_n'], row['hold_n']) ==
                 ((12, 11, 41) if row['group'] == 'all' else (11, 11, 26))
                 and row['emergency_n'] == 2, 'Evaluation supports or emergency counts differ.')
    return tables


def _output_mode():
    present = [os.path.lexists(PROJECT_DIR / name) for name in OUTPUTS]
    _require(not any(present) or all(present),
             'A partial extension bundle exists; no file will be overwritten or repaired.')
    if all(present):
        _require(all((PROJECT_DIR / name).is_file() and not (PROJECT_DIR / name).is_symlink()
                     for name in OUTPUTS), 'Every frozen output must be a regular file.')
    return 'verify' if all(present) else 'generate'


def verify_existing_outputs(history, baseline, provenance):
    """Verify stored fitted artifacts and derived results without refitting or drawing."""
    raw = (PROJECT_DIR / METADATA).read_bytes()
    metadata = json.loads(raw)
    _require(raw == _json_bytes(metadata), 'Frozen metadata must retain its canonical bytes.')
    payload = {key: value for key, value in metadata.items() if key != 'metadata_payload_sha256'}
    _require(hashlib.sha256(_json_bytes(payload)).hexdigest() == metadata['metadata_payload_sha256'],
             'The frozen metadata payload hash differs.')
    _require(metadata['status'] == 'COMPLETE' and metadata['input_sha256'] == provenance['input_sha256']
             and metadata['script_sha256'] == provenance['script_sha256']
             and metadata['specification'] == _specification()
             and set(metadata['outputs']) == set(OUTPUTS) - {METADATA},
             'Frozen provenance or specification differs.')
    lock = datetime.fromisoformat(metadata['settings_locked_at_utc'])
    start = datetime.fromisoformat(metadata['generation_started_at_utc'])
    end = datetime.fromisoformat(metadata['completed_at_utc'])
    _require(metadata['settings_locked_at_utc'] == SETTINGS_LOCKED_AT_UTC
             and all(value.utcoffset() is not None for value in (lock, start, end))
             and lock <= start <= end,
             'Frozen generation timestamps are invalid.')
    for name in (PREDICTIONS, AUDIT):
        _require(_sha256(PROJECT_DIR / name) == metadata['outputs'][name]['sha256'],
                 'A frozen fitted artifact differs: ' + name)
    predictions = pd.read_csv(PROJECT_DIR / PREDICTIONS, float_precision='round_trip')
    audit = pd.read_csv(PROJECT_DIR / AUDIT, float_precision='round_trip')
    expected_audit = _expected_audit(history, audit)
    logit = _expected_logit(history, predictions, expected_audit)
    tables = _build_tables(history, baseline, logit, expected_audit)
    for name, table in tables.items():
        _require(metadata['outputs'][name]['rows'] == len(table), 'A recorded output row count differs.')
        _verify_csv_values(name, table)
    _check_sources(provenance)
    if metadata['environment'] != provenance['environment']:
        print('Warning: runtime versions differ from generation; verifying frozen results without refitting.')
    print('Verified existing FOMC extension outputs; no files written.')
    return tables


def save_outputs(tables, figures, provenance, started_at):
    """Create a new bundle exclusively, writing COMPLETE metadata last."""
    _require(_output_mode() == 'generate', 'Extension outputs already exist.')
    payloads = {name: _csv_bytes(table) for name, table in tables.items()}
    payloads.update(figures)
    _require(set(payloads) == set(OUTPUTS) - {METADATA}, 'An output is missing before publication.')
    _check_sources(provenance)
    metadata = {'status': 'COMPLETE', 'schema_version': 1, 'script': Path(__file__).name,
                'settings_locked_at_utc': SETTINGS_LOCKED_AT_UTC,
                'generation_started_at_utc': started_at,
                'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                **provenance, 'specification': _specification(),
                'outputs': {name: {'sha256': hashlib.sha256(content).hexdigest(),
                                   'rows': len(tables[name]) if name in tables else None,
                                   'verification': 'existence_only' if name in FIGURES else
                                   'generation_sha256_and_numeric' if name in (AUDIT, PREDICTIONS)
                                   else 'numeric_tolerance; SHA256 is a generation record'}
                            for name, content in payloads.items()}}
    metadata['metadata_payload_sha256'] = hashlib.sha256(_json_bytes(metadata)).hexdigest()
    for name, content in payloads.items():
        path = PROJECT_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write(content)
    _check_sources(provenance)
    with (PROJECT_DIR / METADATA).open('xb') as handle:
        handle.write(_json_bytes(metadata))
    print('Generated FOMC extension outputs. Generation started at UTC:', started_at)
    for name, table in tables.items():
        print(name + ':', len(table), 'rows')


@contextmanager
def _plotting_context():
    """Keep plotting imports and their cache outside read-only verification."""
    previous = os.environ.get('MPLCONFIGDIR')
    with tempfile.TemporaryDirectory(prefix='fomc-extension-mpl-') as directory:
        os.environ['MPLCONFIGDIR'] = directory
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import matplotlib.dates as mdates
            from matplotlib.ticker import FuncFormatter
            with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9,
                                 'axes.titlesize': 10, 'axes.labelsize': 9,
                                 'axes.spines.top': False, 'axes.spines.right': False,
                                 'legend.fontsize': 8, 'savefig.facecolor': 'white'}):
                yield plt, mdates, FuncFormatter
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR', None)
            else:
                os.environ['MPLCONFIGDIR'] = previous


def _png_bytes(figure, plt):
    buffer = io.BytesIO()
    try:
        figure.savefig(buffer, format='png', dpi=300, metadata={'Software': None})
        return buffer.getvalue()
    finally:
        plt.close(figure)


def plot_turning_points(history, turns):
    """Show decision-class changes with the indicators available before each meeting."""
    with _plotting_context() as (plt, mdates, formatter):
        frame = history.loc[history['is_policy_evaluation']].copy()
        dates = pd.to_datetime(frame['decision_date'])
        turn_dates = pd.to_datetime(turns['decision_date'])
        encoding = {'Cut': -1, 'Hold': 0, 'Hike': 1}
        decision = frame['target_decision'].map(encoding)
        figure, axes = plt.subplots(4, 1, figsize=(8.6, 8.2), sharex=True,
                                    gridspec_kw={'height_ratios': [1., 1., 1., 1.15]})
        figure.subplots_adjust(left=.12, right=.97, bottom=.14, top=.91, hspace=.19)
        figure.suptitle('FOMC decision changes and information available before meetings', fontsize=12, y=.97)
        axes[0].plot(dates, decision, color='#8B98A4', linewidth=.8, marker='o', markersize=3,
                     label='Actual decision')
        axes[0].scatter(turn_dates, turns['to_decision'].map(encoding), facecolors='none',
                        edgecolors='#C26519', s=65, linewidths=1.3, zorder=4,
                        label='Class change (15)')
        emergency = frame['scheduled_or_emergency'].eq('Emergency')
        axes[0].scatter(dates.loc[emergency], decision.loc[emergency], color='#20262C',
                        marker='x', s=28, zorder=5, label='Emergency meeting')
        axes[0].set_yticks([-1, 0, 1], ['Cut', 'Hold', 'Hike'])
        axes[0].set_ylim(-1.5, 1.7)
        axes[0].legend(loc='upper right', ncol=3, frameon=False, bbox_to_anchor=(1., 1.23))
        axes[0].set_ylabel('Decision')
        axes[1].plot(dates, frame['cpi_yoy'], color='#C26519', marker='o', markersize=2.5)
        axes[1].axhline(2, color='#909090', linestyle=':', linewidth=.9)
        axes[1].set_ylabel('CPI inflation\n(year over year, %)')
        for axis in axes[2:]:
            axis.plot(dates, frame['payroll_change_lag0'], color='#245A81',
                      marker='o', markersize=2.5, linewidth=1.)
            axis.axhline(0, color='#909090', linewidth=.7)
            axis.set_ylabel('Payroll change\n(thousands)')
        axes[2].text(.01, .9, 'Full range', transform=axes[2].transAxes, fontsize=8)
        axes[3].set_ylim(-500, 700)
        axes[3].text(.01, .9, 'Detail: -500 to +700', transform=axes[3].transAxes, fontsize=8)
        values = frame['payroll_change_lag0']
        outside = ~values.between(-500, 700)
        axes[3].scatter(dates.loc[outside], np.clip(values.loc[outside], -480, 680),
                        marker='D', s=18, color='#C26519', zorder=4, label='Outside detail range')
        axes[3].legend(loc='upper right', frameon=False)
        for axis in axes:
            for date in turn_dates:
                axis.axvline(date, color='#C26519', linewidth=.6, alpha=.19, zorder=0)
            axis.grid(axis='y', alpha=.18)
            axis.tick_params(axis='x', length=3)
        for axis in axes[1:]:
            axis.yaxis.set_major_formatter(formatter(lambda value, _: format(value, ',g')))
        axes[-1].set_xticks(pd.to_datetime([str(year) + '-01-01' for year in range(2019, 2028, 2)]))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        axes[-1].set_xlim(pd.Timestamp('2018-11-01'), pd.Timestamp('2027-03-01'))
        figure.text(.12, .094, 'Source: Federal Reserve FOMC statements; BLS/ALFRED payroll and CPI vintages.', fontsize=8)
        figure.text(.12, .071, 'Meeting-date observations, 2019-01 to 2026-10. Indicators use strictly pre-statement information.', fontsize=8)
        figure.text(.12, .048, 'Changes include pauses, not only direction reversals. The detail panel limits display only; data are unchanged.', fontsize=8)
        figure.text(.12, .025, 'Descriptive associations only; no causal interpretation.', fontsize=8)
        return _png_bytes(figure, plt)


def plot_taylor_rules(rules):
    """Compare raw illustrative rules with the observed pre-statement midpoint."""
    with _plotting_context() as (plt, mdates, formatter):
        main = rules.loc[rules['method'].eq('taylor_r1')]
        sensitivity = rules.loc[rules['method'].eq('taylor_r2')]
        dates = pd.to_datetime(main['decision_date'])
        figure, axis = plt.subplots(figsize=(8.6, 6.3))
        figure.subplots_adjust(left=.1, right=.97, bottom=.26, top=.88)
        figure.suptitle('Illustrative Taylor rules and the pre-meeting policy rate', fontsize=13, y=.97)
        axis.plot(dates, main['rule_rate'], color='#C26519', label='Rule: r* = 1% (main)', linewidth=1.6)
        axis.plot(dates, sensitivity['rule_rate'], color='#C26519', linestyle='--',
                  label='Rule: r* = 2% (sensitivity)', linewidth=1.2)
        axis.fill_between(dates, main['pre_target_lower'].to_numpy(), main['pre_target_upper'].to_numpy(),
                          color='#245A81', alpha=.18)
        axis.plot(dates, main['pre_target_midpoint'], color='#245A81', marker='o', markersize=2.5,
                  label='Pre-statement target midpoint', linewidth=1.5)
        axis.axhline(0, color='#909090', linewidth=.8)
        axis.set_ylabel('Annual rate (%)')
        axis.grid(axis='y', alpha=.2)
        axis.yaxis.set_major_formatter(formatter(lambda value, _: format(value, ',g')))
        axis.set_xticks(pd.to_datetime([str(year) + '-01-01' for year in range(2015, 2028, 2)]))
        axis.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        axis.set_xlim(pd.Timestamp('2014-11-01'), pd.Timestamp('2027-03-01'))
        axis.legend(loc='upper left', frameon=False)
        captions = [
            'Source: Federal Reserve FOMC statements; BLS/ALFRED CPI and unemployment vintages.',
            'Meeting-date observations, 2015-01 to 2026-10; shaded band is the pre-statement target range.',
            'CPI proxies for the PCE objective; u* = 4%, inflation target = 2%. Raw rule rates are not floored.',
            'Gap-based decision labels omit interest-rate smoothing and can repeatedly recommend the same action.',
            'At the lower bound, a Cut label becomes Hold. Illustrative descriptive comparison; no causal claims.',
        ]
        for index, caption in enumerate(captions):
            figure.text(.1, .19 - index * .033, caption, fontsize=8)
        return _png_bytes(figure, plt)


def _render_figures(history, turns, rules):
    return {FIGURES[0]: plot_turning_points(history, turns), FIGURES[1]: plot_taylor_rules(rules)}


def main():
    mode = _output_mode()
    history, baseline, provenance = load_inputs()
    if mode == 'verify':
        return verify_existing_outputs(history, baseline, provenance)
    _require(provenance['environment']['scikit-learn'] == '1.6.1',
             'New generation requires the fixed scikit-learn 1.6.1 multinomial implementation.')
    started_at = datetime.now(timezone.utc).isoformat()
    logit, audit = run_logit_backtest(history)
    tables = _build_tables(history, baseline, logit, audit)
    figures = _render_figures(history, tables[TURNING], tables[TAYLOR])
    save_outputs(tables, figures, provenance, started_at)
    return tables


if __name__ == '__main__':
    main()
