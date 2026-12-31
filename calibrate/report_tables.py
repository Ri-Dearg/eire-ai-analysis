"""Rebuild the report results that come straight from the saved detector scores.

Four results in the final report have no other script:

* **Table 5.1** -- how each decision rule does on the reference set, on GPT-4o alone and
  on the corpus. Written as ``rule_comparison_fpr1.csv`` and ``rule_comparison_fpr5.csv``.
* **Section 5.3** -- how well RADAR separates machine text from each outlet's human
  anchor. Written as ``radar_auc.csv``.
* **Table 5.7** -- the Fast-DetectGPT signal of each model on the ladder, and the share of
  a cell it would have to write before each test noticed. Written as ``ladder_delta.csv``.
* **Section 5.10** -- the simulation showing that Cliff's delta scales with that share.
  Written as ``mixture_check.csv``.

Nothing is scored here and no article text is loaded. Run it after ``calibrate``::

    python -m calibrate.report_tables
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd

from calibrate.analyse import (
    CALIBRATION_REPORT,
    MATERIALITY_THRESHOLD,
    PRIMARY_DETECTOR,
    SEED,
    cliffs_delta,
)
from calibrate.calibrate import (
    ALL_DETECTORS,
    DETECTION_DIR,
    FALSE_POSITIVE_TARGETS,
    GENERATED_MANIFESTS,
    INPUTS,
    IRISH_TPR_REPORT,
    OUTLETS,
    RULES,
    _load_scores,
    ensemble_fpr_on_anchor,
    ensemble_tpr_on_known_ai,
    lower_bound,
    rule_calls,
)

logger = logging.getLogger(__name__)

# ---------- FILE SYSTEM ----------
RADAR_AUC = DETECTION_DIR / 'radar_auc.csv'
LADDER_DELTA = DETECTION_DIR / 'ladder_delta.csv'
MIXTURE_CHECK = DETECTION_DIR / 'mixture_check.csv'

# ---------- SETTINGS ----------
# score_inputs.csv also holds the article text, which is never read here.
INPUT_COLUMNS = ['id', 'group', 'outlet', 'model', 'period']
PERIODS = ('pre', 'post')
# The generator the report calls frontier text in Table 5.1.
FRONTIER_MODEL = 'GPT_4-o'
# Table 5.7: one-sided 95%, on one outlet's articles from one period against its anchor.
Z_ONE_SIDED = 1.645
CELL_ARTICLES = 5_608
ANCHOR_ARTICLES = 1_950
# Every share from 0.01% to 100%, in steps of 0.01%.
SHARES = np.arange(1, 10_001) / 10_000
# Section 5.10.
MIXTURE_SHARES = (0.05, 0.10, 0.25, 0.50, 1.00)
MIXTURE_ARTICLES = 2_000
MIXTURE_REPEATS = 20


def rule_comparison(
    inputs: pd.DataFrame,
    scores: dict[str, pd.Series],
    thresholds: pd.DataFrame,
    false_positive_rate: float,
) -> pd.DataFrame:
    """Return false-positive, detection and corpus rates for every decision rule.

    Args:
        inputs (pd.DataFrame): Score-input rows without their text.
        scores (dict[str, pd.Series]): {detector: id->score}.
        thresholds (pd.DataFrame): ``calibration_report.csv``.
        false_positive_rate (float): FPR target of the thresholds.

    Returns:
        pd.DataFrame: One row per rule, outlet and period.

    """
    corpus = inputs[inputs['group'] == 'corpus']
    settings = (scores, thresholds, false_positive_rate)

    records = []
    for rule, (members, min_votes) in RULES.items():
        anchor_fpr = ensemble_fpr_on_anchor(inputs, *settings, members, min_votes)
        tpr_all = ensemble_tpr_on_known_ai(inputs, *settings, members, min_votes)
        tpr_frontier = ensemble_tpr_on_known_ai(
            inputs, *settings, members, min_votes, FRONTIER_MODEL
        )
        calls = corpus.assign(flagged=rule_calls(corpus, *settings, members, min_votes))
        detected = calls.groupby(['outlet', 'period'])['flagged'].mean()
        for outlet in OUTLETS:
            for period in PERIODS:
                rate = float(detected[outlet, period])
                records.append(
                    {
                        'rule': rule,
                        'outlet': outlet,
                        'fpr_target': false_positive_rate,
                        'period': period,
                        'anchor_fpr': anchor_fpr[outlet],
                        'tpr_all': tpr_all[outlet],
                        'tpr_frontier': tpr_frontier[outlet],
                        'detected': rate,
                        'lower_bound': lower_bound(
                            rate, anchor_fpr[outlet], tpr_all[outlet]
                        ),
                    }
                )
    return pd.DataFrame(records)


def radar_auc(inputs: pd.DataFrame, radar: pd.Series) -> pd.DataFrame:
    """Return RADAR's AUC on each outlet, known AI against that outlet's human anchor.

    Args:
        inputs (pd.DataFrame): Score-input rows without their text.
        radar (pd.Series): RADAR score by article id.

    Returns:
        pd.DataFrame: One row per outlet. 0.5 is chance.

    """
    known_ai = inputs.loc[inputs['group'] == 'ai', 'id'].map(radar).to_numpy()
    human = inputs[inputs['group'] == 'human']
    records = []
    for outlet in OUTLETS:
        anchor = human.loc[human['outlet'] == outlet, 'id'].map(radar).to_numpy()
        # Cliff's delta and the AUC are the same statistic on different scales.
        auc = (cliffs_delta(known_ai, anchor) + 1) / 2
        records.append({'outlet': outlet, 'n_human': len(anchor), 'auc': auc})
    return pd.DataFrame(records)


def load_ladder(scores: pd.Series) -> dict[str, np.ndarray]:
    """Return the primary detector's scores for each model on the ladder.

    Args:
        scores (pd.Series): Primary detector score by article id.

    Returns:
        dict[str, np.ndarray]: {model: scores}, oldest manifest first.

    """
    generated = pd.concat(
        [
            pd.read_csv(path, usecols=['id', 'model'], dtype=str)
            for path in GENERATED_MANIFESTS
        ],
        ignore_index=True,
    ).drop_duplicates('id')
    return {
        model: rows['id'].map(scores).dropna().to_numpy()
        for model, rows in generated.groupby('model', sort=False)
    }


def share_to_flag(true_positive_rate: float, false_positive_rate: float) -> float:
    """Return the smallest AI share whose flag rate clears the sampling noise.

    Args:
        true_positive_rate (float): Share of a model's articles the ensemble flags.
        false_positive_rate (float): FPR target of the thresholds.

    Returns:
        float: Share between 0 and 1, or nan if even a cell that is all AI is missed.

    """
    lift = SHARES * (true_positive_rate - false_positive_rate)
    rate = false_positive_rate + lift
    noise = np.sqrt(
        rate * (1 - rate) / CELL_ARTICLES
        + false_positive_rate * (1 - false_positive_rate) / ANCHOR_ARTICLES
    )
    clears = lift > Z_ONE_SIDED * noise
    return float(SHARES[clears.argmax()]) if clears.any() else float('nan')


def ladder_delta(
    ladder: dict[str, np.ndarray], anchor: np.ndarray, irish_tpr: pd.DataFrame
) -> pd.DataFrame:
    """Return each ladder model's signal and the AI share each test would need.

    Cliff's delta scales with the share of a cell that is machine written, so the share
    needed is the materiality threshold over the delta of a cell that is all AI.

    Args:
        ladder (dict[str, np.ndarray]): Output of :func:`load_ladder`.
        anchor (np.ndarray): Primary detector scores of the human anchor.
        irish_tpr (pd.DataFrame): ``tpr_irish_register.csv``.

    Returns:
        pd.DataFrame: One row per generator.

    """
    pooled = irish_tpr[
        (irish_tpr['detector'] == 'ensemble_majority') & (irish_tpr['outlet'] == '(all)')
    ].set_index(['model', 'fpr_target'])['tpr']

    records = []
    for model, rung in ladder.items():
        delta = cliffs_delta(rung, anchor)
        record = {
            'model': model,
            'n': len(rung),
            'delta_ai': delta,
            'delta_test_needs': MATERIALITY_THRESHOLD / delta,
        }
        for target in FALSE_POSITIVE_TARGETS:
            tag = f'fpr{round(target * 100)}'
            tpr = float(pooled[model, target])
            record[f'ensemble_tpr_{tag}'] = tpr
            record[f'{tag}_test_needs'] = share_to_flag(tpr, target)
        records.append(record)
    return pd.DataFrame(records)


def mixture_check(ladder: dict[str, np.ndarray], anchor: np.ndarray) -> pd.DataFrame:
    """Return how far a mixed cell's delta strays from its AI share times the full delta.

    Args:
        ladder (dict[str, np.ndarray]): Output of :func:`load_ladder`.
        anchor (np.ndarray): Primary detector scores of the human anchor.

    Returns:
        pd.DataFrame: Mean absolute deviation, one row per generator and share.

    """
    rng = np.random.default_rng(SEED)
    records = []
    for model, rung in ladder.items():
        full = cliffs_delta(rung, anchor)
        for share in MIXTURE_SHARES:
            n_ai = round(MIXTURE_ARTICLES * share)
            gaps = []
            for _ in range(MIXTURE_REPEATS):
                machine = rng.choice(rung, n_ai)
                human = rng.choice(anchor, MIXTURE_ARTICLES - n_ai)
                baseline = rng.choice(anchor, MIXTURE_ARTICLES)
                mixed = cliffs_delta(np.concatenate([machine, human]), baseline)
                gaps.append(abs(mixed - share * full))
            records.append(
                {'model': model, 'ai_share': share, 'mean_gap': float(np.mean(gaps))}
            )
    return pd.DataFrame(records)


def main() -> int:
    """Write the four sets of results.

    Returns:
        int: 0 on success, 1 if an input is missing.

    """
    try:
        inputs = pd.read_csv(INPUTS, usecols=INPUT_COLUMNS, dtype=str)
        thresholds = pd.read_csv(CALIBRATION_REPORT)
        scores = {detector: _load_scores(detector) for detector in ALL_DETECTORS}
        irish_tpr = pd.read_csv(IRISH_TPR_REPORT)
        ladder = load_ladder(scores[PRIMARY_DETECTOR])
    except FileNotFoundError:
        logger.exception('missing input')
        return 1

    for target in FALSE_POSITIVE_TARGETS:
        path = DETECTION_DIR / f'rule_comparison_fpr{round(target * 100)}.csv'
        rule_comparison(inputs, scores, thresholds, target).to_csv(path, index=False)
        logger.info('wrote %s', path.name)

    radar = radar_auc(inputs, scores['radar'])
    radar.to_csv(RADAR_AUC, index=False)
    for row in radar.itertuples():
        logger.info('RADAR AUC %-15s %.2f', row.outlet, row.auc)

    human = inputs.loc[inputs['group'] == 'human', 'id']
    anchor = human.map(scores[PRIMARY_DETECTOR]).dropna().to_numpy()
    needs = ladder_delta(ladder, anchor, irish_tpr)
    needs.to_csv(LADDER_DELTA, index=False)
    for row in needs.itertuples():
        logger.info(
            '%-16s delta %+.3f  needs %4.1f%%  at 1%% FPR %4.1f%%  at 5%% FPR %4.1f%%',
            row.model,
            row.delta_ai,
            round(row.delta_test_needs * 100, 2),
            round(row.fpr1_test_needs * 100, 2),
            round(row.fpr5_test_needs * 100, 2),
        )

    mixture = mixture_check(ladder, anchor)
    mixture.to_csv(MIXTURE_CHECK, index=False)
    logger.info('largest mean gap in the simulation: %.3f', mixture['mean_gap'].max())
    logger.info(
        'wrote %s, %s and %s', RADAR_AUC.name, LADDER_DELTA.name, MIXTURE_CHECK.name
    )
    return 0


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )
    sys.exit(main())
