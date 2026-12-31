"""Rebuild the report results that come straight from the saved detector scores.

Three results in the final report have no other script:

* **Table 5.1** -- how each decision rule does on the reference set, on GPT-4o alone and
  on the corpus. Written as ``rule_comparison_fpr1.csv`` and ``rule_comparison_fpr5.csv``.
* **Section 5.3** -- how well RADAR separates machine text from each outlet's human
  anchor. Written as ``radar_auc.csv``.
* **Table 5.7** -- the Fast-DetectGPT signal of each model on the ladder, and the share of
  a cell it would have to write before Cliff's delta reached the materiality threshold.
  Written as ``ladder_delta.csv``.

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
    cliffs_delta,
)
from calibrate.calibrate import (
    ALL_DETECTORS,
    DETECTION_DIR,
    FALSE_POSITIVE_TARGETS,
    GENERATED_MANIFESTS,
    INPUTS,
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

# ---------- SETTINGS ----------
# score_inputs.csv also holds the article text, which is never read here.
INPUT_COLUMNS = ['id', 'group', 'outlet', 'model', 'period']
PERIODS = ('pre', 'post')
# The generator the report calls frontier text in Table 5.1.
FRONTIER_MODEL = 'GPT_4-o'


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


def ladder_delta(inputs: pd.DataFrame, scores: pd.Series) -> pd.DataFrame:
    """Return each ladder model's signal and the AI share the delta test would need.

    Cliff's delta scales with the share of a cell that is machine written, so the share
    needed is the materiality threshold over the delta of a cell that is all AI.

    Args:
        inputs (pd.DataFrame): Score-input rows without their text.
        scores (pd.Series): Primary detector score by article id.

    Returns:
        pd.DataFrame: One row per generator.

    """
    anchor = inputs.loc[inputs['group'] == 'human', 'id'].map(scores).to_numpy()
    generated = pd.concat(
        [
            pd.read_csv(path, usecols=['id', 'model'], dtype=str)
            for path in GENERATED_MANIFESTS
        ],
        ignore_index=True,
    ).drop_duplicates('id')

    records = []
    for model, rows in generated.groupby('model', sort=False):
        rung = rows['id'].map(scores).to_numpy()
        delta = cliffs_delta(rung, anchor)
        records.append(
            {
                'model': model,
                'n': int(np.isfinite(rung).sum()),
                'delta_ai': delta,
                'share_needed': MATERIALITY_THRESHOLD / delta,
            }
        )
    return pd.DataFrame(records)


def main() -> int:
    """Write the three sets of results.

    Returns:
        int: 0 on success, 1 if an input is missing.

    """
    try:
        inputs = pd.read_csv(INPUTS, usecols=INPUT_COLUMNS, dtype=str)
        thresholds = pd.read_csv(CALIBRATION_REPORT)
        scores = {detector: _load_scores(detector) for detector in ALL_DETECTORS}
        ladder = ladder_delta(inputs, scores[PRIMARY_DETECTOR])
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

    ladder.to_csv(LADDER_DELTA, index=False)
    for row in ladder.itertuples():
        logger.info(
            '%-16s delta %+.3f  needs %.1f%%',
            row.model,
            row.delta_ai,
            row.share_needed * 100,
        )
    logger.info('wrote %s and %s', RADAR_AUC.name, LADDER_DELTA.name)
    return 0


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )
    sys.exit(main())
