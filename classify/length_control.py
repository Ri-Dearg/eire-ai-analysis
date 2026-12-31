"""Is the classifier a length detector? A three-condition control.

The worry
---------
Length is confounded with the label in the training set. The AI class is 1.4% under 150
words against the human class's 23.2%, because every rung was generated at a 700-token
budget while the anchor retains its short articles. ``dataset.harmonise`` imposes a
400-word **ceiling** on both classes but no floor, so length is the one discriminative
artefact its leakage controls do not remove.

That matters because a rule which ignores the text entirely -- *"AI if >= 150 words"* --
already scores an F1 in the low 0.7s. If the classifier leans on the same cue, its
headline F1 is partly unearned and its low false-positive rate on short corpus text
(§5.17.5) means only that it answers "human" whenever a document is short.

The control
-----------
Three conditions on identical folds:

* **unmatched** -- every row, as the shipped classifier sees them
* **length_matched** -- within each length band, the larger class downsampled to the
  smaller, so length carries no information about the label
* **random_subsample** -- downsampled to the same *n* as ``length_matched`` but chosen at
  random, which is the control that matters

**Compare length_matched against random_subsample, not against unmatched.** Matching
removes rows, and removing rows costs F1 on its own; only the random subsample separates
the cost of the smaller sample from the cost of losing the length cue.

A fourth row, ``length_only``, reports the text-free rule as a floor.

    python -m classify.length_control
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from calibrate.calibrate import LENGTH_BANDS

logger = logging.getLogger(__name__)

# ---------- FILE SYSTEM ----------
ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT / 'data' / 'classify'
REPORT = SPLIT_DIR / 'length_control_report.csv'

# ---------- SETTINGS ----------
SEED = 37
FOLDS = 5
AI_LABEL = 1
HUMAN_LABEL = 0
# The threshold the text-free rule uses. Chosen as the band boundary below which the
# human class dominates, not tuned.
LENGTH_ONLY_CUTOFF = 150


def band_label(word_count: int) -> str:
    """Return the length-band label for a word count.

    Args:
        word_count (int): Words in the document.

    Returns:
        str: Band label, or ``'unbanded'``.

    """
    for low, high in LENGTH_BANDS:
        if low <= word_count < high:
            return f'{low}-{"inf" if high >= 10**9 else high}'
    return 'unbanded'


def load_pooled() -> pd.DataFrame:
    """Return the three splits concatenated, with a band column.

    Cross-validation makes its own partition, so the stored split labels are discarded --
    the same treatment ``classify.crossval`` gives them.

    Returns:
        pd.DataFrame: Pooled rows.

    Raises:
        FileNotFoundError: If the splits have not been built.

    """
    parts = []
    for name in ('train', 'validation', 'test'):
        path = SPLIT_DIR / f'{name}.csv'
        if not path.exists():
            message = f'{path} not found; run classify.dataset first.'
            raise FileNotFoundError(message)
        parts.append(pd.read_csv(path))
    frame = pd.concat(parts, ignore_index=True)
    frame['band'] = frame['n_words'].astype(int).map(band_label)
    return frame


def groups(frame: pd.DataFrame) -> np.ndarray:
    """Return the prompt-grouping key, identical to ``classify.crossval``.

    Args:
        frame (pd.DataFrame): Pooled rows.

    Returns:
        np.ndarray: Group label per row.

    """
    prompt = frame['prompt_id'].fillna('').astype(str)
    return np.where(prompt == '', 'anchor:' + frame['id'].astype(str), 'prompt:' + prompt)


def cross_validated_f1(frame: pd.DataFrame) -> dict:
    """Return out-of-fold precision, recall, F1 and anchor false-positive rate.

    Args:
        frame (pd.DataFrame): Rows to score, indexed 0..n-1.

    Returns:
        dict: Metrics for this condition.

    """
    texts = frame['text'].astype(str).tolist()
    labels = frame['label'].to_numpy()
    predicted = np.zeros(len(frame), dtype=int)

    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for train_idx, test_idx in splitter.split(frame, labels, groups(frame)):
        model = make_pipeline(
            TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(max_iter=2000, random_state=SEED),
        ).fit([texts[i] for i in train_idx], labels[train_idx])
        predicted[test_idx] = model.predict([texts[i] for i in test_idx])

    precision, recall, f1, _unused = precision_recall_fscore_support(
        labels, predicted, average='binary', pos_label=AI_LABEL, zero_division=0
    )
    human = labels == HUMAN_LABEL
    return {
        'n': len(frame),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'anchor_fpr': float((predicted[human] == AI_LABEL).mean())
        if human.any()
        else float('nan'),
    }


def length_matched(frame: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Return rows with the two classes balanced inside every length band.

    Args:
        frame (pd.DataFrame): Pooled rows.
        seed (int): RNG seed.

    Returns:
        pd.DataFrame: Length-matched rows.

    """
    rng = np.random.default_rng(seed)
    keep = []
    for band, cell in frame.groupby('band', sort=True):
        ai_rows = cell[cell['label'] == AI_LABEL]
        human_rows = cell[cell['label'] != AI_LABEL]
        size = min(len(ai_rows), len(human_rows))
        logger.info(
            '  band %-9s AI %5d human %5d -> keeping %d of each',
            band,
            len(ai_rows),
            len(human_rows),
            size,
        )
        if size == 0:
            continue
        keep.append(ai_rows.iloc[rng.permutation(len(ai_rows))[:size]])
        keep.append(human_rows.iloc[rng.permutation(len(human_rows))[:size]])
    return pd.concat(keep).reset_index(drop=True)


def length_only_f1(frame: pd.DataFrame) -> dict:
    """Return the metrics of a rule that reads no text at all.

    Args:
        frame (pd.DataFrame): Pooled rows.

    Returns:
        dict: Metrics for the text-free rule.

    """
    predicted = (frame['n_words'] >= LENGTH_ONLY_CUTOFF).to_numpy().astype(int)
    labels = frame['label'].to_numpy()
    precision, recall, f1, _unused = precision_recall_fscore_support(
        labels, predicted, average='binary', pos_label=AI_LABEL, zero_division=0
    )
    human = labels == HUMAN_LABEL
    return {
        'n': len(frame),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'anchor_fpr': float((predicted[human] == AI_LABEL).mean()),
    }


def main() -> int:
    """Run the three conditions plus the text-free floor and write the report.

    Returns:
        int: 0 on success, 1 if the splits are missing.

    """
    try:
        pooled = load_pooled()
    except FileNotFoundError:
        logger.exception('missing input')
        return 1

    ai_words = pooled.loc[pooled['label'] == AI_LABEL, 'n_words']
    human_words = pooled.loc[pooled['label'] != AI_LABEL, 'n_words']
    logger.info(
        'length confound: %.1f%% of AI rows under %dw against %.1f%% of human rows',
        (ai_words < LENGTH_ONLY_CUTOFF).mean() * 100,
        LENGTH_ONLY_CUTOFF,
        (human_words < LENGTH_ONLY_CUTOFF).mean() * 100,
    )

    logger.info('condition 1/3: unmatched')
    records = [{'condition': 'unmatched', **cross_validated_f1(pooled)}]

    logger.info('condition 2/3: length-matched within band')
    matched = length_matched(pooled)
    records.append({'condition': 'length_matched', **cross_validated_f1(matched)})

    logger.info('condition 3/3: random subsample to the same n (the control)')
    rng = np.random.default_rng(SEED)
    subsample = pooled.iloc[rng.permutation(len(pooled))[: len(matched)]].reset_index(
        drop=True
    )
    records.append({'condition': 'random_subsample', **cross_validated_f1(subsample)})

    records.append({'condition': 'length_only', **length_only_f1(pooled)})

    report = pd.DataFrame(records)
    report.to_csv(REPORT, index=False)

    for row in report.itertuples():
        logger.info(
            '%-18s n=%5d  F1=%.4f  P=%.3f  R=%.3f  anchor FPR=%.4f',
            row.condition,
            row.n,
            row.f1,
            row.precision,
            row.recall,
            row.anchor_fpr,
        )
    matched_f1 = report.loc[report['condition'] == 'length_matched', 'f1'].iloc[0]
    control_f1 = report.loc[report['condition'] == 'random_subsample', 'f1'].iloc[0]
    logger.info(
        'THE COMPARISON: length_matched %.4f vs random_subsample %.4f -> %+.4f',
        matched_f1,
        control_f1,
        matched_f1 - control_f1,
    )
    logger.info('wrote %s', REPORT.name)
    return 0


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )
    sys.exit(main())
