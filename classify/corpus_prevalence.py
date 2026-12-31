"""A second, classifier-based prevalence bound over the corpus.

Why this exists
---------------
The zero-shot ensemble flags 2.5% of 2025 frontier output at its 1% operating point,
so its prevalence bound is nearly vacuous against any outlet using current tooling.
The supervised classifier reaches roughly 0.9 recall on the same articles at a lower
false-positive rate, which means a bound derived from it can be informative where the
detector bound is not. This module produces that second bound, on the same
``lower_bound(p, fpr, tpr) = max(0, (p - fpr) / tpr)`` arithmetic the detectors use, so
the two sit side by side in the write-up.

Per-outlet calibration, and the circularity it creates
------------------------------------------------------
The shipped classifiers use a single global 0.5 decision boundary, which reintroduces
exactly the bias the detector pipeline avoids by thresholding per outlet: on
pre-ChatGPT text, which certainly contains no AI, the flag rate varies 3.8-fold across
the four outlets. Here the threshold is instead fitted **per outlet on that outlet's
own PRE cell**, so every outlet sits at a common false-positive rate by construction.

That makes the PRE rate uninformative -- it is the target, by definition -- so **only
the POST figures are reportable**. The fuller alternative, which would free both cells,
is out-of-fold anchor probabilities from ``classify.crossval``; that is future work.

Contamination, and why it is excluded rather than disclosed
-----------------------------------------------------------
``gen_prompts.csv`` was drawn from **corpus articles**: a seeded, stratified sample of
75 per outlet x period cell, whose headlines prompted every generated article. Scoring
those same 600 corpus articles with a classifier trained on their generated
counterparts risks topic leakage in the wrong direction. ``export_gen_prompts`` seeds
its draw, so the source ids are exactly recoverable, and they are dropped here from
both threshold fitting and scoring.

Read-only, in memory
--------------------
``data/corpus.csv`` is opened read-only and never written. Harmonisation happens in a
DataFrame column via the same ``classify.dataset.harmonise`` the classifier trained
under. Nothing leaves the machine.

    python -m classify.corpus_prevalence                              # tf-idf, ~2 min
    CORPUS_PREV_MODEL=tfidf,frozen python -m classify.corpus_prevalence   # +45 min CPU
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from calibrate.calibrate import (
    FALSE_POSITIVE_TARGETS,
    LENGTH_BANDS,
    OUTLETS,
    lower_bound,
)
from classify.corpus_fpr import embed, load_training_frame
from classify.dataset import harmonise
from generate.export_gen_prompts import _stratified_ids

logger = logging.getLogger(__name__)

# ---------- FILE SYSTEM ----------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
CORPUS = DATA / 'corpus.csv'
GENERATED_MANIFESTS = (
    DATA / 'generation' / 'generated_irish_ai.csv',
    DATA / 'generation' / 'generated_frontier_ai.csv',
)
REPORT = DATA / 'classify' / 'corpus_prevalence_report.csv'

# ---------- SETTINGS ----------
SEED = 37
AI_LABEL = 1
PROMPTS_PER_CELL = 75
MODELS = os.environ.get('CORPUS_PREV_MODEL', 'tfidf').split(',')
# Trajectory settings: anchor on one year so the AI-free window yields three scored
# points rather than two, and refuse to score a cell too thin to carry a 1% quantile.
ANCHOR_YEAR = 2019
LAST_AI_FREE_YEAR = 2022
MIN_CELL = 300
MIN_TREND_POINTS = 3
# Band x year cells are far smaller than year cells. 40 is low enough to keep the
# populated bands and high enough that a rate is not one or two articles.
MIN_BAND_CELL = 40
CORPUS_COLUMNS = ('article_id', 'outlet', 'period', 'year', 'word_count', 'body_text')


def prompt_source_ids() -> set[str]:
    """Return the corpus article ids whose headlines seeded the generated set.

    ``export_gen_prompts._stratified_ids`` is seeded, so the draw is reproducible from
    ``corpus.csv`` alone -- no database access and no headline matching needed.

    Returns:
        set[str]: Article ids to exclude.

    """
    ids = {str(row['article_id']) for row in _stratified_ids(PROMPTS_PER_CELL)}
    logger.info('excluding %d prompt-source articles from the corpus', len(ids))
    return ids


def load_corpus() -> pd.DataFrame:
    """Return the whole corpus, harmonised in memory, minus the prompt sources.

    Returns:
        pd.DataFrame: One row per usable article with a harmonised ``text`` column.

    Raises:
        FileNotFoundError: If the corpus is absent.

    """
    if not CORPUS.exists():
        message = f'{CORPUS} not found; the corpus is local-only.'
        raise FileNotFoundError(message)

    frame = pd.read_csv(CORPUS, usecols=list(CORPUS_COLUMNS))
    frame['article_id'] = frame['article_id'].astype(str)
    before = len(frame)
    frame = frame[~frame['article_id'].isin(prompt_source_ids())].copy()
    logger.info('corpus rows: %d of %d after exclusion', len(frame), before)

    frame['text'] = frame['body_text'].fillna('').map(harmonise)
    frame = frame.drop(columns=['body_text'])
    return frame[frame['text'].str.strip().astype(bool)].copy()


def load_generated() -> pd.DataFrame:
    """Return the generated ladder with its outlet and generator labels.

    Returns:
        pd.DataFrame: One row per generated article.

    """
    frame = pd.concat(
        [
            pd.read_csv(path, usecols=['id', 'model', 'outlet', 'text'])
            for path in GENERATED_MANIFESTS
            if path.exists()
        ],
        ignore_index=True,
    )
    frame['text'] = frame['text'].fillna('').map(harmonise)
    logger.info(
        'generated rows: %d across %d models', len(frame), frame['model'].nunique()
    )
    return frame


def fit_and_score(
    train: pd.DataFrame, corpus: pd.DataFrame, generated: pd.DataFrame, kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return P(AI) for the corpus and for the generated ladder.

    Both are scored by one fitted model so the threshold derived on the corpus applies
    unchanged to the generated set, which is what makes the true-positive rate and the
    flag rate commensurable.

    Args:
        train (pd.DataFrame): Pooled training rows.
        corpus (pd.DataFrame): Harmonised corpus rows.
        generated (pd.DataFrame): Harmonised generated rows.
        kind (str): ``'tfidf'`` or ``'frozen'``.

    Returns:
        tuple[np.ndarray, np.ndarray]: Corpus probabilities, generated probabilities.

    """
    train_text = train['text'].astype(str).tolist()
    corpus_text = corpus['text'].astype(str).tolist()
    generated_text = generated['text'].astype(str).tolist()

    if kind == 'frozen':
        logger.info('encoding %d training rows', len(train_text))
        x_train = embed(train_text)
        logger.info('encoding %d corpus rows -- the slow part', len(corpus_text))
        x_corpus = embed(corpus_text)
        logger.info('encoding %d generated rows', len(generated_text))
        x_generated = embed(generated_text)
        model = LogisticRegression(max_iter=2000, random_state=SEED)
        model.fit(x_train, train['label'])
    else:
        model = make_pipeline(
            TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(max_iter=2000, random_state=SEED),
        ).fit(train_text, train['label'])
        x_corpus, x_generated = corpus_text, generated_text

    ai_column = list(model.classes_).index(AI_LABEL)
    return (
        model.predict_proba(x_corpus)[:, ai_column],
        model.predict_proba(x_generated)[:, ai_column],
    )


def drift_placebo(corpus: pd.DataFrame, proba: np.ndarray, kind: str) -> list[dict]:
    """Return the flag rate on later PRE years, calibrated on earlier PRE years.

    The classifier's human class is the anchor, which is drawn entirely from 2019-2022.
    Its notion of "human" is therefore frozen before ChatGPT existed, so any post-2022
    change in house style reads as movement toward the AI class whether or not any AI
    is present. This measures the size of that effect on years where **no AI can exist**:
    thresholds are fitted on 2019-2020 and applied to 2021 and 2022.

    A non-zero rate here is not a false-positive rate to subtract. It is evidence that
    the false-positive rate does not transfer across time, which is what disqualifies
    the POST figures from being read as prevalence.

    Args:
        corpus (pd.DataFrame): Harmonised corpus rows with ``year`` and ``period``.
        proba (np.ndarray): P(AI) per corpus row.
        kind (str): Model label for the report.

    Returns:
        list[dict]: One record per outlet x target x placebo year.

    """
    scored = corpus.assign(p_ai=proba)
    pre = scored[scored['period'] == 'pre']
    records: list[dict] = []
    for target in FALSE_POSITIVE_TARGETS:
        for outlet in OUTLETS:
            cell = pre[pre['outlet'] == outlet]
            early = cell[cell['year'].isin([2019, 2020])]
            if early.empty:
                continue
            threshold = float(np.quantile(early['p_ai'], 1.0 - target, method='higher'))
            for year in (2021, 2022):
                rows = cell[cell['year'] == year]
                if rows.empty:
                    continue
                records.append(
                    {
                        'model': kind,
                        'scope': 'drift_placebo',
                        'outlet': outlet,
                        'fpr_target': target,
                        'generator': '',
                        'year': str(year),
                        'n': len(rows),
                        'value': float((rows['p_ai'] >= threshold).mean()),
                    }
                )
    return records


def trajectory_by_band(corpus: pd.DataFrame, proba: np.ndarray, kind: str) -> list[dict]:
    """Return the year path within each length band, threshold fixed on 2019.

    **This is the control that rules out length composition**, and it is the only one
    that does. The pooled year path (:func:`drift_trajectory`) cannot distinguish a
    genuine change in how an outlet writes from a change in what lengths it publishes,
    and The Liberal's median length moves 205 -> 362 words in the same year its pooled
    rate moves. Holding the band fixed compares articles of the same length to each
    other, so a move that survives here is not composition.

    Args:
        corpus (pd.DataFrame): Harmonised corpus rows with ``year``, ``outlet`` and
            ``word_count``.
        proba (np.ndarray): P(AI) per corpus row.
        kind (str): Model label for the report.

    Returns:
        list[dict]: One record per outlet x target x band x year above ``MIN_BAND_CELL``.

    """
    scored = corpus.assign(p_ai=proba)
    scored['band'] = scored['word_count'].astype(int).map(_band_label)
    records: list[dict] = []
    for target in FALSE_POSITIVE_TARGETS:
        for outlet in OUTLETS:
            cell = scored[scored['outlet'] == outlet]
            base = cell[cell['year'] == ANCHOR_YEAR]
            if base.empty:
                continue
            threshold = float(np.quantile(base['p_ai'], 1.0 - target, method='higher'))
            for band, band_rows in cell.groupby('band', sort=True):
                for year, rows in band_rows.groupby('year', sort=True):
                    if len(rows) < MIN_BAND_CELL:
                        continue
                    records.append(
                        {
                            'model': kind,
                            'scope': 'trajectory_band',
                            'outlet': outlet,
                            'fpr_target': target,
                            'generator': '',
                            'band': band,
                            'year': str(int(year)),
                            'n': len(rows),
                            'value': float((rows['p_ai'] >= threshold).mean()),
                        }
                    )
    return records


def _band_label(word_count: int) -> str:
    """Return the length-band label for a word count.

    Args:
        word_count (int): Words in the article.

    Returns:
        str: Band label, or ``'unbanded'``.

    """
    for low, high in LENGTH_BANDS:
        if low <= word_count < high:
            return f'{low}-{"inf" if high >= 10**9 else high}'
    return 'unbanded'


def drift_trajectory(corpus: pd.DataFrame, proba: np.ndarray, kind: str) -> list[dict]:
    """Return every year's flag rate against a threshold fixed on 2019 alone.

    This is the stronger form of :func:`drift_placebo`. Anchoring on a single year and
    scoring all eight gives three AI-free points (2020, 2021, 2022) rather than two, so
    each outlet's own rate of change can be estimated by least squares and extrapolated
    into the post-ChatGPT window. Divergence beyond an outlet's own established drift is
    what needs explaining; divergence within it does not.

    The framing matters and is easy to get wrong. A change in house style is **not** a
    rival explanation to AI adoption -- where AI is adopted, a change in house style is
    the expected observable. What this measures is each outlet's capacity for change
    with the technology absent, which is a baseline, not an alternative cause.

    Args:
        corpus (pd.DataFrame): Harmonised corpus rows with ``year`` and ``outlet``.
        proba (np.ndarray): P(AI) per corpus row.
        kind (str): Model label for the report.

    Returns:
        list[dict]: One rate record per outlet x target x year, plus a fitted
            drift slope and a 2026 extrapolation per outlet x target.

    """
    scored = corpus.assign(p_ai=proba)
    records: list[dict] = []
    for target in FALSE_POSITIVE_TARGETS:
        for outlet in OUTLETS:
            cell = scored[scored['outlet'] == outlet]
            base = cell[cell['year'] == ANCHOR_YEAR]
            if len(base) < MIN_CELL:
                logger.warning(
                    '%s: %d rows in %d, trajectory unreliable',
                    outlet,
                    len(base),
                    ANCHOR_YEAR,
                )
            if base.empty:
                continue
            threshold = float(np.quantile(base['p_ai'], 1.0 - target, method='higher'))

            rates: dict[int, float] = {}
            for year, rows in cell.groupby('year', sort=True):
                if len(rows) < MIN_CELL:
                    continue
                rates[int(year)] = float((rows['p_ai'] >= threshold).mean())
                records.append(
                    {
                        'model': kind,
                        'scope': 'trajectory',
                        'outlet': outlet,
                        'fpr_target': target,
                        'generator': '',
                        'year': str(int(year)),
                        'n': len(rows),
                        'value': rates[int(year)],
                    }
                )

            # Fit the AI-free years only. ChatGPT is public from 30 Nov 2022, so 2022
            # is the last year no ChatGPT text can appear -- though note that GPT-3
            # API access predates it by two years, so this is pre-ChatGPT, not pre-LLM.
            free = [y for y in rates if ANCHOR_YEAR <= y <= LAST_AI_FREE_YEAR]
            if len(free) >= MIN_TREND_POINTS:
                slope, intercept = np.polyfit(
                    np.array(free, dtype=float),
                    np.array([rates[y] for y in free], dtype=float),
                    1,
                )
                records.append(
                    {
                        'model': kind,
                        'scope': 'drift_slope',
                        'outlet': outlet,
                        'fpr_target': target,
                        'generator': '',
                        'year': '',
                        'n': len(free),
                        'value': float(slope),
                    }
                )
                records.append(
                    {
                        'model': kind,
                        'scope': 'drift_extrapolated_2026',
                        'outlet': outlet,
                        'fpr_target': target,
                        'generator': '',
                        'year': '2026',
                        'n': len(free),
                        'value': float(slope * 2026 + intercept),
                    }
                )
    return records


def assemble(
    corpus: pd.DataFrame,
    corpus_proba: np.ndarray,
    generated: pd.DataFrame,
    generated_proba: np.ndarray,
    kind: str,
) -> list[dict]:
    """Return thresholds, flag rates, true-positive rates and bounds.

    Args:
        corpus (pd.DataFrame): Harmonised corpus rows.
        corpus_proba (np.ndarray): P(AI) per corpus row.
        generated (pd.DataFrame): Harmonised generated rows.
        generated_proba (np.ndarray): P(AI) per generated row.
        kind (str): Model label for the report.

    Returns:
        list[dict]: Long-format records, one per scope.

    """
    scored = corpus.assign(p_ai=corpus_proba)
    ladder = generated.assign(p_ai=generated_proba)
    records: list[dict] = []

    for target in FALSE_POSITIVE_TARGETS:
        for outlet in OUTLETS:
            cell = scored[scored['outlet'] == outlet]
            pre = cell[cell['period'] == 'pre']
            post = cell[cell['period'] == 'post']
            if pre.empty or post.empty:
                continue

            # Threshold on this outlet's own AI-free text, so every outlet sits at
            # the same false-positive rate and a between-outlet reading is fair.
            threshold = float(np.quantile(pre['p_ai'], 1.0 - target, method='higher'))
            records.append(
                {
                    'model': kind,
                    'scope': 'threshold',
                    'outlet': outlet,
                    'fpr_target': target,
                    'generator': '',
                    'year': '',
                    'n': len(pre),
                    'value': threshold,
                }
            )
            records.append(
                {
                    'model': kind,
                    'scope': 'pre_rate_calibrated',
                    'outlet': outlet,
                    'fpr_target': target,
                    'generator': '',
                    'year': '',
                    'n': len(pre),
                    'value': float((pre['p_ai'] >= threshold).mean()),
                }
            )

            # True-positive rate on this outlet's generated articles, same threshold.
            rung = ladder[ladder['outlet'] == outlet]
            tprs: dict[str, float] = {}
            for generator, group in rung.groupby('model', sort=True):
                tprs[generator] = float((group['p_ai'] >= threshold).mean())
                records.append(
                    {
                        'model': kind,
                        'scope': 'tpr',
                        'outlet': outlet,
                        'fpr_target': target,
                        'generator': generator,
                        'year': '',
                        'n': len(group),
                        'value': tprs[generator],
                    }
                )

            slices = [('post_all', post)]
            slices += [
                (str(int(year)), post[post['year'] == year])
                for year in sorted(post['year'].dropna().unique())
            ]
            for label, rows in slices:
                if rows.empty:
                    continue
                rate = float((rows['p_ai'] >= threshold).mean())
                records.append(
                    {
                        'model': kind,
                        'scope': 'post_rate',
                        'outlet': outlet,
                        'fpr_target': target,
                        'generator': '',
                        'year': label,
                        'n': len(rows),
                        'value': rate,
                    }
                )
                # One bound per assumed generator: the bound depends entirely on
                # which kind of AI is assumed, and pretending otherwise hides it.
                for generator, tpr in tprs.items():
                    records.append(
                        {
                            'model': kind,
                            'scope': 'lower_bound',
                            'outlet': outlet,
                            'fpr_target': target,
                            'generator': generator,
                            'year': label,
                            'n': len(rows),
                            'value': lower_bound(rate, target, tpr)
                            if tpr > 0
                            else float('nan'),
                        }
                    )
    return records


def main() -> int:
    """Fit, score, calibrate per outlet and write the prevalence report.

    Returns:
        int: 0 on success, 1 if inputs are missing.

    """
    try:
        train = load_training_frame()
        corpus = load_corpus()
        generated = load_generated()
    except FileNotFoundError:
        logger.exception('missing input')
        return 1

    records: list[dict] = []
    for raw in MODELS:
        kind = raw.strip()
        if kind not in {'tfidf', 'frozen'}:
            logger.warning('unknown model %r, skipping', kind)
            continue
        logger.info('scoring corpus and ladder with %s', kind)
        corpus_proba, generated_proba = fit_and_score(train, corpus, generated, kind)
        records.extend(assemble(corpus, corpus_proba, generated, generated_proba, kind))
        records.extend(drift_placebo(corpus, corpus_proba, kind))
        records.extend(drift_trajectory(corpus, corpus_proba, kind))
        records.extend(trajectory_by_band(corpus, corpus_proba, kind))

    if not records:
        logger.error('no models run; set CORPUS_PREV_MODEL')
        return 1

    report = pd.DataFrame(records)
    report.to_csv(REPORT, index=False)

    for kind in report['model'].unique():
        subset = report[report['model'] == kind]
        for target in sorted(subset['fpr_target'].unique()):
            logger.info('%s -- POST flag rate at %.0f%% FPR:', kind, target * 100)
            rows = subset[
                (subset['scope'] == 'post_rate')
                & (subset['fpr_target'] == target)
                & (subset['year'] == 'post_all')
            ]
            for row in rows.itertuples():
                logger.info('    %-16s %.4f  (n=%d)', row.outlet, row.value, row.n)
    logger.info('wrote %s', REPORT.name)
    return 0


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )
    sys.exit(main())
