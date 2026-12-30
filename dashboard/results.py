"""Reporting pages: effects, detector limits, calibration, test articles, classifier."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pandas as pd
import streamlit as st

from dashboard import charts, theming
from dashboard.sources import source

if TYPE_CHECKING:
    from pathlib import Path

    from dashboard.filters import Filters

PRIMARY_EFFECTS = source('detection/primary_effects.csv')
CALIBRATION_REPORT = source('detection/calibration_report.csv')
BAND_TPR = source('detection/tpr_by_band.csv')
GENERATED_IRISH = source('generation/generated_irish_ai.csv')
GENERATED_FRONTIER = source('generation/generated_frontier_ai.csv')

ENSEMBLE_RECALL = source('detection/tpr_irish_register.csv')
PREVALENCE = source('classify/corpus_prevalence_report.csv')
CLASSIFIER_REPORT = source('classify/crossval_report.csv')

# Tables written once per false-positive target. The sidebar control picks the suffix.
SANITY_STEM = 'sanity_pre_fpr'
RULES_STEM = 'rule_comparison'

MATERIALITY: Final = theming.MATERIALITY
BOUNDARY_YEAR: Final = 2022
STRICT_FPR: Final = 0.01
PUBLIC_MODEL_LABEL: Final = {
    'GPT_4-o': 'GPT-4o',
    'gemma-2-9b': 'Gemma 2',
    'llama-8B': 'Llama 8B',
    'mistral-7B': 'Mistral 7B',
    'qwen-2-72B': 'Qwen 2',
    'yi-large': 'Yi Large',
}
LADDER_COLUMNS: Final = ('outlet', 'model')

ENSEMBLE: Final = 'Detector ensemble'
CLASSIFIER: Final = 'Trained classifier'
RULE_LABEL: Final = {
    'maj_bino_fdg_perp': 'Two of three agree',
    'maj_bino_fdg_radar': 'Two agree, with RADAR',
    'any1_bino_fdg_perp': 'Any one flags it',
    'fastdetectgpt_only': 'Fast-DetectGPT does',
    'perplexity_only': 'Perplexity does',
}


# ---------- LOADING ----------
@st.cache_data(show_spinner=False)
def read(path: Path, columns: tuple[str, ...] | None = None) -> pd.DataFrame | None:
    """Return a CSV as a frame, or ``None`` if it is not on disk.

    Args:
        path (Path): File to read.
        columns (tuple[str, ...] | None): Column subset to read, or ``None`` for all.
            Columns absent from the file are skipped rather than raising.

    Returns:
        pd.DataFrame | None: The table, or ``None`` when absent.

    """
    if not path.exists():
        return None
    if columns is None:
        return pd.read_csv(path)
    header = pd.read_csv(path, nrows=0).columns
    present = [name for name in columns if name in header]
    return pd.read_csv(path, usecols=present)


def read_for_fpr(stem: str, filters: Filters) -> pd.DataFrame | None:
    """Return the variant of a per-target table matching the selected FPR.

    Args:
        stem (str): Filename stem, e.g. ``headline_adjusted``.
        filters (Filters): The active filter state.

    Returns:
        pd.DataFrame | None: The table, or ``None`` when absent.

    """
    return read(source(f'detection/{stem}_{filters.suffix}.csv'))


def _empty(message: str) -> None:
    """Explain that the current filter selection leaves a panel with nothing to draw.

    Args:
        message (str): What would need to change.

    """
    st.info(
        f'Nothing to show under the current filters — {message}',
        icon=':material/filter_alt_off:',
    )


# ---------- EFFECT SIZES ----------
def panel_primary(effects: pd.DataFrame) -> None:
    """Show the pre-specified primary, which no filter changes.

    Args:
        effects (pd.DataFrame): The whole effects table.

    """
    row = effects[effects['is_primary']].iloc[0]
    columns = st.columns([1, 1.6, 1])
    columns[0].metric("Cliff's δ", f'{row.delta:+.3f}')
    columns[1].metric('95% interval', f'{row.ci_low:+.3f} to {row.ci_high:+.3f}')
    columns[2].metric('Big enough to matter', 'yes' if row.material else 'no')
    st.caption(
        f'Fast-DetectGPT scores after ChatGPT: The Liberal and Gript '
        f'({row.n_treatment:,} articles) against RTÉ and the Irish Examiner '
        f'({row.n_control:,}), compared with a Mann-Whitney test '
        f'(p = {row.p_value:.2f}). This was chosen before the results were seen, so '
        'the filters do not change it.'
    )


def panel_forest(effects: pd.DataFrame) -> None:
    """Plot the category comparison for each detector, before and after ChatGPT.

    Args:
        effects (pd.DataFrame): The effects table, already filtered.

    """
    rows = effects[(effects['family'] == 'category') & (effects['scope'] == 'all')].copy()
    if rows.empty:
        _empty('try another detector or period.')
        return
    rows['order'] = rows['period'].map({'pre': 0, 'post': 1})
    rows = rows.sort_values(['detector', 'order'])
    charts.intervals(
        pd.DataFrame(
            {
                'row': rows['detector'].map(theming.DETECTOR_LABEL)
                + ', '
                + rows['period'].map({'pre': 'before', 'post': 'after'}),
                'value': rows['delta'],
                'low': rows['ci_low'],
                'high': rows['ci_high'],
            }
        ),
        x_title="Cliff's δ",
        limits=(-MATERIALITY, MATERIALITY),
    )
    st.caption(
        'To the right of zero, The Liberal and Gript score as more AI-like. The dashed '
        f'lines mark ±{MATERIALITY}, the size treated as big enough to '
        'matter. The largest gaps are from **before** ChatGPT, so this comparison picks '
        'up differences in writing style.'
    )


def panel_bands(effects: pd.DataFrame, filters: Filters) -> None:
    """Plot the same comparison within each length band.

    Args:
        effects (pd.DataFrame): The effects table, already filtered.
        filters (Filters): The active filter state.

    """
    scopes = {f'band_{band}': label for band, label in theming.BAND_LABEL.items()}
    rows = effects[
        (effects['family'] == 'category')
        & (effects['period'] == 'post')
        & effects['scope'].isin(scopes)
    ].copy()
    if rows.empty:
        _empty('try another detector.')
        return
    rows['order'] = rows['scope'].map(list(scopes).index)
    rows = rows.sort_values('order')
    colours = theming.detector_colours()
    charts.columns(
        pd.DataFrame(
            {
                'column': rows['scope'].map(scopes),
                'series': rows['detector'].map(theming.DETECTOR_LABEL),
                'value': rows['delta'],
            }
        ),
        {theming.DETECTOR_LABEL[d]: colours[d] for d in filters.ordered_detectors()},
        x_title='Article length',
        y_title="Cliff's δ",
        limits=(-MATERIALITY, MATERIALITY),
    )
    st.caption(
        'After ChatGPT only. The gap changes with article length, so an overall figure '
        'depends partly on how long the articles are.'
    )


def panel_year_trend(effects: pd.DataFrame, filters: Filters) -> None:
    """Plot the category comparison year by year, on both sides of ChatGPT.

    Args:
        effects (pd.DataFrame): The effects table, filtered on detector and outlet
            but **not** on period: the years span the boundary by construction.
        filters (Filters): The active filter state.

    """
    rows = effects[
        effects['scope'].str.fullmatch(r'year_\d{4}')
        & effects['family'].isin(['category', 'pre_year'])
    ].copy()
    rows['year'] = rows['scope'].str.removeprefix('year_').astype(int)
    # December 2022 is its own row after the release: one month, a few hundred articles.
    december = (rows['period'] == 'post') & (rows['year'] == BOUNDARY_YEAR)
    left_out = rows[december]
    rows = rows[~december]
    if rows.empty:
        _empty('try another detector.')
        return
    colours = theming.detector_colours()
    charts.lines(
        pd.DataFrame(
            {
                'x': rows['year'],
                'y': rows['delta'],
                'series': rows['detector'].map(theming.DETECTOR_LABEL),
            }
        ),
        {theming.DETECTOR_LABEL[d]: colours[d] for d in filters.ordered_detectors()},
        y_title="Cliff's δ",
        fmt='+.2f',
        limits=(-MATERIALITY, MATERIALITY),
    )
    if not left_out.empty:
        first = left_out.iloc[0]
        st.caption(
            "2019 is low because The Liberal's articles from that year score far below "
            'its later ones. That also lowers the “gap before” in the table, so part of '
            'the change comes from one year. 2022 runs up to the release of ChatGPT. The '
            f'month after it ({first.n_treatment + first.n_control:,} articles) is too '
            'short to compare, so it is left out.'
        )


def panel_outlet_trend(effects: pd.DataFrame, filters: Filters) -> None:
    """Plot each outlet against its own pre-ChatGPT writing, year by year.

    Args:
        effects (pd.DataFrame): The effects table, filtered on detector and outlet.
        filters (Filters): The active filter state.

    """
    rows = effects[
        (effects['family'] == 'outlet') & effects['scope'].str.fullmatch(r'year_\d{4}')
    ].copy()
    detector = st.selectbox(
        'Detector',
        filters.ordered_detectors(),
        format_func=theming.DETECTOR_LABEL.get,
        key='outlet_trend_detector',
    )
    rows = rows[rows['detector'] == detector]
    rows['year'] = rows['scope'].str.removeprefix('year_').astype(int)
    rows = rows[rows['year'] > BOUNDARY_YEAR]
    if rows.empty:
        _empty('try another detector or outlet.')
        return
    colours = theming.palette()
    labels = theming.OUTLET_LABEL
    charts.lines(
        pd.DataFrame(
            {
                'x': rows['year'],
                'y': rows['delta'],
                'series': rows['outlet'].map(labels),
            }
        ),
        {labels[outlet]: colours[outlet] for outlet in theming.OUTLETS},
        y_title="Cliff's δ",
        fmt='+.2f',
        dashed=[labels[o] for o in theming.OUTLETS if theming.CATEGORY[o] == 'legacy'],
        limits=(-MATERIALITY, MATERIALITY),
        mark_chatgpt=False,
        first_year=BOUNDARY_YEAR + 1,
    )
    st.caption(
        'Zero means the outlet writes as it did before ChatGPT, by this detector. '
        'Comparing an outlet with itself avoids any difference in how the outlets were '
        'collected.'
    )


def panel_did(effects: pd.DataFrame, filters: Filters) -> None:
    """Show how far the gap moved from before ChatGPT to 2026, with and without wire copy.

    Args:
        effects (pd.DataFrame): The effects table, filtered on detector and outlet
            but **not** on period: the contrast needs both sides.
        filters (Filters): The active filter state.

    """
    deltas = effects[effects['family'].isin(['category', 'sensitivity'])].set_index(
        ['family', 'detector', 'period', 'scope']
    )['delta']
    records = []
    for detector in filters.ordered_detectors():
        before = deltas.get(('category', detector, 'pre', 'all'))
        latest = deltas.get(('category', detector, 'post', 'year_2026'))
        wire_before = deltas.get(('sensitivity', detector, 'pre', 'all'))
        wire_latest = deltas.get(('sensitivity', detector, 'post', 'year_2026'))
        if None in {before, latest, wire_before, wire_latest}:
            continue
        records.append(
            {
                'Detector': theming.DETECTOR_LABEL[detector],
                'Gap before': before,
                'Gap in 2026': latest,
                'Change': latest - before,
                'Change, no wire copy': wire_latest - wire_before,
                'Big enough to matter': 'yes'
                if min(abs(latest - before), abs(wire_latest - wire_before))
                >= MATERIALITY
                else 'no',
            }
        )
    if not records:
        _empty('try another detector.')
        return
    table = pd.DataFrame(records)
    st.dataframe(
        table,
        width='stretch',
        hide_index=True,
        column_config={
            name: st.column_config.NumberColumn(name, format='%+.3f')
            for name in table.columns[1:-1]
        },
    )
    st.caption(
        'The gap is between The Liberal and Gript on one side and RTÉ and the Irish '
        'Examiner on the other. Wire copy comes from news agencies: it is 34% of the '
        "RTÉ articles and 17% of the Examiner's, so the last check is whether the change "
        'survives without it.'
    )


# ---------- CALIBRATION ----------
def panel_thresholds(calibration: pd.DataFrame, filters: Filters) -> None:
    """Show the fitted per-outlet thresholds and how they performed.

    Args:
        calibration (pd.DataFrame): The calibration report, already filtered.
        filters (Filters): The active filter state.

    """
    if calibration.empty:
        _empty('try another detector or outlet.')
        return
    order = pd.DataFrame(
        {
            'detector': calibration['detector'].map(theming.ALL_DETECTORS.index),
            'outlet': calibration['outlet'].map(theming.OUTLETS.index),
        }
    ).sort_values(['detector', 'outlet'])
    calibration = calibration.loc[order.index]
    display = pd.DataFrame(
        {
            'Detector': calibration['detector'].map(theming.DETECTOR_LABEL),
            'Outlet': calibration['outlet'].map(theming.OUTLET_LABEL),
            'Threshold': calibration['threshold'],
            'Human articles': calibration['n_human'],
            'Human flagged': 100 * calibration['fpr_realised'],
            'AI caught': 100 * calibration['tpr'],
        }
    )
    st.dataframe(
        display,
        width='stretch',
        height='content',
        hide_index=True,
        column_config={
            'Threshold': st.column_config.NumberColumn(format='%.3f'),
            'Human articles': st.column_config.NumberColumn(format='localized'),
            'Human flagged': st.column_config.NumberColumn(format='%.1f%%'),
            'AI caught': st.column_config.NumberColumn(format='%.0f%%'),
        },
    )
    st.caption(
        'Each threshold is set on human articles from that outlet, kept apart from the '
        f'main set, so that {filters.fpr_target:.0%} are flagged by mistake. Setting it '
        'per outlet stops a house style being read as AI. The AI articles in the last '
        'column are from a public dataset in a New York Times style.'
    )


def panel_band_tpr(bands: pd.DataFrame, filters: Filters) -> None:
    """Show how much AI text each detector catches, by article length.

    Args:
        bands (pd.DataFrame): ``tpr_by_band.csv``, already filtered.
        filters (Filters): The active filter state.

    """
    rows = bands[bands['estimable']]
    if rows.empty:
        _empty('try another detector or outlet.')
        return
    grid = rows.pivot_table(index='detector', columns='band', values='tpr')
    grid = grid[[band for band in theming.BAND_LABEL if band in grid.columns]]
    grid = grid.reindex([d for d in filters.ordered_detectors() if d in grid.index])
    grid.index = [theming.DETECTOR_LABEL[name] for name in grid.index]
    grid.columns = [theming.BAND_LABEL[name] for name in grid.columns]
    charts.heatmap(grid, x_title='Article length', value_title='AI caught')

    dropped = bands[~bands['estimable']]
    if not dropped.empty:
        st.caption(
            'Averaged over the selected outlets. Articles under 150 words are left out: '
            f'there are only {int(dropped["n_reference"].min())} AI articles that short '
            'to test on.'
        )


def panel_rules(rules: pd.DataFrame, filters: Filters) -> None:
    """Compare the ways of combining the detectors.

    Args:
        rules (pd.DataFrame): ``rule_comparison_*.csv``, already filtered.
        filters (Filters): The active filter state.

    """
    if rules.empty:
        _empty('try another outlet.')
        return
    summary = (
        rules.groupby('rule')[['anchor_fpr', 'tpr_all', 'tpr_frontier']]
        .mean()
        .sort_values('tpr_frontier', ascending=False)
    )
    summary = 100 * summary
    summary.insert(0, 'rule', [RULE_LABEL.get(name, name) for name in summary.index])
    st.dataframe(
        summary,
        width='stretch',
        hide_index=True,
        column_config={
            'rule': st.column_config.TextColumn('Flag an article when'),
            'anchor_fpr': st.column_config.NumberColumn('Human flagged', format='%.1f%%'),
            'tpr_all': st.column_config.NumberColumn('AI caught', format='%.0f%%'),
            'tpr_frontier': st.column_config.NumberColumn(
                'GPT-4o caught', format='%.1f%%'
            ),
        },
    )
    st.caption(
        f'Averaged over the selected outlets at a {filters.fpr_target:.0%} target. The '
        'three are Binoculars, Fast-DetectGPT and Perplexity, and the report uses “two '
        'of three agree”. The RADAR version swaps it in for Perplexity. Every rule does '
        'worse on GPT-4o, and the two that need agreement miss almost all of it. The '
        'rules that catch more also flag more human articles.'
    )


def panel_sanity(sanity: pd.DataFrame, filters: Filters) -> None:
    """Check the thresholds on articles from before ChatGPT.

    Args:
        sanity (pd.DataFrame): The sanity table, already filtered.
        filters (Filters): The active filter state.

    """
    if sanity.empty:
        _empty('try another outlet.')
        return
    rows = sanity.set_index('outlet').reindex(filters.outlets)
    st.dataframe(
        pd.DataFrame(
            {
                'Outlet': theming.label_outlets(list(rows.index)),
                'Main set, before ChatGPT': 100 * rows['pre_detected'].to_numpy(),
                'Set used for calibration': 100 * rows['ensemble_fpr_anchor'].to_numpy(),
            }
        ),
        width='stretch',
        hide_index=True,
        column_config={
            name: st.column_config.NumberColumn(name, format='%.2f%%')
            for name in ('Main set, before ChatGPT', 'Set used for calibration')
        },
    )
    if (rows['pre_detected'] < filters.fpr_target).all():
        st.caption(
            'The share of human articles flagged. Any article flagged from before '
            'ChatGPT is counted as a mistake. Every '
            f'outlet shown is under the {filters.fpr_target:.0%} target, so the '
            'thresholds held up on articles they were not set on.'
        )


# ---------- DETECTOR LIMITS ----------
def recall_by_generator(fpr_target: float) -> pd.DataFrame | None:
    """Return how much of each model's writing the ensemble and the classifier catch.

    Args:
        fpr_target (float): Calibration false-positive target for the ensemble. The
            classifier has one fixed threshold, so its figures do not move.

    Returns:
        pd.DataFrame | None: Columns ``row``, ``series`` and ``value``, oldest model
        first, or ``None`` when either table is absent.

    """
    ensemble, classifier = read(ENSEMBLE_RECALL), read(CLASSIFIER_REPORT)
    if ensemble is None or classifier is None:
        return None
    ensemble = ensemble[
        (ensemble['detector'] == 'ensemble_majority')
        & (ensemble['outlet'] == '(all)')
        & (ensemble['fpr_target'] == fpr_target)
    ].set_index('model')['tpr']
    classifier = classifier[classifier['model'] == 'tfidf'].set_index('scope')['rate']
    return pd.DataFrame(
        [
            {'row': label, 'series': series, 'value': value}
            for model, label in theming.GENERATOR_LABEL.items()
            for series, value in (
                (ENSEMBLE, ensemble[model]),
                (CLASSIFIER, classifier[f'recall:{model}']),
            )
        ]
    )


def draw_recall_by_generator(fpr_target: float) -> None:
    """Draw the ensemble against the classifier, one pair of bars per model.

    Args:
        fpr_target (float): Calibration false-positive target for the ensemble.

    """
    recall = recall_by_generator(fpr_target)
    if recall is None:
        st.info('The results by model are not available.')
        return
    shade = theming.ink()
    charts.bars(
        recall,
        {ENSEMBLE: shade['neutral'], CLASSIFIER: shade['accent']},
        x_title='AI articles caught',
    )


def panel_recall(filters: Filters) -> None:
    """Show which models' writing the detectors and the classifier catch.

    Args:
        filters (Filters): The active filter state.

    """
    draw_recall_by_generator(filters.fpr_target)
    classifier, prevalence = read(CLASSIFIER_REPORT), read(PREVALENCE)
    note = (
        'The detector ensemble flags an article when two of Fast-DetectGPT, Binoculars '
        'and Perplexity agree. '
    )
    if classifier is not None:
        fixed = classifier[classifier['model'] == 'tfidf'].set_index('scope')['rate']
        note += (
            'The classifier wrongly flags '
            f'{fixed["false_positive_rate:anchor"]:.1%} of human articles here. '
        )
    if prevalence is not None:
        strict = prevalence[
            (prevalence['scope'] == 'tpr') & (prevalence['fpr_target'] == STRICT_FPR)
        ]
        caught = (strict['value'] * strict['n']).groupby(strict['generator']).sum()
        caught /= strict.groupby('generator')['n'].sum()
        note += (
            f'Held to {STRICT_FPR:.0%}, it catches {caught["gpt-4.1"]:.0%} of '
            f'GPT-4.1 and {caught["claude-opus-4-6"]:.0%} of Claude Opus.'
        )
    st.caption(note)


def panel_inversion(calibration: pd.DataFrame, filters: Filters) -> None:
    """Show each detector against each model in the public AI dataset.

    Args:
        calibration (pd.DataFrame): The calibration report, already filtered.
        filters (Filters): The active filter state.

    """
    columns = [column for column in calibration.columns if column.startswith('tpr_')]
    if not columns or calibration.empty:
        _empty('try another detector or outlet.')
        return
    means = calibration.groupby('detector')[columns].mean()
    means = means.reindex([d for d in filters.ordered_detectors() if d in means.index])
    means.index = [theming.DETECTOR_LABEL[name] for name in means.index]
    means.columns = [
        PUBLIC_MODEL_LABEL.get(column.removeprefix('tpr_'), column.removeprefix('tpr_'))
        for column in means.columns
    ]
    charts.heatmap(means, x_title='Model', value_title='AI caught')
    st.caption(
        'Tested on a public set of AI articles in a New York Times style, averaged over '
        'the selected outlets. GPT-4o is the hardest for every detector, and '
        'Fast-DetectGPT and Binoculars miss almost all of it.'
    )


# ---------- GENERATION ----------
def panel_ladder(filters: Filters) -> None:
    """List the models that wrote the test articles and how many each wrote.

    Args:
        filters (Filters): The active filter state.

    """
    parts = [
        frame
        for frame in (
            read(GENERATED_IRISH, LADDER_COLUMNS),
            read(GENERATED_FRONTIER, LADDER_COLUMNS),
        )
        if frame is not None
    ]
    if not parts:
        st.info('The test articles are not available.')
        return
    generated = pd.concat(parts, ignore_index=True)
    generated = generated[generated['outlet'].isin(filters.outlets)]
    grid = generated.pivot_table(
        index='model', columns='outlet', aggfunc='size', fill_value=0
    )
    grid = grid.reindex([m for m in theming.GENERATOR_LABEL if m in grid.index])
    grid = grid[[o for o in theming.OUTLETS if o in grid.columns]]
    grid.columns = theming.label_outlets(list(grid.columns))
    grid['Total'] = grid.sum(axis=1)
    grid.insert(0, 'Kind', [GENERATOR_GROUPS[name] for name in grid.index])
    grid.index = pd.Index(
        [theming.GENERATOR_LABEL[name] for name in grid.index], name='Model'
    )
    st.dataframe(grid, width='stretch')
    st.caption(
        f'{len(generated):,} articles, written from real headlines from the four '
        'outlets. The aim was 150 per outlet from each model, and a few are missing.'
    )


# ---------- CLASSIFIER ----------
CLASSIFIER_TARGET_F1: Final = 0.85
CLASSIFIER_LABEL: Final = {'tfidf': 'TF-IDF', 'frozen': 'DistilBERT'}
GENERATOR_GROUPS: Final = {
    'gpt2-large': 'Base',
    'gptneo-1.3b': 'Base',
    'llama2-7b': 'Instruction-tuned',
    'mistral-7b': 'Instruction-tuned',
    'qwen2.5-7b': 'Instruction-tuned',
    'gpt-4.1': 'Frontier',
    'claude-opus-4-6': 'Frontier',
}


def panel_classifier(report: pd.DataFrame) -> None:
    """Show how well the trained classifiers do.

    Args:
        report (pd.DataFrame): ``crossval_report.csv``.

    """
    chosen = (
        st.segmented_control(
            'Classifier',
            list(CLASSIFIER_LABEL),
            default='tfidf',
            format_func=lambda name: CLASSIFIER_LABEL[name],
            key='classifier_model',
            help='The results by outlet and year use TF-IDF, which makes fewer mistakes '
            'on human articles.',
        )
        or 'tfidf'
    )
    report = report[report['model'] == chosen].set_index('scope')
    overall = report.loc['overall']
    wrong = float(report.loc['false_positive_rate:anchor', 'rate'])
    columns = st.columns(4)
    columns[0].metric('F1 score', f'{overall["rate"]:.2f}')
    columns[1].metric('AI caught', f'{overall["recall"]:.0%}')
    columns[2].metric('Flags that were AI', f'{overall["precision"]:.0%}')
    columns[3].metric('Human wrongly flagged', f'{wrong:.1%}')
    st.caption(
        f'The target set in the project proposal was an F1 score of '
        f'{CLASSIFIER_TARGET_F1}. Tested on articles held back from training, half human '
        'and half AI.'
    )

    st.subheader('AI articles caught, by the model that wrote them')
    rows = report[report.index.str.startswith('recall:')].copy()
    rows['model'] = rows.index.str.removeprefix('recall:')
    rows = rows.set_index('model').reindex(list(theming.GENERATOR_LABEL))
    series = CLASSIFIER_LABEL[chosen]
    charts.bars(
        pd.DataFrame(
            {
                'row': [theming.GENERATOR_LABEL[name] for name in rows.index],
                'series': series,
                'value': rows['rate'].to_numpy(),
                'low': rows['ci_low'].to_numpy(),
                'high': rows['ci_high'].to_numpy(),
            }
        ),
        {series: theming.ink()['accent']},
        x_title='AI articles caught',
        grouped=False,
    )
    st.caption(
        'The thin lines are 95% intervals. Llama 2, Mistral and Qwen are the easiest to '
        'catch. The two oldest models, which the ready-made detectors catch well, are '
        'the hardest here.'
        if chosen == 'tfidf'
        else 'The thin lines are 95% intervals. Llama 2, Mistral and Qwen are the '
        'easiest to catch.'
    )
    st.info(
        f'About one in {round(1 / wrong)} human articles is wrongly flagged. The '
        'classifier was trained on Irish news and seven models, so it is not a '
        'general-purpose AI detector and should not be used to judge a single article.'
    )


# ---------- TIME SERIES ----------
def panel_score_over_time(scored: pd.DataFrame) -> None:
    """Plot the median detector score per outlet and quarter, from the scored corpus.

    Args:
        scored (pd.DataFrame): The scored corpus metadata, already filtered.

    """
    detector = st.selectbox(
        'Detector',
        theming.ALL_DETECTORS,
        format_func=theming.DETECTOR_LABEL.get,
        key='time_series_detector',
    )
    frame = scored[['outlet', 'published_date', f'{detector}_score']].dropna()
    if frame.empty:
        _empty('no articles match them.')
        return
    dates = pd.to_datetime(frame['published_date'], errors='coerce')
    quarter = dates.dt.to_period('Q').dt.to_timestamp().rename('x')
    series = frame['outlet'].map(theming.OUTLET_LABEL).rename('series')
    medians = frame[f'{detector}_score'].groupby([quarter, series]).median()
    colours = theming.palette()
    labels = theming.OUTLET_LABEL
    charts.lines(
        medians.rename('y').reset_index(),
        {labels[outlet]: colours[outlet] for outlet in theming.OUTLETS},
        y_title=f'median {theming.DETECTOR_LABEL[detector]} score',
        fmt='.2f',
        axis_fmt='~g',
        dashed=[labels[o] for o in theming.OUTLETS if theming.CATEGORY[o] == 'legacy'],
    )
    st.caption(
        'One point per quarter. Higher means more AI-like to that detector. The scores '
        'are not percentages, and one detector cannot be compared with another.'
    )


# ---------- PAGES ----------
def page_results(filters: Filters) -> None:
    """Render the effect-size page.

    Args:
        filters (Filters): The active filter state.

    """
    effects = read(PRIMARY_EFFECTS)
    if effects is None:
        st.info('The effect sizes are not available.')
        return
    spanning = filters.by_outlet(filters.by_detector(effects))

    st.subheader('The main test, set in advance')
    panel_primary(effects)
    st.subheader('Every detector, before and after ChatGPT')
    panel_forest(filters.by_period(spanning))
    st.subheader('By article length')
    panel_bands(spanning, filters)
    st.subheader('Year by year')
    panel_year_trend(spanning, filters)
    panel_did(spanning, filters)
    st.subheader('Each outlet against its own writing before ChatGPT')
    panel_outlet_trend(spanning, filters)


def page_limits(filters: Filters) -> None:
    """Render the page on what the detectors can and cannot catch.

    Args:
        filters (Filters): The active filter state.

    """
    st.subheader('AI articles caught, by the model that wrote them')
    panel_recall(filters)
    calibration = read(CALIBRATION_REPORT)
    if calibration is not None:
        st.subheader('Each detector by itself')
        panel_inversion(filters.pipeline(calibration), filters)


def page_calibration(filters: Filters) -> None:
    """Render the calibration page: thresholds, article length, combination rules.

    Args:
        filters (Filters): The active filter state.

    """
    calibration = read(CALIBRATION_REPORT)
    if calibration is not None:
        st.subheader('The threshold for each outlet')
        panel_thresholds(filters.pipeline(calibration), filters)
    sanity = read_for_fpr(SANITY_STEM, filters)
    if sanity is not None:
        st.subheader('Do the thresholds hold on articles from before ChatGPT?')
        panel_sanity(filters.pipeline(sanity), filters)
    bands = read(BAND_TPR)
    if bands is not None:
        st.subheader('AI articles caught, by article length')
        panel_band_tpr(filters.pipeline(bands), filters)
    rules = read_for_fpr(RULES_STEM, filters)
    if rules is not None:
        st.subheader('Ways of combining the detectors')
        panel_rules(filters.pipeline(rules), filters)


def page_generation(filters: Filters) -> None:
    """Render the test-article page.

    Args:
        filters (Filters): The active filter state.

    """
    panel_ladder(filters)


def page_classifier(_filters: Filters) -> None:
    """Render the trained-classifier page.

    Args:
        _filters (Filters): Unused: the report has no outlet, period or detector.

    """
    report = read(CLASSIFIER_REPORT)
    if report is None:
        st.info('The classifier results are not available.')
        return
    panel_classifier(report)


def page_time_series(scored: pd.DataFrame, _filters: Filters) -> None:
    """Render the time-series page.

    Args:
        scored (pd.DataFrame): The filtered scored-corpus metadata.
        _filters (Filters): Unused: the corpus arrives already filtered.

    """
    panel_score_over_time(scored)
