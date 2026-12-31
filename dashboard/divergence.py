# ruff: noqa: RUF001  (en dashes and minus signs are intentional in labels)
"""Divergence page: trajectory, length control, drift control, step test, production."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pandas as pd
import streamlit as st

from dashboard import charts, theming
from dashboard.sources import source

if TYPE_CHECKING:
    from pathlib import Path

    from dashboard.filters import Filters

PREVALENCE = source('classify/corpus_prevalence_report.csv')
PRODUCTION = source('detection/production_evidence.csv')

THIN_CELL: Final = 100
LAST_YEAR: Final = 2026


@st.cache_data(show_spinner=False)
def _load(path: Path) -> pd.DataFrame | None:
    """Return a CSV as a frame, or ``None`` if absent.

    Args:
        path (Path): File to read.

    Returns:
        pd.DataFrame | None: The table, or ``None``.

    """
    return pd.read_csv(path) if path.exists() else None


def _years(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the rows whose ``year`` is a calendar year, typed as an int.

    Args:
        frame (pd.DataFrame): Rows from the prevalence report.

    Returns:
        pd.DataFrame: The calendar-year rows, with an integer ``year``.

    """
    out = frame.copy()
    out['year'] = pd.to_numeric(out['year'], errors='coerce')
    return out.dropna(subset=['year']).astype({'year': int})


def _scope(report: pd.DataFrame, scope: str, filters: Filters) -> pd.DataFrame:
    """Select one scope from the prevalence report, honouring the sidebar.

    Args:
        report (pd.DataFrame): ``corpus_prevalence_report.csv``.
        scope (str): The scope to select.
        filters (Filters): The active filter state.

    Returns:
        pd.DataFrame: The selected rows.

    """
    rows = report[
        (report['scope'] == scope) & (report['fpr_target'] == filters.fpr_target)
    ]
    return rows[rows['outlet'].isin(filters.outlets)]


def yearly_flag_rates(fpr_target: float) -> pd.DataFrame | None:
    """Return the flag rate for every outlet and year.

    Args:
        fpr_target (float): The false-positive target the thresholds were set at.

    Returns:
        pd.DataFrame | None: Columns include ``outlet``, ``year`` and ``value``, or
        ``None`` when the table is absent.

    """
    report = _load(PREVALENCE)
    if report is None:
        return None
    rows = (report['scope'] == 'trajectory') & (report['fpr_target'] == fpr_target)
    return _years(report[rows])


def draw_years(rows: pd.DataFrame, y_title: str) -> None:
    """Draw one flag-rate line per outlet, with the legacy outlets dashed.

    Args:
        rows (pd.DataFrame): Calendar-year rows with ``outlet`` and ``value``.
        y_title (str): Y-axis title.

    """
    colours = theming.palette()
    labels = theming.OUTLET_LABEL
    charts.lines(
        pd.DataFrame(
            {
                'x': rows['year'],
                'y': rows['value'],
                'series': rows['outlet'].map(labels),
            }
        ),
        {labels[outlet]: colours[outlet] for outlet in theming.OUTLETS},
        y_title=y_title,
        fmt='.1%',
        axis_fmt='~%',
        dashed=[labels[o] for o in theming.OUTLETS if theming.CATEGORY[o] == 'legacy'],
    )


def panel_trajectory(report: pd.DataFrame, filters: Filters) -> None:
    """Plot each outlet's flag rate by year against a threshold fixed on 2019.

    Args:
        report (pd.DataFrame): ``corpus_prevalence_report.csv``.
        filters (Filters): The active filter state.

    """
    st.subheader("Articles flagged each year, against each outlet's own 2019 writing")
    st.caption(
        f"The bar is set so that {filters.fpr_target:.0%} of each outlet's 2019 articles "
        'are flagged, then every later year is held to that same bar. The legacy '
        'outlets are dashed.'
    )

    rows = _years(_scope(report, 'trajectory', filters))
    if rows.empty:
        st.info('The yearly flag rates are not available.')
        return
    draw_years(rows, 'articles flagged')
    st.caption(
        '**Read 2019 to 2022 first.** ChatGPT was not out yet, so movement there is the '
        "outlet's own change in style. RTÉ, the Irish Examiner and Gript are flat across "
        'those years. The Liberal was already rising.'
    )


def panel_trajectory_bands(report: pd.DataFrame, filters: Filters) -> None:
    """Repeat the trajectory inside fixed length bands, as a length control.

    Args:
        report (pd.DataFrame): ``corpus_prevalence_report.csv``.
        filters (Filters): The active filter state.

    """
    st.subheader('The same years, comparing articles of similar length')
    st.caption(
        'The Liberal and Gript also published longer articles over time, and length '
        "moves the classifier by itself. If length explained The Liberal's rise, its "
        'line would stay flat within each group. It still rises in the three groups '
        'up to 600 words. It has too few longer articles before 2024 to say.'
    )

    rows = _scope(report, 'trajectory_band', filters)
    bands = [band for band in theming.BAND_LABEL if band in set(rows['band'])]
    if not bands:
        st.info('The yearly flag rates by article length are not available.')
        return
    band = (
        st.segmented_control(
            'Article length',
            bands,
            default='300-600' if '300-600' in bands else bands[0],
            format_func=lambda name: theming.BAND_LABEL[name],
            key='divergence_band',
        )
        or bands[0]
    )
    cells = _years(rows[rows['band'] == band])
    if cells.empty:
        st.info('No articles of that length for the selected outlets.')
        return
    draw_years(cells, 'articles flagged')
    fewest = cells.groupby('outlet')['n'].min()
    thin = theming.label_outlets(list(fewest[fewest < THIN_CELL].index))
    if thin:
        st.caption(
            f'Fewer than {THIN_CELL} articles in at least one year for '
            f'{" and ".join(thin)}, so read those lines as a rough guide.'
        )


def panel_drift_control(report: pd.DataFrame, filters: Filters) -> None:
    """Show each outlet's fitted AI-free drift against its measured 2026 rate.

    Args:
        report (pd.DataFrame): ``corpus_prevalence_report.csv``.
        filters (Filters): The active filter state.

    """
    st.subheader("Is it more than each outlet's own drift?")
    st.caption(
        "Every outlet's style changes over time. This takes the change from 2019 to "
        '2022, carries it forward to 2026, and compares that with what was measured.'
    )

    slope = _scope(report, 'drift_slope', filters).set_index('outlet')['value']
    predicted = _scope(report, 'drift_extrapolated_2026', filters)
    predicted = predicted.set_index('outlet')['value'].clip(lower=0)
    trajectory = _years(_scope(report, 'trajectory', filters))
    latest = trajectory[trajectory['year'] == LAST_YEAR]
    actual = latest.set_index('outlet')['value']
    if slope.empty:
        st.info('The drift figures are not available.')
        return

    table = pd.DataFrame(
        {'drift': slope, 'predicted': predicted, 'actual': actual}
    ).sort_values('actual', ascending=False)
    table = 100 * table.assign(excess=table['actual'] - table['predicted'])
    table.insert(0, 'outlet', theming.label_outlets(list(table.index)))
    st.dataframe(
        table,
        hide_index=True,
        width='stretch',
        column_config={
            'outlet': 'Outlet',
            'drift': st.column_config.NumberColumn(
                'Drift a year, 2019–22', format='%+.2f pts'
            ),
            'predicted': st.column_config.NumberColumn(
                'Predicted 2026',
                format='%.1f%%',
                help='A line that falls below zero is shown as 0%.',
            ),
            'actual': st.column_config.NumberColumn('Measured 2026', format='%.1f%%'),
            'excess': st.column_config.NumberColumn(
                'Above prediction', format='%+.1f pts'
            ),
        },
    )
    st.caption(
        "Four yearly points per outlet is a short baseline, and Gript's 2019 point rests "
        'on fewer than 400 articles.'
    )

    placebo = _years(_scope(report, 'drift_placebo', filters))
    if placebo.empty:
        return
    with st.expander('Check: do the thresholds hold in years before ChatGPT?'):
        wide = placebo.pivot_table(index='outlet', columns='year', values='value')
        wide = wide.reindex([o for o in theming.OUTLETS if o in wide.index])
        wide.index = pd.Index(theming.label_outlets(list(wide.index)), name='Outlet')
        wide.columns = [str(year) for year in wide.columns]
        st.dataframe(
            100 * wide,
            width='stretch',
            column_config={
                year: st.column_config.NumberColumn(year, format='%.1f%%')
                for year in wide.columns
            },
        )
        worst = placebo.loc[placebo['value'].idxmax()]
        st.caption(
            'Thresholds are refitted on 2019 and 2020, then applied to 2021 and 2022. '
            f'Anything above the {filters.fpr_target:.0%} target is the error rate '
            'moving over time, not AI. The furthest off is '
            f'{theming.OUTLET_LABEL[worst["outlet"]]} in {worst["year"]}, at '
            f'{worst["value"]:.1%}. This is why the results are given as flag rates and '
            'not as shares of AI articles.'
        )


def panel_step(report: pd.DataFrame, filters: Filters) -> None:
    """Show year-on-year change, which separates a step from a ramp.

    Args:
        report (pd.DataFrame): ``corpus_prevalence_report.csv``.
        filters (Filters): The active filter state.

    """
    st.subheader('A sudden step or a steady rise?')
    rows = _years(_scope(report, 'trajectory', filters))
    if rows.empty:
        return
    wide = rows.pivot_table(index='outlet', columns='year', values='value')
    delta = 100 * wide.diff(axis=1).dropna(axis=1, how='all')
    delta = delta.reindex([o for o in theming.OUTLETS if o in delta.index])
    # Adding zero turns a rounded -0.0 into 0.0.
    delta = delta.round(1) + 0.0
    st.caption('Change in the flag rate from the year before, in percentage points.')
    shown = delta.copy()
    shown.index = pd.Index(theming.label_outlets(list(shown.index)), name='Outlet')
    shown.columns = [str(year) for year in shown.columns]
    st.dataframe(
        shown,
        width='stretch',
        column_config={
            year: st.column_config.NumberColumn(year, format='%+.1f')
            for year in shown.columns
        },
    )
    notes = []
    if 'the_liberal' in delta.index:
        moves = delta.loc['the_liberal']
        largest = moves.idxmax()
        before = moves[moves.index < largest].max()
        notes.append(
            f'**The Liberal** moves {moves[largest]:+.1f} points in {largest}. Its '
            f'largest change in any earlier year was {before:+.1f}.'
        )
    if 'gript' in delta.index:
        notes.append('**Gript** rises every year from 2023, with no single step.')
    if notes:
        st.caption(' '.join(notes))


def panel_production(production: pd.DataFrame, filters: Filters) -> None:
    """Show byline concentration and implied workload, without naming anyone.

    Args:
        production (pd.DataFrame): ``production_evidence.csv``.
        filters (Filters): The active filter state.

    """
    st.subheader('Bylines, length and output')
    st.caption(
        'Counted from publication records, with no AI detector involved. Nobody is '
        'named: the results are about the outlet.'
    )

    outlet = st.selectbox(
        'Outlet',
        filters.outlets,
        format_func=lambda slug: theming.OUTLET_LABEL[slug],
        key='prod_outlet',
    )
    rows = production[production['outlet'] == outlet].sort_values('year')
    if rows.empty:
        st.info('The byline and output figures are not available.')
        return

    # A year with no bylines at all is a gap in the data, not a single author.
    credited = rows['unattributed_share'] < 1
    display = pd.DataFrame(
        {
            'year': rows['year'].astype(str),
            'bylines': rows['n_bylines'].where(credited),
            'top_two': 100 * rows['top2_share'].where(credited),
            'words': rows['median_words'],
            'published': rows['published'],
        }
    )
    config = {
        'year': 'Year',
        'bylines': st.column_config.NumberColumn('Different bylines', format='%d'),
        'top_two': st.column_config.NumberColumn(
            'Share by the top two bylines', format='%.0f%%'
        ),
        'words': st.column_config.NumberColumn('Median words', format='%.0f'),
        'published': st.column_config.NumberColumn(
            'Articles published', format='localized'
        ),
    }
    if rows['implied_words_per_day'].notna().any():
        display['workload'] = rows['implied_words_per_day']
        config['workload'] = st.column_config.NumberColumn(
            'Words a day, busiest byline',
            format='localized',
            step=1,
            help='Estimated from the share of articles, the median length and the total '
            'published. Blank where the busiest byline is a desk, not a person.',
        )
    st.dataframe(display, hide_index=True, width='stretch', column_config=config)
    _production_note(outlet, rows)


def _production_note(outlet: str, rows: pd.DataFrame) -> None:
    """Say what the production table shows for one outlet.

    Args:
        outlet (str): Outlet slug.
        rows (pd.DataFrame): That outlet's rows, in year order.

    """
    first, last = rows.iloc[0], rows.iloc[-1]
    if outlet == 'the_liberal':
        st.info(
            f'Bylines fall from **{first.n_bylines} to {last.n_bylines}** and the median '
            f'article grows from **{first.median_words:.0f} to {last.median_words:.0f} '
            f'words**, which puts the busiest byline at about '
            f'**{last.implied_words_per_day:,.0f} words a day** in {last.year}. Length '
            'jumps in 2025, the same year the flag rate does.'
        )
    elif outlet == 'gript':
        recent = rows[~rows['top1_is_desk'].astype(bool)]
        workload = recent['implied_words_per_day']
        st.info(
            f'Steady since {recent.year.min()}: {recent.n_bylines.min()} to '
            f'{recent.n_bylines.max()} bylines a year, with the busiest at about '
            f'{workload.min():,.0f} to {workload.max():,.0f} words a day. **The rise in '
            "Gript's flag rate has no matching change here**, unlike The Liberal's."
        )
    else:
        note = (
            'The busiest byline is a desk, such as “RTÉ News” or “Digital Desk staff”, '
            'so words a day for one byline would describe a newsroom and is not shown.'
        )
        gap = rows.loc[rows['unattributed_share'] == 1, 'year']
        if not gap.empty:
            note += (
                f' The {gap.iloc[0]} articles were collected without their bylines, so '
                'that year is blank.'
            )
        st.caption(note)


def panel_caveat() -> None:
    """State plainly what the divergence finding does and does not establish."""
    with st.container(border=True):
        st.markdown('#### What this does and does not show')
        st.markdown(
            '- **It shows** which outlets changed and when. The Liberal and Gript move '
            'away from their own earlier writing. RTÉ and the Irish Examiner move far '
            'less.\n'
            '- **It does not show** the cause, or how many articles are AI. The '
            'classifier learned what human writing looks like from 2019 to 2022 '
            'articles, so how often it wrongly flags later human writing is unknown.\n'
            '- **One more limit:** GPT-3 was available from 2020, so writing from before '
            'ChatGPT was not certain to be free of AI. That would make any rise look '
            'smaller, not larger.'
        )


def page_divergence(filters: Filters) -> None:
    """Render the divergence page.

    Args:
        filters (Filters): The active filter state.

    """
    report = _load(PREVALENCE)
    production = _load(PRODUCTION)

    if report is None:
        st.info('The yearly flag rates are not available.')
    else:
        panel_trajectory(report, filters)
        panel_caveat()
        panel_trajectory_bands(report, filters)
        panel_drift_control(report, filters)
        panel_step(report, filters)
    if production is not None:
        panel_production(production, filters)
