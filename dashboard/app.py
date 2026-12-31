# ruff: noqa: RUF001  (minus signs are intentional in labels)
"""Streamlit dashboard: AI-likelihood over the Irish-news corpus."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple

import pandas as pd
import streamlit as st

# `streamlit run dashboard/app.py` puts dashboard/ on sys.path, not the repo root, so
# the package import below would fail. Both entry points -- that one and
# `python -m dashboard` -- work once the root is on the path.
if __package__ in {None, ''}:  # pragma: no cover - import-path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard import charts, divergence, filters, results, summary, theming
from dashboard.sources import source

if TYPE_CHECKING:
    from collections.abc import Callable

    from dashboard.filters import Filters

# ---------- DIRECTORIES ----------
SCORED = source('corpus_scored.csv')

CORPUS_ROWS: Final = 44_864
PER_CELL: Final = 5_608

# On a touch screen the table toolbar never hides, and it covers the heading above.
PHONE_STYLE: Final = (
    '<style>@media (max-width: 640px) '
    '{[data-testid="stElementToolbar"] {display: none;}}</style>'
)

DETECTOR_COLUMN: Final = {
    detector: f'{detector}_score' for detector in theming.ALL_DETECTORS
}

REQUIRED_COLUMNS: Final = (
    'article_id',
    'outlet',
    'published_date',
    'period',
    'category',
    'section',
    'word_count',
    'is_wire',
    *DETECTOR_COLUMN.values(),
)


# ---------- DATASET ----------
@st.cache_data(show_spinner='Loading scored corpus…')
def load() -> pd.DataFrame:
    """Load the scored corpus CSV (metadata and scores, no article bodies).

    Returns:
        pd.DataFrame: The scored corpus, or an empty frame with the expected columns
        when the file is absent.

    """
    if not SCORED.exists():
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS))
    # Read by name, so the byline and URL columns never reach the app.
    frame = pd.read_csv(SCORED, usecols=list(REQUIRED_COLUMNS))
    frame['word_count'] = pd.to_numeric(frame['word_count'], errors='coerce')
    frame['is_wire'] = pd.to_numeric(frame['is_wire'], errors='coerce').fillna(0)
    return frame


# ---------- CORPUS PAGES ----------
def _none_match() -> None:
    """Say that the filters leave no articles."""
    st.info('No articles match the current filters.', icon=':material/filter_alt_off:')


def page_overview(frame: pd.DataFrame, _filters: Filters) -> None:
    """Show how many articles there are, from when, and how long they are.

    Args:
        frame (pd.DataFrame): The filtered corpus.
        _filters (Filters): Unused: the corpus arrives already filtered.

    """
    if frame.empty:
        _none_match()
        return
    columns = st.columns(3)
    columns[0].metric('Articles', f'{len(frame):,}')
    columns[1].metric('Median words', f'{frame["word_count"].median():,.0f}')
    columns[2].metric('Wire copy', f'{frame["is_wire"].mean():.0%}')

    st.subheader('Articles by year')
    years = frame['published_date'].str[:4].astype(int).rename('x')
    names = frame['outlet'].map(theming.OUTLET_LABEL).rename('series')
    counts = frame.groupby([years, names]).size().rename('y').reset_index()
    colours = theming.palette()
    labels = theming.OUTLET_LABEL
    charts.lines(
        counts,
        {labels[outlet]: colours[outlet] for outlet in theming.OUTLETS},
        y_title='articles',
        fmt=',',
        axis_fmt=',.0f',
        dashed=[labels[o] for o in theming.OUTLETS if theming.CATEGORY[o] == 'legacy'],
    )
    st.caption(
        f'The full set is {CORPUS_ROWS:,} articles: {PER_CELL:,} from each outlet before '
        'ChatGPT and the same number after. 2026 runs to the start of June. Gript has '
        'few articles from 2019, so more of its earlier half comes from 2022.'
    )
    st.subheader('Article length')
    charts.boxes(frame, 'word_count', y_title='words', fmt=',.0f', axis_fmt=',.0f')


def page_detectors(frame: pd.DataFrame, _filters: Filters) -> None:
    """Show the raw score distributions for one detector.

    Args:
        frame (pd.DataFrame): The filtered corpus.
        _filters (Filters): Unused: the corpus arrives already filtered.

    """
    detector = st.selectbox(
        'Detector',
        theming.ALL_DETECTORS,
        format_func=theming.DETECTOR_LABEL.get,
        key='explorer_detector',
    )
    if frame.empty:
        _none_match()
        return
    if detector == 'radar':
        st.warning(
            'RADAR was left out of the reported results. It does worse than chance on '
            "The Liberal's human articles (AUC 0.43), because it scores short articles "
            'as AI. Raise the minimum word count to about 300 and its high scores for '
            'The Liberal before ChatGPT drop away.'
        )
    charts.boxes(
        frame, DETECTOR_COLUMN[detector], y_title='score', fmt='.2f', axis_fmt='~g'
    )
    st.caption(
        'Higher means more AI-like to that detector. The scores are not percentages, and '
        'one detector cannot be compared with another.'
    )


def page_comparison(frame: pd.DataFrame, filters: Filters) -> None:
    """Show median scores for the two groups of outlets.

    Args:
        frame (pd.DataFrame): The filtered corpus.
        filters (Filters): The active filter state.

    """
    if frame.empty:
        _none_match()
        return
    detectors = filters.ordered_detectors()
    grouped = frame.groupby(['category', 'period'])
    table = grouped[[DETECTOR_COLUMN[detector] for detector in detectors]].median()
    table.columns = [theming.DETECTOR_LABEL[detector] for detector in detectors]
    table['Articles'] = grouped.size()
    order = [
        (category, period)
        for category in dict.fromkeys(theming.CATEGORY.values())
        for period in theming.PERIOD_LABEL
        if (category, period) in table.index
    ]
    table = table.reindex(order).reset_index()
    table['category'] = table['category'].map(theming.CATEGORY_LABEL)
    table['period'] = table['period'].map(theming.PERIOD_LABEL)
    st.dataframe(
        table,
        width='stretch',
        hide_index=True,
        column_config={
            'category': 'Outlets',
            'period': 'Period',
            'Articles': st.column_config.NumberColumn(format='localized'),
            **{
                theming.DETECTOR_LABEL[detector]: st.column_config.NumberColumn(
                    format='%.3f'
                )
                for detector in detectors
            },
        },
    )
    st.caption(
        'Median raw scores, where higher means more AI-like. This is a summary and not a '
        'test. The test is on the Effect sizes page.'
    )


def page_articles(frame: pd.DataFrame, filters: Filters) -> None:
    """Show one row per article: metadata and scores only.

    Args:
        frame (pd.DataFrame): The filtered corpus.
        filters (Filters): The active filter state.

    """
    detectors = filters.ordered_detectors()
    show = pd.DataFrame(
        {
            'id': frame['article_id'],
            'Outlet': frame['outlet'].map(theming.OUTLET_LABEL),
            'Published': pd.to_datetime(frame['published_date'], errors='coerce'),
            'Section': frame['section'].str.replace('|', ', ', regex=False),
            'Words': frame['word_count'],
            'Wire copy': frame['is_wire'].astype(bool),
            **{
                theming.DETECTOR_LABEL[detector]: frame[DETECTOR_COLUMN[detector]]
                for detector in detectors
            },
        }
    )
    st.caption(
        f'{len(show):,} articles. Click a column heading to sort. No article text or '
        'author name is stored in this app.'
    )
    st.dataframe(
        show,
        width='stretch',
        hide_index=True,
        height=560,
        column_config={
            'id': st.column_config.NumberColumn(format='%d'),
            'Published': st.column_config.DateColumn(format='D MMM YYYY'),
            'Words': st.column_config.NumberColumn(format='localized'),
            **{
                theming.DETECTOR_LABEL[detector]: st.column_config.NumberColumn(
                    format='%.3f'
                )
                for detector in detectors
            },
        },
    )


# ---------- FRAME ----------
class PageSpec(NamedTuple):
    """One page: where it sits, what draws it, and which filters it answers to.

    Attributes:
        section (str): Sidebar heading.
        draw (Callable[..., None]): The page function.
        title (str): Page name, in the sidebar and as the heading.
        icon (str): Sidebar icon.
        url (str): URL path.
        intro (str): One or two sentences under the heading.
        controls (tuple[str, ...]): Names from ``filters.CONTROLS``.
        needs_corpus (bool): Whether the page takes the filtered corpus.

    """

    section: str
    draw: Callable[..., None]
    title: str
    icon: str
    url: str
    intro: str
    controls: tuple[str, ...] = ()
    needs_corpus: bool = False


CORPUS_CONTROLS: Final = ('outlets', 'period', 'min_words', 'drop_wire')

PAGE_TABLE: Final = (
    PageSpec(
        'Findings',
        divergence.page_divergence,
        'Divergence',
        ':material/trending_up:',
        'divergence',
        "How far each outlet has moved from its own 2019 writing, by the project's "
        'trained classifier.',
        ('outlets', 'fpr'),
    ),
    PageSpec(
        'Findings',
        results.page_limits,
        'Detector limits',
        ':material/visibility_off:',
        'detector-limits',
        'Which AI models the detectors can and cannot catch. A low flag rate can mean a '
        'blind detector and not a human newsroom.',
        ('outlets', 'detectors', 'fpr'),
    ),
    PageSpec(
        'Findings',
        results.page_results,
        'Effect sizes',
        ':material/compare_arrows:',
        'effect-sizes',
        'Do The Liberal and Gript score as more AI-like than RTÉ and the Irish '
        "Examiner? Cliff's δ runs from −1 to +1, and 0 means the two groups score alike.",
        ('outlets', 'period', 'detectors'),
    ),
    PageSpec(
        'Articles',
        page_overview,
        'Overview',
        ':material/dataset:',
        'overview',
        'What the study is built on: how many articles, from when, and how long.',
        CORPUS_CONTROLS,
        needs_corpus=True,
    ),
    PageSpec(
        'Articles',
        page_detectors,
        'Detector scores',
        ':material/insights:',
        'detector-scores',
        'The raw scores from each ready-made detector.',
        CORPUS_CONTROLS,
        needs_corpus=True,
    ),
    PageSpec(
        'Articles',
        results.page_time_series,
        'Over time',
        ':material/timeline:',
        'over-time',
        "How each outlet's typical detector score moves from 2019 to 2026.",
        CORPUS_CONTROLS,
        needs_corpus=True,
    ),
    PageSpec(
        'Articles',
        page_comparison,
        'Raw comparison',
        ':material/balance:',
        'raw-comparison',
        'Typical scores for the two groups of outlets, side by side.',
        ('outlets', 'period', 'detectors', 'min_words', 'drop_wire'),
        needs_corpus=True,
    ),
    PageSpec(
        'Articles',
        page_articles,
        'Article table',
        ':material/table_rows:',
        'articles',
        'Every article in the study, with its details and scores.',
        ('outlets', 'period', 'detectors', 'min_words', 'drop_wire'),
        needs_corpus=True,
    ),
    PageSpec(
        'Method',
        results.page_calibration,
        'Calibration',
        ':material/tune:',
        'calibration',
        'How the point at which an article is flagged was set, and how well it holds.',
        ('outlets', 'detectors', 'fpr'),
    ),
    PageSpec(
        'Method',
        results.page_generation,
        'Generation ladder',
        ':material/science:',
        'generation',
        'The AI articles written for this project to test the detectors, from GPT-2 to '
        'Claude Opus.',
        ('outlets',),
    ),
    PageSpec(
        'Method',
        results.page_classifier,
        'Classifier',
        ':material/model_training:',
        'classifier',
        'How well a simple model does after training on the AI articles written '
        'for this project.',
    ),
)


def _bind(spec: PageSpec) -> Callable[[], None]:
    """Wrap a page so ``st.navigation`` can call it with no arguments.

    Args:
        spec (PageSpec): The page.

    Returns:
        Callable[[], None]: A function that draws the page with its filters.

    """

    def run() -> None:
        st.title(spec.title)
        st.markdown(spec.intro)
        active = filters.render(spec.controls)
        if spec.needs_corpus:
            spec.draw(active.corpus(load()), active)
        else:
            spec.draw(active)

    return run


def main() -> None:
    """Run the dashboard: frame, navigation and the chosen page."""
    st.set_page_config(
        page_title='AI-generated content in Irish news',
        page_icon=':material/newspaper:',
        layout='centered',
        initial_sidebar_state='auto',
    )
    st.html(PHONE_STYLE)
    pages = {
        spec.url: st.Page(
            _bind(spec), title=spec.title, icon=spec.icon, url_path=spec.url
        )
        for spec in PAGE_TABLE
    }
    home = st.Page(
        lambda: summary.page_summary(pages),
        title='Summary',
        icon=':material/home:',
        url_path='summary',
        default=True,
    )
    tree = {'': [home]}
    for spec in PAGE_TABLE:
        tree.setdefault(spec.section, []).append(pages[spec.url])
    st.navigation(tree, expanded=True).run()


if __name__ == '__main__':
    main()
