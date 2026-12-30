"""One filter state for the whole app, and the rules for applying it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import streamlit as st

from dashboard import theming

if TYPE_CHECKING:
    import pandas as pd

AGGREGATE_OUTLETS: Final = frozenset({'(category)', 'all', ''})

PERIODS: Final = ('both', 'pre', 'post')
MAX_MIN_WORDS: Final = 1500


@dataclass(frozen=True)
class Filters:
    """The complete filter state for one script run.

    Attributes:
        outlets (tuple[str, ...]): Selected outlet slugs.
        period (str): ``both``, ``pre`` or ``post``.
        detectors (tuple[str, ...]): Selected detector slugs.
        fpr_target (float): Calibration false-positive target, 0.01 or 0.05.
        min_words (int): Minimum article length.
        drop_wire (bool): Whether agency (wire) copy is left out.

    """

    outlets: tuple[str, ...]
    period: str
    detectors: tuple[str, ...]
    fpr_target: float
    min_words: int
    drop_wire: bool

    # ---------- derived ----------
    @property
    def suffix(self) -> str:
        """Return the filename suffix for the selected false-positive target.

        Returns:
            str: ``fpr1`` or ``fpr5``.

        """
        return f'fpr{round(self.fpr_target * 100)}'

    @property
    def all_outlets(self) -> bool:
        """Report whether every outlet is selected.

        Returns:
            bool: ``True`` when the outlet filter is not narrowing anything.

        """
        return set(self.outlets) == set(theming.OUTLETS)

    # ---------- application ----------
    def by_outlet(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Keep the selected outlets, plus any aggregate rows.

        Args:
            frame (pd.DataFrame): Any table.

        Returns:
            pd.DataFrame: The table, narrowed if it has an ``outlet`` column.

        """
        if 'outlet' not in frame.columns:
            return frame
        outlet = frame['outlet'].fillna('')
        keep = outlet.isin(self.outlets) | outlet.isin(AGGREGATE_OUTLETS)
        return frame[keep]

    def by_period(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Keep the selected period, if one is selected and the table has periods.

        Args:
            frame (pd.DataFrame): Any table.

        Returns:
            pd.DataFrame: The table, narrowed if applicable.

        """
        if self.period == 'both' or 'period' not in frame.columns:
            return frame
        return frame[frame['period'] == self.period]

    def by_detector(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Keep the selected detectors, if the table is detector-keyed.

        Args:
            frame (pd.DataFrame): Any table.

        Returns:
            pd.DataFrame: The table, narrowed if it has a ``detector`` column.

        """
        if 'detector' not in frame.columns:
            return frame
        return frame[frame['detector'].isin(self.detectors)]

    def by_fpr(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Keep rows written at the selected false-positive target.

        Args:
            frame (pd.DataFrame): Any table.

        Returns:
            pd.DataFrame: The table, narrowed if it has an ``fpr_target`` column.

        """
        if 'fpr_target' not in frame.columns:
            return frame
        return frame[frame['fpr_target'] == self.fpr_target]

    def pipeline(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply every filter that a pre-computed pipeline table can honour.

        Args:
            frame (pd.DataFrame): A table written by the pipeline.

        Returns:
            pd.DataFrame: The narrowed table.

        """
        return self.by_fpr(self.by_detector(self.by_period(self.by_outlet(frame))))

    def corpus(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply the full filter set to the scored corpus.

        Args:
            frame (pd.DataFrame): ``corpus_scored.csv``.

        Returns:
            pd.DataFrame: The filtered corpus.

        """
        if frame.empty:
            return frame
        # Unfiltered viewers share the cached frame rather than each holding a copy.
        out = frame if self.all_outlets else frame[frame['outlet'].isin(self.outlets)]
        if self.min_words:
            out = out[out['word_count'] >= self.min_words]
        out = self.by_period(out)
        if self.drop_wire:
            out = out[out['is_wire'] == 0]
        return out

    def ordered_detectors(self) -> tuple[str, ...]:
        """Return the selected detectors in the canonical reporting order.

        Returns:
            tuple[str, ...]: Detector slugs.

        """
        return tuple(d for d in theming.ALL_DETECTORS if d in self.detectors)


# ---------- SIDEBAR ----------
# Every control, with the value it starts at. A page lists the ones it answers to.
DEFAULTS: Final = {
    'outlets': list(theming.OUTLETS),
    'period': 'both',
    'detectors': list(theming.REPORTED_DETECTORS),
    'fpr': 0.01,
    'min_words': 0,
    'drop_wire': False,
}
PERIOD_TEXT: Final = {'both': 'Both', 'pre': 'Before', 'post': 'After'}


def _draw_outlets() -> None:
    """Draw the outlet picker."""
    st.sidebar.multiselect(
        'Outlets',
        theming.OUTLETS,
        format_func=lambda slug: theming.OUTLET_LABEL[slug],
        key='f_outlets',
        placeholder='All four',
    )


def _draw_period() -> None:
    """Draw the before/after ChatGPT control."""
    st.sidebar.segmented_control(
        'Before or after ChatGPT',
        PERIODS,
        format_func=lambda name: PERIOD_TEXT[name],
        key='f_period',
        help='Split at the release on 30 November 2022.',
    )


def _draw_detectors() -> None:
    """Draw the detector picker."""
    st.sidebar.pills(
        'Detectors',
        theming.ALL_DETECTORS,
        selection_mode='multi',
        format_func=lambda slug: theming.DETECTOR_LABEL[slug],
        key='f_detectors',
        help='RADAR was scored but left out of the reported results, because it does '
        "worse than chance on The Liberal's human articles (AUC 0.43).",
    )


def _draw_fpr() -> None:
    """Draw the false-positive target control."""
    st.sidebar.segmented_control(
        'False-positive target',
        theming.FPR_TARGETS,
        format_func=lambda value: f'{value:.0%}',
        key='f_fpr',
        help='How many human articles each threshold is allowed to flag by mistake. '
        'The report uses 1%. At 5% more AI text is caught, and more human text is '
        'wrongly flagged.',
    )


def _draw_min_words() -> None:
    """Draw the minimum-length slider."""
    st.sidebar.slider('Minimum word count', 0, MAX_MIN_WORDS, step=50, key='f_min_words')


def _draw_wire() -> None:
    """Draw the wire-copy checkbox."""
    st.sidebar.checkbox(
        'Leave out wire copy',
        key='f_drop_wire',
        help='Wire copy is text supplied by a news agency, not written by the outlet.',
    )


CONTROLS: Final = {
    'outlets': _draw_outlets,
    'period': _draw_period,
    'detectors': _draw_detectors,
    'fpr': _draw_fpr,
    'min_words': _draw_min_words,
    'drop_wire': _draw_wire,
}


def _reset() -> None:
    """Put every control back to the value it starts at."""
    for name, value in DEFAULTS.items():
        st.session_state[f'f_{name}'] = value


def render(controls: tuple[str, ...]) -> Filters:
    """Draw the controls that affect the current page and return the filter state.

    Args:
        controls (tuple[str, ...]): Names from ``CONTROLS``, in the order to draw them.

    Returns:
        Filters: The filter state for this run. A control the page does not draw keeps
        its value for the pages that do, but does not narrow this one.

    """
    for name, value in DEFAULTS.items():
        key = f'f_{name}'
        # Writing the value back keeps it while its control is off the page.
        st.session_state[key] = st.session_state.get(key, value)

    if controls:
        st.sidebar.subheader('Filters')
        for name in controls:
            CONTROLS[name]()
        if any(st.session_state[f'f_{name}'] != DEFAULTS[name] for name in controls):
            st.sidebar.button('Reset filters', on_click=_reset, icon=':material/undo:')

    # An emptied control falls back to its default instead of blanking the page.
    state = {
        name: (st.session_state[f'f_{name}'] or value) if name in controls else value
        for name, value in DEFAULTS.items()
    }
    return Filters(
        outlets=tuple(o for o in theming.OUTLETS if o in state['outlets']),
        period=state['period'],
        detectors=tuple(state['detectors']),
        fpr_target=float(state['fpr']),
        min_words=int(state['min_words']),
        drop_wire=bool(state['drop_wire']),
    )
