# ruff: noqa: RUF001  (en dashes are intentional in labels)
"""Shared vocabulary and colours for every dashboard panel."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import streamlit as st

if TYPE_CHECKING:
    from collections.abc import Iterator

# ---------- VOCABULARY ----------
OUTLETS: Final = ('rte', 'irish_examiner', 'the_liberal', 'gript')
OUTLET_LABEL: Final = {
    'rte': 'RTÉ',
    'irish_examiner': 'Irish Examiner',
    'the_liberal': 'The Liberal',
    'gript': 'Gript',
}
CATEGORY: Final = {
    'rte': 'legacy',
    'irish_examiner': 'legacy',
    'the_liberal': 'counter-consensus',
    'gript': 'counter-consensus',
}
PERIOD_LABEL: Final = {'pre': 'Before ChatGPT', 'post': 'After ChatGPT'}
CHATGPT_RELEASE: Final = '2022-11-30'
CATEGORY_LABEL: Final = {
    'legacy': 'RTÉ and Irish Examiner',
    'counter-consensus': 'The Liberal and Gript',
}

# Report-figure hues (light) and their lightened dark-ground counterparts.
PALETTE_LIGHT: Final = {
    'rte': '#449fab',
    'irish_examiner': '#f05a22',
    'the_liberal': '#1d72bd',
    'gript': '#df4949',
}
# These four stay distinct under the common kinds of colour blindness.
PALETTE_DARK: Final = {
    'rte': '#2cb0b0',
    'irish_examiner': '#d98a1e',
    'the_liberal': '#4488e8',
    'gript': '#ec4a6e',
}

REPORTED_DETECTORS: Final = ('fastdetectgpt', 'binoculars', 'perplexity')
ALL_DETECTORS: Final = (*REPORTED_DETECTORS, 'radar')
DETECTOR_LABEL: Final = {
    'fastdetectgpt': 'Fast-DetectGPT',
    'binoculars': 'Binoculars',
    'perplexity': 'Perplexity',
    'radar': 'RADAR',
}
DETECTOR_COLOUR_LIGHT: Final = {
    'fastdetectgpt': '#2474b5',
    'binoculars': '#b5651d',
    'perplexity': '#16a085',
    'radar': '#95a5a6',
}
DETECTOR_COLOUR_DARK: Final = {
    'fastdetectgpt': '#3a96e0',
    'binoculars': '#d98324',
    'perplexity': '#1fa97c',
    'radar': '#8b95a3',
}

# The seven models that wrote the test articles, oldest first.
GENERATOR_LABEL: Final = {
    'gpt2-large': 'GPT-2 (2019)',
    'gptneo-1.3b': 'GPT-Neo (2021)',
    'llama2-7b': 'Llama 2 (2023)',
    'mistral-7b': 'Mistral (2023)',
    'qwen2.5-7b': 'Qwen 2.5 (2024)',
    'gpt-4.1': 'GPT-4.1 (2025)',
    'claude-opus-4-6': 'Claude Opus (2026)',
}

BAND_LABEL: Final = {
    '0-150': 'Under 150 words',
    '150-300': '150–300 words',
    '300-600': '300–600 words',
    '600-inf': 'Over 600 words',
}

MATERIALITY: Final = 0.15
FPR_TARGETS: Final = (0.01, 0.05)

_INK_DARK: Final = {
    'text': '#e6edf3',
    'muted': '#9aa7b8',
    'grid': '#2b323f',
    'axis': '#3a4353',
    'accent': '#4aa3df',
    'warn': '#e06c6c',
    'neutral': '#6b7789',
}
_INK_LIGHT: Final = {
    'text': '#1c2833',
    'muted': '#5b6b7d',
    'grid': '#e2e6eb',
    'axis': '#98a2ad',
    'accent': '#1d72bd',
    'warn': '#c0392b',
    'neutral': '#bdc3c7',
}


# ---------- THEME RESOLUTION ----------
def is_dark() -> bool:
    """Report whether the viewer is currently on the dark theme.

    Returns:
        bool: ``True`` when the active theme is dark.

    """
    # A locked theme wins: on first load the browser reports the viewer's OS setting,
    # which put dark ink on the dark ground for anyone in light mode.
    base = st.get_option('theme.base')
    if base:
        return base != 'light'
    try:
        return st.context.theme.type != 'light'
    except (AttributeError, RuntimeError):
        return True


def palette() -> dict[str, str]:
    """Return the outlet colour map for the active theme.

    Returns:
        dict[str, str]: Outlet slug to hex colour.

    """
    return PALETTE_DARK if is_dark() else PALETTE_LIGHT


def detector_colours() -> dict[str, str]:
    """Return the detector colour map for the active theme.

    Returns:
        dict[str, str]: Detector slug to hex colour.

    """
    return DETECTOR_COLOUR_DARK if is_dark() else DETECTOR_COLOUR_LIGHT


def ink() -> dict[str, str]:
    """Return the semantic chart colours for the active theme.

    Returns:
        dict[str, str]: Role name (``text``, ``muted``, ``grid``, ``axis``,
        ``accent``, ``warn``, ``neutral``) to hex colour.

    """
    return _INK_DARK if is_dark() else _INK_LIGHT


def label_outlets(names: Iterator[str] | list[str]) -> list[str]:
    """Map outlet slugs to display names, passing unknown values through.

    Args:
        names (Iterator[str] | list[str]): Outlet slugs.

    Returns:
        list[str]: Display names.

    """
    return [OUTLET_LABEL.get(name, name) for name in names]
