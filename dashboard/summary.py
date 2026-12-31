# ruff: noqa: RUF001  (en dashes are intentional in labels)
"""The opening page: what the project asked, what it found, and what it cannot say."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import streamlit as st

from dashboard import divergence, results, theming

if TYPE_CHECKING:
    from collections.abc import Mapping

    from streamlit.navigation.page import StreamlitPage

# The figures in the report are at this false-positive target.
REPORT_FPR: Final = 0.01
REPOSITORY: Final = 'https://github.com/Ri-Dearg/eire-ai-analysis'
LINKEDIN: Final = 'https://www.linkedin.com/in/rp-sheridan/'

TERMS: Final = """
- **Flagged:** the article scored above the threshold for its outlet. It is a signal
  about many articles together, and not proof about any one of them.
- **False positive:** a human article that was flagged by mistake.
- **False-positive target:** how many of those a threshold allows. At 1%, one human
  article in 100.
- **Legacy outlets:** RTÉ and the Irish Examiner, which describe themselves as primary
  news providers.
- **Counter-consensus outlets:** The Liberal and Gript, which describe themselves as
  challenging the consensus those outlets set.
- **Detector:** a ready-made tool that scores how AI-like a text is. Four were used:
  Fast-DetectGPT, Binoculars, perplexity and RADAR.
- **Classifier:** a model trained for this project on AI articles written from Irish
  headlines.
- **Wire copy:** text supplied by a news agency.
"""


def _trajectory(pages: Mapping[str, StreamlitPage]) -> None:
    """Show the flag rate by outlet and year.

    Args:
        pages (Mapping[str, StreamlitPage]): URL path to page, for the links.

    """
    rates = divergence.yearly_flag_rates(REPORT_FPR)
    if rates is None:
        return
    st.subheader('One outlet stands apart')
    value = rates.set_index(['outlet', 'year'])['value']
    latest = value.xs(divergence.LAST_YEAR, level='year')
    legacy = max(latest['rte'], latest['irish_examiner'])
    st.markdown(
        'A classifier trained for this project flags articles that read like AI. It '
        f"flagged {value['the_liberal', 2021]:.1%} of The Liberal's articles from 2021 "
        f'and **{latest["the_liberal"]:.1%}** of those from 2026. Gript also rises, to '
        f'{latest["gript"]:.1%}. RTÉ and the Irish Examiner stay under '
        f'{legacy + 0.005:.0%}.'
    )
    divergence.draw_years(rates, 'articles flagged')
    st.caption(
        f'The bar for each outlet is set so that {REPORT_FPR:.0%} of its 2019 articles '
        'are flagged. The Liberal was already rising before ChatGPT, so some of its '
        'rise may be a change in style.'
    )
    st.page_link(pages['divergence'], label='See the checks behind this')


def _detectors(pages: Mapping[str, StreamlitPage]) -> None:
    """Show what the detectors catch, by the model that wrote the text.

    Args:
        pages (Mapping[str, StreamlitPage]): URL path to page, for the links.

    """
    recall = results.recall_by_generator(REPORT_FPR)
    if recall is None:
        return
    st.subheader('The ready-made detectors miss the newest AI')
    caught = recall.set_index(['series', 'row'])['value']
    model = theming.GENERATOR_LABEL['gpt-4.1']
    oldest = theming.GENERATOR_LABEL['gpt2-large']
    st.markdown(
        'Seven AI models were given real Irish headlines and asked to write the '
        f'articles. The detectors caught {caught[results.ENSEMBLE, oldest]:.0%} of the '
        'writing from a model released in 2019 and '
        f'**{caught[results.ENSEMBLE, model]:.1%}** of the writing from GPT-4.1. A '
        'simple classifier trained on those articles caught '
        f'{caught[results.CLASSIFIER, model]:.0%} of GPT-4.1. So a low detection rate '
        'says more about the detector than about the outlet.'
    )
    results.draw_recall_by_generator(REPORT_FPR)
    st.page_link(pages['detector-limits'], label='See each detector')


def page_summary(pages: Mapping[str, StreamlitPage]) -> None:
    """Render the opening page.

    Args:
        pages (Mapping[str, StreamlitPage]): URL path to page, for the links.

    """
    st.title('AI-generated content in Irish news')
    st.markdown(
        'Which Irish news sites are using AI, and for what? Irish news has no measure of '
        'how much AI-generated content it carries, and disclosure is unregulated. This '
        'project looks at four outlets: RTÉ, the Irish Examiner, The Liberal and Gript.'
    )
    columns = st.columns(3)
    columns[0].metric('Articles studied', '44,864')
    columns[1].metric('Years covered', '2019–2026')
    columns[2].metric('AI articles for testing', '4,162')

    _trajectory(pages)
    _detectors(pages)

    st.subheader('The two groups of outlets did not differ as expected')
    st.markdown(
        'The main test, set in advance, asked whether The Liberal and Gript scored as '
        'more AI-like than RTÉ and the Irish Examiner after ChatGPT. **It found no '
        'meaningful difference.** The groups already scored differently before ChatGPT, '
        'so the detectors were picking up writing style.'
    )
    st.page_link(pages['effect-sizes'], label='See the test')

    with st.container(border=True):
        st.markdown('#### What this cannot tell you')
        st.markdown(
            '- **Whether one article is AI.** A flag is a signal across many articles.\n'
            '- **How many articles are AI.** The classifier learned human writing from '
            '2019 to 2022, so how often it wrongly flags newer human writing is '
            'unknown.\n'
            '- **Why an outlet changed,** or who wrote what. The results are about '
            'outlets, and no person is named.'
        )
    with st.expander('What the terms mean'):
        st.markdown(TERMS)
    st.caption(
        f'By Rory Sheridan. [Code and data]({REPOSITORY}) · [LinkedIn]({LINKEDIN}). '
        'Articles were collected under the research exceptions in sections 53A and 53B '
        'of the Copyright and Related Rights Act 2000. No article text or author name is '
        'stored in this app.'
    )
