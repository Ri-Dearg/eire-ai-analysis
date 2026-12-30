"""Settings for each outlet in the archive crawl.

An outlet is collected in one of two ways:

- 'wp-rest': WordPress sites hand over 100 full articles per request, so the whole
  archive takes minutes rather than weeks and costs the site far fewer requests.
- 'pages': the sitemaps list every URL, then each article page is fetched in turn.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from sample.sample import EXAMINER_EXCLUDE, RTE_EXCLUDE

if TYPE_CHECKING:
    from collections.abc import Callable

# First day of the archive.
SINCE = date(2017, 1, 1)

_RTE_ARTICLE_RE = re.compile(
    r'^https?://(?:www\.)?rte\.ie/(?!radio/|player/)(?:[^/]+/)+\d{4}/\d{4}/\d+'
)
_EXAMINER_ARTICLE_RE = re.compile(
    r'^https?://(?:www\.)?irishexaminer\.com/(?:[^/]+/)+arid-\d+\.html$'
)
_BREAKINGNEWS_ARTICLE_RE = re.compile(
    r'^https?://(?:www\.)?breakingnews\.ie/(?:[^/]+/)+[^/]+-\d+\.html$'
)


@dataclass(frozen=True)
class Outlet:
    """How to collect one outlet.

    Attributes:
        slug (str): Outlet name in the archive DB (matches dataset.db where shared).
        base_url (str): Outlet root.
        method (str): 'wp-rest' or 'pages'.
        sitemap (str): Path of the sitemap index ('pages' only).
        sub_sitemap_re (re.Pattern[str] | None): Sub-sitemaps to follow. Named groups
            year plus quarter or month give the publication period.
        article_re (re.Pattern[str] | None): A URL must match this to be an article.
        date_source (str): 'url' (exact day in the URL) or 'sitemap' (the period in
            the sub-sitemap's name).
        section (Callable[[str], str] | None): Reads the section from a URL.
        core (Callable[[str], bool] | None): True for sections the capstone sampled,
            which are fetched first.
        candidate (bool): Proposed outlet. Runs only when named with --outlet.
        hold (str): Why articles must not be fetched yet. Empty means go ahead.

    """

    slug: str
    base_url: str
    method: str
    sitemap: str = ''
    sub_sitemap_re: re.Pattern[str] | None = None
    article_re: re.Pattern[str] | None = None
    date_source: str = ''
    section: Callable[[str], str] | None = None
    core: Callable[[str], bool] | None = None
    candidate: bool = False
    hold: str = ''


def _path_parts(url: str) -> list[str]:
    """Split a URL's path into segments.

    Args:
        url (str): Article URL.

    Returns:
        list[str]: Path segments, without the scheme and host.

    """
    return url.split('/')[3:]


def _first_segment(url: str) -> str:
    """Read the section from the first path segment.

    Args:
        url (str): Article URL.

    Returns:
        str: Section name.

    """
    return _path_parts(url)[0]


def _rte_section(url: str) -> str:
    """Read the RTE section, splitting news into its categories.

    Args:
        url (str): Article URL.

    Returns:
        str: 'news', 'news/<category>', or the top-level section, e.g. 'sport'.

    """
    top, second, *_ = _path_parts(url)
    if top != 'news' or second.isdigit():
        return top
    return f'news/{second}'


def _rte_core(section: str) -> bool:
    """Check whether the capstone sampled this RTE section.

    Args:
        section (str): Section from _rte_section.

    Returns:
        bool: True for English-language news outside the excluded categories.

    """
    top, _, category = section.partition('/')
    return top == 'news' and category != 'nuacht' and category not in RTE_EXCLUDE


def _examiner_core(section: str) -> bool:
    """Check whether the capstone sampled this Examiner section.

    Args:
        section (str): First path segment.

    Returns:
        bool: True unless the section was excluded.

    """
    return section not in EXAMINER_EXCLUDE


OUTLETS: dict[str, Outlet] = {
    outlet.slug: outlet
    for outlet in (
        Outlet(slug='gript', base_url='https://gript.ie', method='wp-rest'),
        Outlet(slug='the_liberal', base_url='https://theliberal.ie', method='wp-rest'),
        Outlet(
            slug='rte',
            base_url='https://www.rte.ie',
            method='pages',
            sitemap='/sitemap.xml',
            sub_sitemap_re=re.compile(r'/sitemap-\d+\.xml$'),
            article_re=_RTE_ARTICLE_RE,
            date_source='url',
            section=_rte_section,
            core=_rte_core,
        ),
        Outlet(
            slug='irish_examiner',
            base_url='https://www.irishexaminer.com',
            method='pages',
            sitemap='/sitemap-index/44-google_sitemap.xml',
            sub_sitemap_re=re.compile(
                r'/44-(?P<year>\d{4})-(?P<quarter>[1-4])-\d+\.xml$'
            ),
            article_re=_EXAMINER_ARTICLE_RE,
            date_source='sitemap',
            section=_first_segment,
            core=_examiner_core,
            hold=(
                'every article is marked as subscriber content and counted by a meter, '
                'so an agreed access route is needed first'
            ),
        ),
        # ----- Candidates: only run when named with --outlet -----
        Outlet(
            slug='the_burkean',
            base_url='https://www.theburkean.ie',
            method='wp-rest',
            candidate=True,
        ),
        Outlet(
            slug='village',
            base_url='https://villagemagazine.ie',
            method='wp-rest',
            candidate=True,
        ),
        Outlet(
            slug='breakingnews',
            base_url='https://www.breakingnews.ie',
            method='pages',
            sitemap='/sitemap/',
            sub_sitemap_re=re.compile(
                r'/sitemap/posts/(?P<year>\d{4})(?P<month>\d{2})/page/\d+$'
            ),
            article_re=_BREAKINGNEWS_ARTICLE_RE,
            date_source='sitemap',
            section=_first_segment,
            candidate=True,
        ),
    )
}
