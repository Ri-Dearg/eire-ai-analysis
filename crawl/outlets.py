"""Settings for each outlet: where its articles are listed and what counts as one.

An outlet's articles are listed in one of three ways:

- 'wp-rest': WordPress sites have a public API that returns 100 articles per request,
  first as URLs and then in full, so the whole archive takes minutes to fetch.
- 'sitemap': the sitemaps list every URL, then each article page is fetched in turn.
- 'pages': The Journal's sitemap covers only the last few days, so its URLs are read
  from the numbered pages of its front-page article list instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable

# First publication day to collect.
SINCE = date(2019, 1, 1)

_RTE_ARTICLE_RE = re.compile(
    r'^https?://(?:www\.)?rte\.ie/(?!radio/|player/)(?:[^/]+/)+\d{4}/\d{4}/\d+'
)
_EXAMINER_ARTICLE_RE = re.compile(
    r'^https?://(?:www\.)?irishexaminer\.com/(?:[^/]+/)+arid-\d+\.html$'
)
# Old Irish Times URLs end in an ID (-1.2994162), newer ones carry the date.
_IRISH_TIMES_ARTICLE_RE = re.compile(
    r'^https?://(?:www\.)?irishtimes\.com/'
    r'(?!competitions/|crosswords-puzzles/|partials/|podcasts?/|video/)'
    r'(?:[^/]+/)+(?:\d{4}/\d{2}/\d{2}/[^/]+/?|[^/]+-1\.\d+)$'
)
# Slugs ending in 'newsletter' or 'sign-up' are The Journal's newsletter forms.
_THE_JOURNAL_ARTICLE_RE = re.compile(
    r'^https?://(?:www\.)?thejournal\.ie/(?:[^/]+/)*'
    r'(?![^/]*(?:newsletter|sign-up)(?:-\d)?-\d{5,}-)'
    r'[^/]+-\d{5,}-(?P<month>[A-Z][a-z]{2})(?P<year>\d{4})/?$'
)
_BREAKINGNEWS_ARTICLE_RE = re.compile(
    r'^https?://(?:www\.)?breakingnews\.ie/(?:[^/]+/)+[^/]+-\d+\.html$'
)
# Most sit under /articles/, the rest under a category such as /ireland/.
_THE_BURKEAN_ARTICLE_RE = re.compile(
    r'^https?://(?:www\.)?theburkean\.ie/[^/]+/\d{4}/\d{2}/\d{2}/[^/]+/?$'
)
_THE_DITCH_ARTICLE_RE = re.compile(r'^https?://(?:www\.)?ontheditch\.com/[^/]+/?$')

# The first restriction code after this marker belongs to the article itself. Later ones
# belong to the related articles listed on the page.
_IRISH_TIMES_ARTICLE_DATA = 'Fusion.globalContent='
_IRISH_TIMES_CODE_RE = re.compile(
    r'"content_restrictions"\s*:\s*\{\s*"content_code"\s*:\s*"(\w+)"'
)


@dataclass(frozen=True)
class Outlet:
    """How to collect one outlet.

    Attributes:
        slug (str): Outlet name in the database and in file names.
        base_url (str): Outlet root.
        method (str): 'wp-rest', 'sitemap' or 'pages'.
        sitemap (str): Path of the sitemap index ('sitemap' only).
        sub_sitemap_re (re.Pattern[str] | None): Sub-sitemaps to follow. Named groups
            year plus quarter, or month and day, give the publication period.
        article_re (re.Pattern[str] | None): A URL must match this to be an article.
        date_source (str): 'url' (exact day in the URL, or the sitemap's day if that is
            earlier or the only one), 'sitemap' (the period in the sub-sitemap's name) or
            'lastmod' (last update, if nothing else is given).
        section (Callable[[str], str] | None): Reads the section from a URL.
        subscriber_only (Callable[[str], bool] | None): True if a page's HTML says the
            article is for subscribers only. Its content is then not kept.
        web_archive (bool): True if the site fails for the crawler, so that articles are
            read from the Internet Archive's saved copies.

    """

    slug: str
    base_url: str
    method: str
    sitemap: str = ''
    sub_sitemap_re: re.Pattern[str] | None = None
    article_re: re.Pattern[str] | None = None
    date_source: str = ''
    section: Callable[[str], str] | None = None
    subscriber_only: Callable[[str], bool] | None = None
    web_archive: bool = False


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


def _the_journal_section(url: str) -> str:
    """Read The Journal's section. News articles sit at the top level.

    Args:
        url (str): Article URL.

    Returns:
        str: Section name, e.g. 'news' or 'readme'.

    """
    parts = [part for part in _path_parts(url) if part]
    return parts[0] if len(parts) > 1 else 'news'


def _examiner_subscriber_only(html: str) -> bool:
    """Check for the Examiner's subscriber barrier.

    Args:
        html (str): Article page.

    Returns:
        bool: True if only a teaser is shown.

    """
    return 'exclusive subscriber content' in html.lower()


def _irish_times_subscriber_only(html: str) -> bool:
    """Check whether the Irish Times marks the article as premium.

    Args:
        html (str): Article page.

    Returns:
        bool: True if the article is for subscribers only.

    """
    start = max(html.find(_IRISH_TIMES_ARTICLE_DATA), 0)
    code = _IRISH_TIMES_CODE_RE.search(html, start)
    return code is not None and code[1] == 'premium'


OUTLETS: dict[str, Outlet] = {
    outlet.slug: outlet
    for outlet in (
        # ----- WordPress -----
        Outlet(slug='gript', base_url='https://gript.ie', method='wp-rest'),
        Outlet(slug='the_liberal', base_url='https://theliberal.ie', method='wp-rest'),
        Outlet(slug='village', base_url='https://villagemagazine.ie', method='wp-rest'),
        # ----- Page by page -----
        Outlet(
            slug='rte',
            base_url='https://www.rte.ie',
            method='sitemap',
            sitemap='/sitemap.xml',
            sub_sitemap_re=re.compile(r'/sitemap-\d+\.xml$'),
            article_re=_RTE_ARTICLE_RE,
            date_source='url',
            section=_rte_section,
        ),
        Outlet(
            slug='irish_examiner',
            base_url='https://www.irishexaminer.com',
            method='sitemap',
            sitemap='/sitemap-index/44-google_sitemap.xml',
            sub_sitemap_re=re.compile(
                r'/44-(?P<year>\d{4})-(?P<quarter>[1-4])-\d+\.xml$'
            ),
            article_re=_EXAMINER_ARTICLE_RE,
            date_source='sitemap',
            section=_first_segment,
            subscriber_only=_examiner_subscriber_only,
        ),
        Outlet(
            slug='irish_times',
            base_url='https://www.irishtimes.com',
            method='sitemap',
            sitemap='/arc/outboundfeeds/sitemap-days/',
            sub_sitemap_re=re.compile(
                r'/sitemap\d?/(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})/$'
            ),
            article_re=_IRISH_TIMES_ARTICLE_RE,
            date_source='url',
            section=_first_segment,
            subscriber_only=_irish_times_subscriber_only,
        ),
        Outlet(
            slug='the_journal',
            base_url='https://www.thejournal.ie',
            method='pages',
            article_re=_THE_JOURNAL_ARTICLE_RE,
            section=_the_journal_section,
        ),
        Outlet(
            slug='breakingnews',
            base_url='https://www.breakingnews.ie',
            method='sitemap',
            sitemap='/sitemap/',
            sub_sitemap_re=re.compile(
                r'/sitemap/posts/(?P<year>\d{4})(?P<month>\d{2})/page/\d+$'
            ),
            article_re=_BREAKINGNEWS_ARTICLE_RE,
            date_source='sitemap',
            section=_first_segment,
        ),
        # A WordPress site too, but its API and most article pages give the crawler only
        # 504 errors.
        Outlet(
            slug='the_burkean',
            base_url='https://www.theburkean.ie',
            method='sitemap',
            sitemap='/sitemap.xml',
            sub_sitemap_re=re.compile(r'/sitemap-\d+\.xml$'),
            article_re=_THE_BURKEAN_ARTICLE_RE,
            date_source='url',
            web_archive=True,
        ),
        Outlet(
            slug='the_ditch',
            base_url='https://www.ontheditch.com',
            method='sitemap',
            sitemap='/sitemap.xml',
            sub_sitemap_re=re.compile(r'/sitemap-posts\.xml$'),
            article_re=_THE_DITCH_ARTICLE_RE,
            date_source='lastmod',
        ),
    )
}


def add_outlet_option(parser: argparse.ArgumentParser) -> None:
    """Add the --outlet option shared by the crawl and scrape commands.

    Args:
        parser (argparse.ArgumentParser): Command line parser.

    """
    parser.add_argument(
        '--outlet',
        action='append',
        choices=tuple(OUTLETS),
        help='only this outlet (repeat for more)',
    )


def chosen(names: list[str] | None) -> list[Outlet]:
    """Pick the outlets to run.

    Args:
        names (list[str] | None): Outlets named on the command line.

    Returns:
        list[Outlet]: Named outlets, or all of them.

    """
    return [OUTLETS[name] for name in dict.fromkeys(names or OUTLETS)]
