"""Try each step of the crawl on the live sites, without saving anything."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from bs4 import BeautifulSoup

from archive.client import SiteUnavailableError
from archive.listing import (
    river_listings,
    sitemap_entries,
    sitemap_listings,
    sub_sitemaps,
)
from archive.wordpress import posts_after
from crawl.crawler import HTTP_OK
from postprocess.parse import best_article_body, strip_style_scripts
from scrape.gript_rest import _rendered

if TYPE_CHECKING:
    from archive.client import PoliteClient
    from archive.outlets import Outlet
    from archive.store import Listing

# An article with fewer words than this suggests the page arrived without its text.
MIN_WORDS = 50
# Newest sitemaps to try before deciding that none lists an article.
SITEMAPS_TO_TRY = 3
# Articles to try before deciding that the text is missing.
ARTICLES_TO_TRY = 3


def _check_wordpress(client: PoliteClient) -> str:
    """Ask the API for the last month's articles.

    Args:
        client (PoliteClient): The outlet's session.

    Returns:
        str: What was found.

    Raises:
        SiteUnavailableError: If the articles come back without text.

    """
    month_ago = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=30)
    posts = posts_after(client, month_ago)
    words = max(
        (
            len(BeautifulSoup(_rendered(post['content']), 'lxml').get_text(' ').split())
            for post in posts
        ),
        default=0,
    )
    if words < MIN_WORDS:
        message = f'{len(posts)} articles in the last month, none with text'
        raise SiteUnavailableError(message)
    return f'{len(posts)} recent articles listed, the longest has {words:,} words'


def _recent_listings(outlet: Outlet, client: PoliteClient) -> list[Listing]:
    """List articles from the outlet's newest sitemap or list page that has any.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.

    Returns:
        list[Listing]: Articles found.

    """
    if outlet.method == 'river':
        return river_listings(outlet, client, 1) or []
    newest_first = sorted(
        sub_sitemaps(outlet, client, set()),
        key=lambda item: item[1].start.isoformat() if item[1] else '',
        reverse=True,
    )
    # The newest can be empty, for example just after midnight.
    for url, period in newest_first[:SITEMAPS_TO_TRY]:
        entries = sitemap_entries(client, url) or []
        if listings := list(sitemap_listings(outlet, entries, period)):
            return listings
    return []


def _check_pages(outlet: Outlet, client: PoliteClient) -> str:
    """List recent articles, then read a few until one has its full text.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.

    Returns:
        str: What was found.

    Raises:
        SiteUnavailableError: If no article can be listed or read.

    """
    listings = _recent_listings(outlet, client)
    problem = 'no articles listed'
    allowed = [item for item in listings if client.allowed(item.url)]
    for item in allowed[:ARTICLES_TO_TRY]:
        resp = client.get(item.url)
        if resp is None or resp.status_code != HTTP_OK:
            problem = f'{item.url}: {"no answer" if resp is None else resp.status_code}'
            continue
        if outlet.subscriber_only and outlet.subscriber_only(resp.text):
            problem = 'only subscriber articles found, try again'
            continue
        words = len(best_article_body(strip_style_scripts(resp.text)).split())
        if words >= MIN_WORDS:
            return (
                f'{len(listings):,} recent articles listed, one read has {words:,} words'
            )
        problem = f'{item.url} held only {words} words'
    raise SiteUnavailableError(problem)


def check(outlet: Outlet, client: PoliteClient) -> str:
    """Try one outlet end to end.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.

    Returns:
        str: What was found.

    """
    if outlet.method == 'wp-rest':
        return _check_wordpress(client)
    return _check_pages(outlet, client)
