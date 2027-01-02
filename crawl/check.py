"""Try each step of the crawl on the live sites, without saving anything."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from crawl.client import HTTP_OK, SiteUnavailableError, describe
from crawl.crawler import (
    list_page_articles,
    sitemap_articles,
    sitemap_entries,
    sub_sitemaps,
)
from crawl.wordpress import walk_posts
from postprocess.parse import best_article_body, strip_style_scripts
from scrape.gript_rest import _rendered, _strip_html

if TYPE_CHECKING:
    from crawl.client import PoliteClient
    from crawl.inventory import Article
    from crawl.outlets import Outlet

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
    posts = next(walk_posts(client, month_ago, ('date', 'link', 'content')), [])
    words = max(
        (len(_strip_html(_rendered(post['content'])).split()) for post in posts),
        default=0,
    )
    if words < MIN_WORDS:
        message = f'{len(posts)} articles in the last month, none with text'
        raise SiteUnavailableError(message)
    return f'{len(posts)} recent articles listed, the longest has {words:,} words'


def _recent_articles(outlet: Outlet, client: PoliteClient) -> list[Article]:
    """List articles from the outlet's newest sitemap or list page that has any.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.

    Returns:
        list[Article]: Articles found.

    """
    if outlet.method == 'pages':
        return list_page_articles(outlet, client, 1) or []
    newest_first = sorted(
        sub_sitemaps(outlet, client, set()),
        key=lambda item: item[1].start.isoformat() if item[1] else '',
        reverse=True,
    )
    # The newest can be empty, for example just after midnight.
    for url, period in newest_first[:SITEMAPS_TO_TRY]:
        entries = sitemap_entries(client, url) or []
        if articles := list(sitemap_articles(outlet, entries, period)):
            return articles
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
    articles = _recent_articles(outlet, client)
    problem = 'no articles listed'
    allowed = [item for item in articles if client.allowed(item.url)]
    for item in allowed[:ARTICLES_TO_TRY]:
        resp = client.get(item.url)
        if resp is None or resp.status_code != HTTP_OK:
            problem = f'{item.url}: {describe(resp)}'
            continue
        if outlet.subscriber_only and outlet.subscriber_only(resp.text):
            problem = 'only subscriber articles found, try again'
            continue
        words = len(best_article_body(strip_style_scripts(resp.text)).split())
        if words >= MIN_WORDS:
            return (
                f'{len(articles):,} recent articles listed, one read has {words:,} words'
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
