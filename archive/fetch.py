"""Fetch article content into the archive, by WordPress API or page by page."""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timedelta
from typing import TYPE_CHECKING
from urllib.parse import urlencode

from archive.client import SiteUnavailableError
from archive.outlets import SINCE
from archive.store import Archive, Listing, Page
from crawl.crawler import HTTP_OK
from scrape.gript_rest import _REST_FIELDS, _is_premium

if TYPE_CHECKING:
    import requests

    from archive.client import PoliteClient
    from archive.outlets import Outlet

logger = logging.getLogger(__name__)

# WordPress allows at most 100 posts per request.
POSTS_PER_REQUEST = 100
# Numeric author ID only. It counts bylines without storing a name.
REST_FIELDS = (*_REST_FIELDS, 'author')

GONE_STATUSES = frozenset({404, 410})
# Refusals and dead responses in a row before leaving the site alone.
MAX_CONSECUTIVE_FAILURES = 5
LOG_EVERY = 100


# ---------- WORDPRESS ----------
def _store_posts(archive: Archive, outlet: Outlet, posts: list[dict]) -> Counter[str]:
    """Save one API response's posts, skipping any already held.

    Args:
        archive (Archive): Open archive.
        outlet (Outlet): Outlet settings.
        posts (list[dict]): WordPress posts.

    Returns:
        Counter[str]: Articles by outcome.

    """
    archive.add_listings(
        outlet.slug, (Listing(post['link'], post['date'], 'second') for post in posts)
    )
    outcomes: Counter[str] = Counter()
    for post in posts:
        article_id, status = archive.lookup(post['link'])
        if status != 'pending':
            outcomes['already held'] += 1
        elif _is_premium(post):
            # The API returns only a teaser for subscriber articles.
            archive.mark(article_id, 'premium', HTTP_OK)
            outcomes['premium'] += 1
        else:
            content = json.dumps(post, ensure_ascii=False)
            archive.store(article_id, Page(content, 'wp-json', HTTP_OK, post['link']))
            outcomes['stored'] += 1
    return outcomes


def _posts_after(client: PoliteClient, after: datetime, page: int) -> list[dict]:
    """Request the next posts in publication order.

    Args:
        client (PoliteClient): The outlet's session.
        after (datetime): Only posts published after this moment.
        page (int): Page of results.

    Returns:
        list[dict]: Up to POSTS_PER_REQUEST posts. Empty if the crawl was stopped.

    Raises:
        SiteUnavailableError: If the API is disallowed, refuses or returns no JSON.

    """
    query = urlencode(
        {
            'per_page': POSTS_PER_REQUEST,
            'page': page,
            'orderby': 'date',
            'order': 'asc',
            'after': after.isoformat(),
            '_fields': ','.join(REST_FIELDS),
        }
    )
    url = f'{client.base_url}/wp-json/wp/v2/posts?{query}'
    if not client.allowed(url):
        message = f'robots.txt does not allow {client.base_url}/wp-json/'
        raise SiteUnavailableError(message)
    resp = client.get(url)
    if client.stop.is_set():
        return []
    if resp is None or resp.status_code != HTTP_OK:
        status = resp.status_code if resp is not None else 'no answer'
        message = f'{client.base_url} API: {status}'
        raise SiteUnavailableError(message)
    try:
        return resp.json()
    except ValueError as err:
        message = f'{client.base_url} API did not return JSON'
        raise SiteUnavailableError(message) from err


def fetch_wordpress(
    outlet: Outlet, client: PoliteClient, limit: int | None = None
) -> Counter[str]:
    """Collect a WordPress outlet, oldest article first.

    Each request starts from the newest post already held, so a stopped crawl picks up
    where it left off and a finished one adds only new articles.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        limit (int | None, optional): Stop after about this many articles.

    Returns:
        Counter[str]: Articles by outcome.

    """
    outcomes: Counter[str] = Counter()
    one_second = timedelta(seconds=1)
    with Archive() as archive:
        newest = archive.latest(outlet.slug)
        start = datetime.fromisoformat(newest or SINCE.isoformat())
        after, page = start - one_second, 1
        while limit is None or outcomes.total() < limit:
            posts = _posts_after(client, after, page)
            if not posts:
                break
            outcomes += _store_posts(archive, outlet, posts)
            logger.info('%s: up to %s %s', outlet.slug, posts[-1]['date'], dict(outcomes))
            if len(posts) < POSTS_PER_REQUEST:
                break
            # Step back a second so posts sharing a timestamp are not skipped.
            next_after = datetime.fromisoformat(posts[-1]['date']) - one_second
            if next_after > after:
                after, page = next_after, 1
            else:
                page += 1
    return outcomes


# ---------- PAGES ----------
def _record(archive: Archive, article_id: int, resp: requests.Response | None) -> str:
    """Save the result of one page request.

    Args:
        archive (Archive): Open archive.
        article_id (int): Article row ID.
        resp (requests.Response | None): The response, or None if there was none.

    Returns:
        str: 'stored', 'gone' or 'failed'.

    """
    if resp is None:
        archive.mark_attempt(article_id, None)
        return 'failed'
    if resp.status_code == HTTP_OK:
        archive.store(article_id, Page(resp.text, 'html', HTTP_OK, resp.url))
        return 'stored'
    if resp.status_code in GONE_STATUSES:
        archive.mark(article_id, 'gone', resp.status_code)
        return 'gone'
    archive.mark_attempt(article_id, resp.status_code)
    return 'failed'


def fetch_pages(
    outlet: Outlet,
    client: PoliteClient,
    limit: int | None = None,
    *,
    core_only: bool = False,
) -> Counter[str]:
    """Fetch an outlet's queued article pages one at a time.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        limit (int | None, optional): Stop after this many articles.
        core_only (bool, optional): Leave out sections the capstone did not sample.

    Returns:
        Counter[str]: Articles by outcome.

    Raises:
        SiteUnavailableError: If the site keeps refusing or not answering.

    """
    outcomes: Counter[str] = Counter()
    failures = 0
    with Archive() as archive:
        while limit is None or outcomes.total() < limit:
            queued = archive.next_pending(outlet.slug, core_only=core_only)
            if queued is None:
                logger.info('%s: nothing left to fetch', outlet.slug)
                break
            article_id, url = queued
            if not client.allowed(url):
                archive.mark(article_id, 'blocked')
                outcomes['blocked'] += 1
                continue
            resp = client.get(url)
            # A stop signal is not the site's failure, so leave the article queued.
            if client.stop.is_set() and resp is None:
                break
            outcome = _record(archive, article_id, resp)
            outcomes[outcome] += 1
            failures = failures + 1 if outcome == 'failed' else 0
            if failures >= MAX_CONSECUTIVE_FAILURES:
                message = f'{outlet.slug}: {failures} failures in a row, stopping'
                raise SiteUnavailableError(message)
            if outcomes.total() % LOG_EVERY == 0:
                logger.info('%s: %s', outlet.slug, dict(outcomes))
    return outcomes
