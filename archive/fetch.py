"""Fetch article content into the archive, by WordPress API or page by page."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlencode

from archive.client import SiteUnavailableError
from archive.outlets import SINCE
from archive.store import BUSY_TIMEOUT, Archive, Listing, Page
from crawl.crawler import HTTP_OK
from scrape.gript_rest import _REST_FIELDS, _is_premium

if TYPE_CHECKING:
    import requests

    from archive.client import PoliteClient
    from archive.outlets import Outlet

logger = logging.getLogger(__name__)

# The capstone's database. Only ever opened read-only.
CAPSTONE_DB = Path('./data/dataset.db')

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
        article_id, status = archive.lookup(post['link']) or (0, '')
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
def _save_html(
    archive: Archive, outlet: Outlet, article_id: int, page: Page, fetched_at: str = ''
) -> str:
    """Save an article page, unless it is for subscribers only.

    Args:
        archive (Archive): Open archive.
        outlet (Outlet): Outlet settings.
        article_id (int): Article row ID.
        page (Page): The page.
        fetched_at (str, optional): ISO timestamp. Defaults to now.

    Returns:
        str: 'stored' or 'premium'.

    """
    if outlet.subscriber_only and outlet.subscriber_only(page.content):
        archive.mark(article_id, 'premium', page.http_status)
        return 'premium'
    archive.store(article_id, page, fetched_at)
    return 'stored'


def reuse_capstone_pages(
    archive: Archive, outlet: Outlet, source: Path = CAPSTONE_DB
) -> int:
    """Copy pages the capstone already fetched, so they aren't requested again.

    Args:
        archive (Archive): Open archive.
        outlet (Outlet): Outlet settings.
        source (Path, optional): Capstone database. Defaults to CAPSTONE_DB.

    Returns:
        int: Pages reused.

    """
    if not source.exists():
        return 0
    pending = archive.pending(outlet.slug)
    capstone = sqlite3.connect(f'file:{source}?mode=ro', uri=True, timeout=BUSY_TIMEOUT)
    try:
        held = [
            (pending[canonical], capstone_id)
            for capstone_id, canonical in capstone.execute(
                'SELECT a.id, a.url_canonical FROM article a '
                'JOIN outlet o ON o.id = a.outlet_id WHERE o.name = ?',
                (outlet.slug,),
            )
            if canonical in pending
        ]
        reused = 0
        for article_id, capstone_id in held:
            row = capstone.execute(
                'SELECT r.raw_html, r.http_status, a.url, r.fetched_date '
                'FROM raw_page r JOIN article a ON a.id = r.article_id '
                'WHERE a.id = ? AND r.http_status = ?',
                (capstone_id, HTTP_OK),
            ).fetchone()
            if row:
                html, status, url, fetched_at = row
                page = Page(html, 'html', status, url)
                _save_html(archive, outlet, article_id, page, fetched_at)
                reused += 1
    finally:
        capstone.close()
    if reused:
        logger.info('%s: reused %d pages from the capstone', outlet.slug, reused)
    return reused


def _record(
    archive: Archive, outlet: Outlet, article_id: int, resp: requests.Response | None
) -> str:
    """Save the result of one page request.

    Args:
        archive (Archive): Open archive.
        outlet (Outlet): Outlet settings.
        article_id (int): Article row ID.
        resp (requests.Response | None): The response, or None if there was none.

    Returns:
        str: 'stored', 'premium', 'gone' or 'failed'.

    """
    if resp is None:
        archive.mark_attempt(article_id, None)
        return 'failed'
    if resp.status_code == HTTP_OK:
        page = Page(resp.text, 'html', HTTP_OK, resp.url)
        return _save_html(archive, outlet, article_id, page)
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
        core_only (bool, optional): Leave out sport, business and similar sections.

    Returns:
        Counter[str]: Articles by outcome.

    Raises:
        SiteUnavailableError: If the site keeps refusing or not answering.

    """
    outcomes: Counter[str] = Counter()
    failures = 0
    with Archive() as archive:
        reuse_capstone_pages(archive, outlet)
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
            outcome = _record(archive, outlet, article_id, resp)
            outcomes[outcome] += 1
            failures = failures + 1 if outcome == 'failed' else 0
            if failures >= MAX_CONSECUTIVE_FAILURES:
                message = f'{failures} failures in a row'
                raise SiteUnavailableError(message)
            if outcomes.total() % LOG_EVERY == 0:
                logger.info('%s: %s', outlet.slug, dict(outcomes))
    return outcomes
