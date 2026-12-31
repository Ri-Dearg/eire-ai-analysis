"""Fetch article pages into the archive, one at a time."""

from __future__ import annotations

import logging
import sqlite3
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from archive.client import SiteUnavailableError
from archive.store import BUSY_TIMEOUT, Archive, Page
from crawl.crawler import HTTP_OK

if TYPE_CHECKING:
    import requests

    from archive.client import PoliteClient
    from archive.outlets import Outlet

logger = logging.getLogger(__name__)

# The capstone's database. Only ever opened read-only.
CAPSTONE_DB = Path('./data/dataset.db')

GONE_STATUSES = frozenset({404, 410})
# Refusals and dead responses in a row before leaving the site alone.
MAX_CONSECUTIVE_FAILURES = 5
LOG_EVERY = 100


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
