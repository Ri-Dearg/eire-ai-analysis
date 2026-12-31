"""List and fetch WordPress outlets through their public API, 100 posts at a time."""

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
    from collections.abc import Iterator

    from archive.client import PoliteClient
    from archive.outlets import Outlet

logger = logging.getLogger(__name__)

# WordPress allows at most 100 posts per request.
POSTS_PER_REQUEST = 100
LISTING_FIELDS = ('date', 'link')
# Numeric author ID only. It counts bylines without storing a name.
ARTICLE_FIELDS = (*_REST_FIELDS, 'author')
ONE_SECOND = timedelta(seconds=1)


def posts_after(
    client: PoliteClient,
    after: datetime,
    page: int = 1,
    fields: tuple[str, ...] = ARTICLE_FIELDS,
) -> list[dict]:
    """Request the next posts in publication order.

    Args:
        client (PoliteClient): The outlet's session.
        after (datetime): Only posts published after this moment.
        page (int, optional): Page of results. Defaults to 1.
        fields (tuple[str, ...], optional): Post fields. Defaults to ARTICLE_FIELDS.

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
            '_fields': ','.join(fields),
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
        status = 'no answer' if resp is None else resp.status_code
        message = f'{client.base_url} API: {status}'
        raise SiteUnavailableError(message)
    try:
        return resp.json()
    except ValueError as err:
        message = f'{client.base_url} API did not return JSON'
        raise SiteUnavailableError(message) from err


def _walk(
    client: PoliteClient, start: datetime, fields: tuple[str, ...]
) -> Iterator[list[dict]]:
    """Step through every post from a moment on, oldest first.

    Args:
        client (PoliteClient): The outlet's session.
        start (datetime): First publication time wanted.
        fields (tuple[str, ...]): Post fields.

    Yields:
        list[dict]: Up to POSTS_PER_REQUEST posts. Some may repeat.

    """
    after, page = start - ONE_SECOND, 1
    while posts := posts_after(client, after, page, fields):
        yield posts
        if len(posts) < POSTS_PER_REQUEST:
            return
        # Step back a second so posts sharing a timestamp are not skipped.
        next_after = datetime.fromisoformat(posts[-1]['date']) - ONE_SECOND
        if next_after > after:
            after, page = next_after, 1
        else:
            page += 1


def _add_listings(archive: Archive, outlet: Outlet, posts: list[dict]) -> int:
    """Queue posts that are not in the archive yet.

    Args:
        archive (Archive): Open archive.
        outlet (Outlet): Outlet settings.
        posts (list[dict]): WordPress posts.

    Returns:
        int: How many were new.

    """
    return archive.add_listings(
        outlet.slug, (Listing(post['link'], post['date'], 'second') for post in posts)
    )


def list_wordpress(outlet: Outlet, client: PoliteClient) -> int:
    """Queue every article's URL and date, without its text.

    Starts from the newest article already listed, so a stopped run resumes.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.

    Returns:
        int: Articles added.

    """
    added = 0
    with Archive() as archive:
        _, newest = archive.date_range(outlet.slug)
        start = datetime.fromisoformat(newest or SINCE.isoformat())
        for posts in _walk(client, start, LISTING_FIELDS):
            added += _add_listings(archive, outlet, posts)
            logger.info('%s: listed up to %s', outlet.slug, posts[-1]['date'][:10])
    return added


def _store_posts(archive: Archive, outlet: Outlet, posts: list[dict]) -> Counter[str]:
    """Save one API response's posts, skipping any already held.

    Args:
        archive (Archive): Open archive.
        outlet (Outlet): Outlet settings.
        posts (list[dict]): WordPress posts.

    Returns:
        Counter[str]: Articles by outcome.

    """
    _add_listings(archive, outlet, posts)
    outcomes: Counter[str] = Counter()
    for post in posts:
        article_id, status = archive.lookup(post['link']) or (0, '')
        if status != 'pending':
            continue
        if _is_premium(post):
            # The API returns only a teaser for subscriber articles.
            archive.mark(article_id, 'premium', HTTP_OK)
            outcomes['premium'] += 1
        else:
            content = json.dumps(post, ensure_ascii=False)
            archive.store(article_id, Page(content, 'wp-json', HTTP_OK, post['link']))
            outcomes['stored'] += 1
    return outcomes


def fetch_wordpress(
    outlet: Outlet, client: PoliteClient, limit: int | None = None
) -> Counter[str]:
    """Collect a WordPress outlet's articles, oldest first.

    Starts from the oldest article still waiting, so a stopped run resumes.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        limit (int | None, optional): Stop after about this many articles.

    Returns:
        Counter[str]: Articles by outcome.

    """
    outcomes: Counter[str] = Counter()
    with Archive() as archive:
        oldest_pending, _ = archive.date_range(outlet.slug, status='pending')
        _, newest = archive.date_range(outlet.slug)
        start = oldest_pending or newest or SINCE.isoformat()
        for posts in _walk(client, datetime.fromisoformat(start), ARTICLE_FIELDS):
            outcomes += _store_posts(archive, outlet, posts)
            logger.info(
                '%s: up to %s %s', outlet.slug, posts[-1]['date'][:10], dict(outcomes)
            )
            if limit is not None and outcomes.total() >= limit:
                return outcomes
        if not client.stop.is_set():
            # Listed earlier, but no longer offered by the site.
            for article_id in archive.pending(outlet.slug).values():
                archive.mark(article_id, 'gone')
                outcomes['gone'] += 1
    return outcomes
