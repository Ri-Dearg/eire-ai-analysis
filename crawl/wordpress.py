"""Read WordPress outlets through their public API, up to 100 posts at a time."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING
from urllib.parse import urlencode

from crawl.client import HTTP_OK, HTTP_SERVER_ERROR, SiteUnavailableError, describe

if TYPE_CHECKING:
    from collections.abc import Iterator

    from crawl.client import PoliteClient

logger = logging.getLogger(__name__)

# Posts per request: the API's maximum, then smaller batches if the server times out.
BATCH_SIZES = (100, 20, 5)
ONE_SECOND = timedelta(seconds=1)


class ServerBusyError(SiteUnavailableError):
    """Raised when the API fails to answer a request, as when it takes too long."""


def _posts_after(
    client: PoliteClient, after: datetime, page: int, size: int, fields: tuple[str, ...]
) -> list[dict]:
    """Request the next posts in publication order.

    Args:
        client (PoliteClient): The outlet's session.
        after (datetime): Only posts published after this moment.
        page (int): Page of results.
        size (int): Posts per page.
        fields (tuple[str, ...]): Post fields.

    Returns:
        list[dict]: Up to size posts. Empty if the crawl was stopped.

    Raises:
        ServerBusyError: If the API does not answer or has an error of its own.
        SiteUnavailableError: If the API is disallowed, refuses or returns no JSON.

    """
    query = urlencode(
        {
            'per_page': size,
            'page': page,
            'orderby': 'date',
            'order': 'asc',
            'after': after.isoformat(),
            '_fields': ','.join(fields),
        }
    )
    api = f'{client.base_url}/wp-json/wp/v2/posts'
    if not client.allowed(f'{api}?{query}'):
        message = f'robots.txt does not allow {api}'
        raise SiteUnavailableError(message)
    resp = client.get(f'{api}?{query}')
    if client.stop.is_set():
        return []
    message = f'{api}: {describe(resp)}'
    if resp is None or resp.status_code >= HTTP_SERVER_ERROR:
        raise ServerBusyError(message)
    if resp.status_code != HTTP_OK:
        raise SiteUnavailableError(message)
    try:
        return resp.json()
    except ValueError as err:
        message = f'{api} did not return JSON'
        raise SiteUnavailableError(message) from err


def walk_posts(
    client: PoliteClient, start: datetime, fields: tuple[str, ...]
) -> Iterator[list[dict]]:
    """Step through every post from a moment on, oldest first.

    Args:
        client (PoliteClient): The outlet's session.
        start (datetime): First publication time wanted.
        fields (tuple[str, ...]): Post fields. Must include 'date'.

    Yields:
        list[dict]: One batch of posts. Some may repeat.

    Raises:
        ServerBusyError: If even the smallest batch gets no answer.

    """
    after, page = start - ONE_SECOND, 1
    sizes = iter(BATCH_SIZES)
    size = next(sizes)
    while True:
        try:
            posts = _posts_after(client, after, page, size, fields)
        except ServerBusyError:
            smaller = next(sizes, None)
            if smaller is None:
                raise
            logger.info('%s: trying %d posts at a time', client.base_url, smaller)
            size, page = smaller, 1
            continue
        if posts:
            yield posts
        if len(posts) < size:
            return
        # Step back a second so posts sharing a timestamp are not skipped.
        next_after = datetime.fromisoformat(posts[-1]['date']) - ONE_SECOND
        if next_after > after:
            after, page = next_after, 1
        else:
            page += 1
