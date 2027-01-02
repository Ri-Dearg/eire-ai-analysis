"""Read WordPress outlets through their public API, up to 100 posts at a time."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING
from urllib.parse import urlencode

from crawl.client import HTTP_OK, SiteUnavailableError, describe

if TYPE_CHECKING:
    from collections.abc import Iterator

    from crawl.client import PoliteClient

# WordPress allows at most 100 posts per request.
POSTS_PER_REQUEST = 100
ONE_SECOND = timedelta(seconds=1)


def _posts_after(
    client: PoliteClient, after: datetime, page: int, fields: tuple[str, ...]
) -> list[dict]:
    """Request the next posts in publication order.

    Args:
        client (PoliteClient): The outlet's session.
        after (datetime): Only posts published after this moment.
        page (int): Page of results.
        fields (tuple[str, ...]): Post fields.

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
    api = f'{client.base_url}/wp-json/wp/v2/posts'
    if not client.allowed(f'{api}?{query}'):
        message = f'robots.txt does not allow {api}'
        raise SiteUnavailableError(message)
    resp = client.get(f'{api}?{query}')
    if client.stop.is_set():
        return []
    if resp is None or resp.status_code != HTTP_OK:
        message = f'{api}: {describe(resp)}'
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

    """
    after, page = start - ONE_SECOND, 1
    while posts := _posts_after(client, after, page, fields):
        yield posts
        if len(posts) < POSTS_PER_REQUEST:
            return
        # Step back a second so posts sharing a timestamp are not skipped.
        next_after = datetime.fromisoformat(posts[-1]['date']) - ONE_SECOND
        if next_after > after:
            after, page = next_after, 1
        else:
            page += 1
