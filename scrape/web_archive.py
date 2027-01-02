"""Find the Internet Archive's saved copies of a site the crawler can't read itself.

The Burkean's articles open in a browser but fail for the crawler. Each one is read from
the earliest copy the Internet Archive holds, which is the closest to what was published,
and kept as it was saved.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlencode, urlsplit

from crawl.client import HTTP_OK, SiteUnavailableError, describe

if TYPE_CHECKING:
    from collections.abc import Iterable

    from crawl.client import PoliteClient

WEB_ARCHIVE = 'https://web.archive.org'
_SAVED_RE = re.compile(r'/web/(\d{14})')


def _path(url: str) -> str:
    """Reduce a URL to its path, so http, www and a trailing slash don't matter.

    Args:
        url (str): URL of an article or of its saved copy's original.

    Returns:
        str: Decoded path in lower case.

    """
    return unquote(urlsplit(url).path).rstrip('/').lower()


def _index(client: PoliteClient, folder: str) -> list[tuple[str, str]]:
    """List the saved pages in one folder of a site.

    Args:
        client (PoliteClient): Session with the Internet Archive.
        folder (str): Start of the pages' URLs, e.g. https://site.ie/articles/2019/.

    Returns:
        list[tuple[str, str]]: Time saved (YYYYMMDDhhmmss) and original URL.

    Raises:
        SiteUnavailableError: If the index can't be read in full.

    """
    query = urlencode(
        [
            ('url', folder),
            ('matchType', 'prefix'),
            ('filter', f'statuscode:{HTTP_OK}'),
            ('filter', 'mimetype:text/html'),
            # Rows are sorted by time within a URL, so this keeps the earliest.
            ('collapse', 'urlkey'),
            ('fl', 'timestamp,original'),
        ]
    )
    resp = client.get(f'{WEB_ARCHIVE}/cdx/search/cdx?{query}')
    if resp is None or resp.status_code != HTTP_OK:
        message = f'the index of {folder} gave {describe(resp)}'
        raise SiteUnavailableError(message)
    # A long answer is sometimes cut off part-way through a line.
    if resp.text and not resp.text.endswith('\n'):
        message = f'the index of {folder} was cut short'
        raise SiteUnavailableError(message)
    rows = (line.split(' ', 1) for line in resp.text.splitlines())
    return [(saved, original) for saved, original in rows]


def find_copies(client: PoliteClient, urls: Iterable[str]) -> dict[str, str]:
    """Find the earliest saved copy of each article.

    Args:
        client (PoliteClient): Session with the Internet Archive.
        urls (Iterable[str]): Article URLs, as <site>/<category>/<year>/...

    Returns:
        dict[str, str]: Address of the saved copy by article URL. Articles without one
            are left out.

    """
    wanted = {_path(url): url for url in urls}
    folders = sorted({'/'.join(url.split('/')[:5]) + '/' for url in wanted.values()})
    found: dict[str, tuple[bool, str, str]] = {}
    for folder in folders:
        for saved, original in _index(client, folder):
            # A plain URL is better than one with tracking or search terms added.
            copy = ('?' in original, saved, original)
            path = _path(original)
            if path in wanted and copy < found.get(path, (True, '9', '')):
                found[path] = copy
    # 'id_' asks for the page as it was saved, without the Archive's toolbar and links.
    return {
        wanted[path]: f'{WEB_ARCHIVE}/web/{saved}id_/{original}'
        for path, (_, saved, original) in found.items()
    }


def saved_time(address: str) -> str:
    """Read when a copy was saved from its address.

    Args:
        address (str): Address of a saved copy.

    Returns:
        str: YYYYMMDDhhmmss, or '' if the address isn't a saved copy's.

    """
    match = _SAVED_RE.search(address)
    return match[1] if match else ''
