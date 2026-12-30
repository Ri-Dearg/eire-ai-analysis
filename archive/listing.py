"""List every article in an outlet's sitemaps, without fetching any articles."""

from __future__ import annotations

import logging
from datetime import date
from typing import TYPE_CHECKING

from archive.client import SiteUnavailableError
from archive.outlets import SINCE
from archive.store import Archive, Listing
from crawl.crawler import HTTP_OK, _date_from_url, _parse_sitemap

if TYPE_CHECKING:
    from collections.abc import Iterator

    from archive.client import PoliteClient
    from archive.outlets import Outlet

logger = logging.getLogger(__name__)

MONTHS_PER_QUARTER = 3


def _sitemap_urls(client: PoliteClient, url: str) -> list[str] | None:
    """Fetch a sitemap or sitemap index and return the URLs in it.

    Args:
        client (PoliteClient): The outlet's session.
        url (str): Sitemap URL.

    Returns:
        list[str] | None: The <loc> values, or None if it could not be read.

    """
    resp = client.get(url)
    if resp is None or resp.status_code != HTTP_OK:
        return None
    if '<urlset' not in resp.text and '<sitemapindex' not in resp.text:
        return None
    return [entry['loc'] for entry in _parse_sitemap(resp.text)]


def _period(outlet: Outlet, sitemap_url: str) -> tuple[date, str] | None:
    """Read the publication period from a sub-sitemap's name.

    Args:
        outlet (Outlet): Outlet settings.
        sitemap_url (str): Sub-sitemap URL.

    Returns:
        tuple[date, str] | None: First day of the period and its precision, or None if
            the name carries no period.

    """
    match = outlet.sub_sitemap_re.search(sitemap_url) if outlet.sub_sitemap_re else None
    parts = match.groupdict() if match else {}
    if 'quarter' in parts:
        month = MONTHS_PER_QUARTER * (int(parts['quarter']) - 1) + 1
        return date(int(parts['year']), month, 1), 'quarter'
    if 'month' in parts:
        return date(int(parts['year']), int(parts['month']), 1), 'month'
    return None


def _listings(
    outlet: Outlet, urls: list[str], period: tuple[date, str] | None
) -> Iterator[Listing]:
    """Keep the article URLs published since SINCE, with their dates and sections.

    Args:
        outlet (Outlet): Outlet settings.
        urls (list[str]): URLs from one sitemap.
        period (tuple[date, str] | None): The sitemap's own period, if it has one.

    Yields:
        Listing: One article.

    """
    for url in urls:
        if not outlet.article_re or not outlet.article_re.match(url):
            continue
        if outlet.date_source == 'url':
            published, precision = _date_from_url(url), 'day'
        else:
            published, precision = period or (None, '')
        if published is None or published < SINCE:
            continue
        section = outlet.section(url) if outlet.section else ''
        yield Listing(
            url=url,
            published_at=published.isoformat(),
            date_precision=precision,
            section=section,
            is_core=outlet.core(section) if outlet.core else True,
        )


def list_articles(outlet: Outlet, client: PoliteClient) -> int:
    """Queue every article in an outlet's sitemaps. Safe to run again for new ones.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.

    Returns:
        int: Articles added.

    Raises:
        SiteUnavailableError: If the sitemap index is missing or lists nothing usable.

    """
    index = _sitemap_urls(client, outlet.base_url + outlet.sitemap) or []
    sub_sitemaps = []
    for url in index:
        if not outlet.sub_sitemap_re or not outlet.sub_sitemap_re.search(url):
            continue
        period = _period(outlet, url)
        if period is None or period[0] >= SINCE:
            sub_sitemaps.append((url, period))
    if not sub_sitemaps:
        message = f'{outlet.slug}: no usable sitemaps at {outlet.sitemap}'
        raise SiteUnavailableError(message)

    added = matched = 0
    unread = []
    with Archive() as archive:
        for i, (url, period) in enumerate(sub_sitemaps, 1):
            urls = _sitemap_urls(client, url)
            if client.stop.is_set():
                break
            if urls is None:
                unread.append(url)
                logger.warning('%s: could not read %s', outlet.slug, url)
                continue
            found = list(_listings(outlet, urls, period))
            new = archive.add_listings(outlet.slug, found)
            matched += len(found)
            added += new
            logger.info(
                '%s: sitemap %d/%d, %d new', outlet.slug, i, len(sub_sitemaps), new
            )
    if unread:
        logger.warning(
            '%s: %d sitemaps unread, so the list has gaps. Run list again.',
            outlet.slug,
            len(unread),
        )
    if not matched and not client.stop.is_set():
        message = (
            f'{outlet.slug}: sitemaps held no articles, their format may have changed'
        )
        raise SiteUnavailableError(message)
    return added
