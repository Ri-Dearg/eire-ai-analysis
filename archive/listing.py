"""List every article an outlet has published since 2019, without fetching any."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, NamedTuple
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup

from archive.client import SiteUnavailableError
from archive.outlets import SINCE
from archive.store import Archive, Listing
from crawl.crawler import HTTP_OK, _date_from_url, _parse_sitemap, date_from_lastmod

if TYPE_CHECKING:
    from collections.abc import Iterator

    from archive.client import PoliteClient
    from archive.outlets import Outlet

logger = logging.getLogger(__name__)

MONTHS_PER_QUARTER = 3
# Once this many days have passed since a sitemap's period began, it is final.
PERIOD_CLOSED_AFTER = {
    'day': timedelta(days=3),
    'month': timedelta(days=33),
    'quarter': timedelta(days=95),
}

HTTP_NOT_FOUND = 404
# List pages in a row with only articles older than SINCE before the end is accepted.
OLD_PAGES_TO_STOP = 3
LOG_EVERY = 50


class Period(NamedTuple):
    """The publication period in a sitemap's name.

    Attributes:
        start (date): First day.
        precision (str): 'day', 'month' or 'quarter'.

    """

    start: date
    precision: str

    def closed(self) -> bool:
        """Check whether the sitemap can still gain articles.

        Returns:
            bool: True if its period is over.

        """
        today = datetime.now(UTC).date()
        return today - self.start > PERIOD_CLOSED_AFTER[self.precision]


def _listing(outlet: Outlet, url: str, published: date, precision: str) -> Listing:
    """Describe one article, with its section.

    Args:
        outlet (Outlet): Outlet settings.
        url (str): Article URL.
        published (date): Publication date, or the first day of its period.
        precision (str): How exact the date is.

    Returns:
        Listing: The article.

    """
    section = outlet.section(url) if outlet.section else ''
    return Listing(
        url=url,
        published_at=published.isoformat(),
        date_precision=precision,
        section=section,
        is_core=outlet.core(section) if outlet.core else True,
    )


# ---------- SITEMAPS ----------
def sitemap_entries(client: PoliteClient, url: str) -> list[dict[str, str]] | None:
    """Fetch a sitemap or sitemap index and return its entries.

    Args:
        client (PoliteClient): The outlet's session.
        url (str): Sitemap URL.

    Returns:
        list[dict[str, str]] | None: Entries with loc and lastmod, or None if the
            sitemap could not be read.

    """
    resp = client.get(url)
    if resp is None or resp.status_code != HTTP_OK:
        logger.warning('%s: %s', url, 'no answer' if resp is None else resp.status_code)
        return None
    if '<urlset' not in resp.text and '<sitemapindex' not in resp.text:
        return None
    return _parse_sitemap(resp.text)


def _period(outlet: Outlet, sitemap_url: str) -> Period | None:
    """Read the publication period from a sub-sitemap's name.

    Args:
        outlet (Outlet): Outlet settings.
        sitemap_url (str): Sub-sitemap URL.

    Returns:
        Period | None: The period, or None if the name carries none.

    """
    match = outlet.sub_sitemap_re.search(sitemap_url) if outlet.sub_sitemap_re else None
    parts = {key: int(value) for key, value in match.groupdict().items()} if match else {}
    if 'quarter' in parts:
        month = MONTHS_PER_QUARTER * (parts['quarter'] - 1) + 1
        return Period(date(parts['year'], month, 1), 'quarter')
    if 'day' in parts:
        return Period(date(parts['year'], parts['month'], parts['day']), 'day')
    if 'month' in parts:
        return Period(date(parts['year'], parts['month'], 1), 'month')
    return None


def sub_sitemaps(
    outlet: Outlet, client: PoliteClient, finished: set[str]
) -> list[tuple[str, Period | None]]:
    """Pick the sub-sitemaps that may hold unlisted articles since SINCE.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        finished (set[str]): Sitemaps already read that won't change.

    Returns:
        list[tuple[str, Period | None]]: Sitemap URLs with their periods.

    Raises:
        SiteUnavailableError: If the index is missing or has changed format.

    """
    index = sitemap_entries(client, outlet.base_url + outlet.sitemap) or []
    urls = [
        entry['loc']
        for entry in index
        if outlet.sub_sitemap_re and outlet.sub_sitemap_re.search(entry['loc'])
    ]
    if not urls and not client.stop.is_set():
        message = f'no usable sitemaps at {outlet.sitemap}'
        raise SiteUnavailableError(message)
    periods = ((url, _period(outlet, url)) for url in urls if url not in finished)
    return [
        (url, period)
        for url, period in periods
        if period is None or period.start >= SINCE
    ]


def sitemap_listings(
    outlet: Outlet, entries: list[dict[str, str]], period: Period | None
) -> Iterator[Listing]:
    """Keep the articles published since SINCE, with their dates and sections.

    Args:
        outlet (Outlet): Outlet settings.
        entries (list[dict[str, str]]): Entries from one sitemap.
        period (Period | None): The sitemap's own period, if it has one.

    Yields:
        Listing: One article.

    """
    for entry in entries:
        url = entry['loc']
        if not outlet.article_re or not outlet.article_re.match(url):
            continue
        if outlet.date_source == 'url':
            published, precision = _date_from_url(url), 'day'
        elif outlet.date_source == 'lastmod':
            published, precision = date_from_lastmod(entry['lastmod']), 'updated'
        else:
            published, precision = period or (None, '')
        if published is not None and published >= SINCE:
            yield _listing(outlet, url, published, precision)


def list_sitemaps(outlet: Outlet, client: PoliteClient) -> int:
    """Queue every article in an outlet's sitemaps.

    Sitemaps for past periods are read once, so a stopped run resumes and a later run
    only checks recent ones.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.

    Returns:
        int: Articles added.

    Raises:
        SiteUnavailableError: If the sitemaps hold no recognisable articles.

    """
    added = matched = 0
    unread = []
    with Archive() as archive:
        todo = sub_sitemaps(outlet, client, archive.sitemaps_read())
        for i, (url, period) in enumerate(todo, 1):
            entries = sitemap_entries(client, url)
            if client.stop.is_set():
                return added
            if entries is None:
                unread.append(url)
                logger.warning('%s: could not read %s', outlet.slug, url)
                continue
            found = list(sitemap_listings(outlet, entries, period))
            matched += len(found)
            added += archive.add_listings(outlet.slug, found)
            # An empty result may mean a changed format, so leave it to be read again.
            if found and period and period.closed():
                archive.mark_sitemap_read(url)
            if i % LOG_EVERY == 0 or i == len(todo):
                logger.info(
                    '%s: sitemap %d of %d, %d new', outlet.slug, i, len(todo), added
                )
    if unread:
        logger.warning(
            '%s: %d sitemaps unread, so the list has gaps. Run list again.',
            outlet.slug,
            len(unread),
        )
    if todo and not matched:
        message = 'the sitemaps held no articles, so their format may have changed'
        raise SiteUnavailableError(message)
    return added


# ---------- NUMBERED LIST PAGES ----------
def river_listings(
    outlet: Outlet, client: PoliteClient, page: int
) -> list[Listing] | None:
    """Read the articles linked from one numbered list page.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        page (int): Page number, 1 being the newest.

    Returns:
        list[Listing] | None: The outlet's own articles, of any date. None if the list
            has ended or the crawl was stopped.

    Raises:
        SiteUnavailableError: If the page is disallowed, refused or unrecognisable.

    """
    url = f'{outlet.base_url}/page/{page}/'
    if not client.allowed(url):
        message = f'robots.txt does not allow {url}'
        raise SiteUnavailableError(message)
    resp = client.get(url)
    if client.stop.is_set() or (resp is not None and resp.status_code == HTTP_NOT_FOUND):
        return None
    if resp is None or resp.status_code != HTTP_OK:
        status = 'no answer' if resp is None else resp.status_code
        message = f'{url}: {status}. Run list again to carry on from there'
        raise SiteUnavailableError(message)
    listings = {}
    for link in BeautifulSoup(resp.text, 'lxml').find_all('a', href=True):
        # Drops the query string and fragment.
        article_url = urljoin(
            url, urlsplit(str(link['href']))._replace(query='', fragment='').geturl()
        )
        match = outlet.article_re.match(article_url) if outlet.article_re else None
        if match:
            published = datetime.strptime(  # noqa: DTZ007
                f'{match["month"]} {match["year"]}', '%b %Y'
            ).date()
            listings[article_url] = _listing(outlet, article_url, published, 'month')
    if not listings:
        message = f'{url} held no articles, so its format may have changed'
        raise SiteUnavailableError(message)
    return list(listings.values())


def list_river(outlet: Outlet, client: PoliteClient) -> int:
    """Queue every article in an outlet's numbered list pages, newest first.

    New articles push older ones onto later pages, so a resumed run meets some articles
    twice but misses none. Once SINCE has been reached, later runs read only as far as the
    first page with nothing new.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.

    Returns:
        int: Articles added.

    """
    with Archive() as archive:
        page, complete = archive.river_progress(outlet.slug)
        if complete:
            return _river_update(outlet, client, archive)
        added = old_pages = 0
        seen: set[str] = set()
        while old_pages < OLD_PAGES_TO_STOP:
            listings = river_listings(outlet, client, page)
            if client.stop.is_set():
                return added
            if listings is None:
                break
            # Links pinned to every page would hide that the list has passed SINCE.
            fresh = [item for item in listings if item.url not in seen]
            seen.update(item.url for item in fresh)
            recent = [item for item in fresh if item.published_at >= SINCE.isoformat()]
            old_pages = 0 if recent else old_pages + 1
            added += archive.add_listings(outlet.slug, recent)
            if page % LOG_EVERY == 0:
                logger.info(
                    '%s: page %d, back to %s, %d new',
                    outlet.slug,
                    page,
                    min(item.published_at for item in listings)[:7],
                    added,
                )
            page += 1
            archive.save_river_progress(outlet.slug, page, complete=False)
        archive.save_river_progress(outlet.slug, 1, complete=True)
    return added


def _river_update(outlet: Outlet, client: PoliteClient, archive: Archive) -> int:
    """Add the articles published since the list was last completed.

    They are saved together at the end, so a stopped update leaves no hidden gap.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        archive (Archive): Open archive.

    Returns:
        int: Articles added.

    """
    found: list[Listing] = []
    page = 1
    while listings := river_listings(outlet, client, page):
        recent = [item for item in listings if item.published_at >= SINCE.isoformat()]
        if not archive.missing(item.url for item in recent):
            break
        found.extend(recent)
        page += 1
    return 0 if client.stop.is_set() else archive.add_listings(outlet.slug, found)
