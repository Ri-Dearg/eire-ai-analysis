"""List every article an outlet has published since 2019, without fetching any."""

from __future__ import annotations

import logging
import re
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, NamedTuple
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup

from crawl.client import HTTP_OK, SiteUnavailableError, describe
from crawl.inventory import Article, Inventory, _clean_url, release_period
from crawl.outlets import SINCE
from crawl.wordpress import walk_posts

if TYPE_CHECKING:
    from collections.abc import Iterator

    from crawl.client import PoliteClient
    from crawl.outlets import Outlet

logger = logging.getLogger(__name__)

# ---------- CONFIG ----------
# Publication date embedded in a URL path: /YYYY/MMDD/ or /YYYY/MM/DD/.
_URL_DATE_RE = re.compile(r'/(\d{4})/(\d{2})/?(\d{2})/')

MONTHS_PER_QUARTER = 3
# Days after a sitemap's first day when it can be considered complete.
PERIOD_CLOSED_AFTER = {
    'day': timedelta(days=2),
    'month': timedelta(days=33),
    'quarter': timedelta(days=95),
}

HTTP_NOT_FOUND = 404
# List pages in a row with only articles older than SINCE before the end is accepted.
OLD_PAGES_TO_STOP = 3
# Noted in the crawl log once the list pages have been read back to SINCE.
LIST_COMPLETE = 'complete'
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


# ---------- FETCH / PARSE ----------
def _parse_sitemap(xml: str) -> list[dict[str, str]]:
    """Extract the <loc> URLs from a sitemap or a sitemap index.

    Args:
        xml (str): Raw sitemap XML.

    Returns:
        list[dict[str, str]]: The <loc> and <lastmod> values.

    """
    soup = BeautifulSoup(xml, 'xml')
    xml_keys: list[dict[str, str]] = []
    for element in soup.find_all(['url', 'sitemap']):
        loc = element.find('loc')
        if not loc:
            continue
        lastmod = element.find('lastmod')
        xml_keys.append(
            {
                'loc': loc.text.strip(),
                'lastmod': lastmod.text.strip() if lastmod else '',
            }
        )
    return xml_keys


def sitemap_entries(client: PoliteClient, url: str) -> list[dict[str, str]] | None:
    """Fetch a sitemap or sitemap index and return its entries.

    Args:
        client (PoliteClient): The outlet's session.
        url (str): Sitemap URL.

    Returns:
        list[dict[str, str]] | None: Entries with loc and lastmod, none if there is no
            such sitemap, or None if it could not be read.

    """
    resp = client.get(url)
    if resp is not None and resp.status_code == HTTP_NOT_FOUND:
        # RTE's index always lists one sitemap past the end of its archive.
        logger.warning('%s does not exist, skipping it', url)
        return []
    if resp is None or resp.status_code != HTTP_OK:
        if not client.stop.is_set():
            logger.warning('%s: %s', url, describe(resp))
        return None
    if '<urlset' not in resp.text and '<sitemapindex' not in resp.text:
        logger.warning('%s is not a sitemap', url)
        return None
    return _parse_sitemap(resp.text)


# ---------- ORGANISE ----------
def date_from_lastmod(lastmod: str) -> date | None:
    """Parse a sitemap <lastmod> value into a date.

    Args:
        lastmod (str): The <lastmod> string (may be empty).

    Returns:
        date | None: Parsed date, or None if absent or invalid.

    """
    if len(lastmod) < len('YYYY-MM-DD'):
        return None
    try:
        return date(int(lastmod[:4]), int(lastmod[5:7]), int(lastmod[8:10]))
    except ValueError:
        return None


def _date_from_url(loc: str) -> date | None:
    """Extract the publication date from a URL path.

    Args:
        loc (str): Article URL.

    Returns:
        date | None: Parsed publication date.

    """
    # Use regex to find the date segments in the URL.
    date_string = _URL_DATE_RE.search(loc)
    if not date_string:
        return None
    try:
        return date(int(date_string[1]), int(date_string[2]), int(date_string[3]))
    except ValueError:
        return None


def _article(outlet: Outlet, url: str, published: date, precision: str) -> Article:
    """Describe one article, with its section.

    Args:
        outlet (Outlet): Outlet settings.
        url (str): Article URL.
        published (date): Publication date, or the first day of its month or quarter.
        precision (str): How exact the date is.

    Returns:
        Article: The article.

    """
    return Article(
        url=url,
        clean_url=_clean_url(url),
        pub_date=published,
        period=release_period(published, precision),
        precision=precision,
        section=outlet.section(url) if outlet.section else '',
    )


# ---------- SITEMAPS ----------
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


def sitemap_articles(
    outlet: Outlet, entries: list[dict[str, str]], period: Period | None
) -> Iterator[Article]:
    """Keep the articles published since SINCE, with their dates and sections.

    Args:
        outlet (Outlet): Outlet settings.
        entries (list[dict[str, str]]): Entries from one sitemap.
        period (Period | None): The sitemap's own period, if it has one.

    Yields:
        Article: One article.

    """
    for entry in entries:
        url = entry['loc']
        if not outlet.article_re or not outlet.article_re.match(url):
            continue
        in_url = _date_from_url(url) if outlet.date_source == 'url' else None
        if in_url:
            # A sitemap may list a later update, and a link may carry a later reissue.
            published = min(in_url, period.start) if period else in_url
            precision = 'day'
        elif outlet.date_source == 'lastmod':
            published, precision = date_from_lastmod(entry['lastmod']), 'updated'
        else:
            published, precision = period or (None, '')
        if published is not None and published >= SINCE:
            yield _article(outlet, url, published, precision)


def crawl_sitemaps(outlet: Outlet, client: PoliteClient, inventory: Inventory) -> int:
    """List every article in an outlet's sitemaps.

    Sitemaps for past periods are read once, so a stopped run resumes and a later run
    only checks recent ones.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        inventory (Inventory): The outlet's article list.

    Returns:
        int: Articles added.

    Raises:
        SiteUnavailableError: If a sitemap could not be read, or none held articles.

    """
    added = matched = unread = 0
    todo = sub_sitemaps(outlet, client, inventory.finished)
    for i, (url, period) in enumerate(todo, 1):
        entries = sitemap_entries(client, url)
        if client.stop.is_set():
            return added
        if entries is None:
            unread += 1
            continue
        found = list(sitemap_articles(outlet, entries, period))
        matched += len(found)
        added += inventory.add(found)
        # An empty result may mean a changed format, so leave it to be read again.
        if found and period and period.closed():
            inventory.finish(url)
        if i % LOG_EVERY == 0 or i == len(todo):
            logger.info('%s: sitemap %d of %d, %d new', outlet.slug, i, len(todo), added)
    if todo and not matched:
        message = 'the sitemaps held no articles, so their format may have changed'
        raise SiteUnavailableError(message)
    if unread:
        message = f'{unread} sitemaps unread, so the list has gaps. Run crawl again'
        raise SiteUnavailableError(message)
    return added


# ---------- NUMBERED LIST PAGES ----------
def _list_page_url(outlet: Outlet, page: int) -> str:
    """Build a numbered list page's URL.

    Args:
        outlet (Outlet): Outlet settings.
        page (int): Page number, 1 being the newest.

    Returns:
        str: The URL.

    """
    return f'{outlet.base_url}/page/{page}/'


def list_page_articles(
    outlet: Outlet, client: PoliteClient, page: int
) -> list[Article] | None:
    """Read the articles linked from one numbered list page.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        page (int): Page number, 1 being the newest.

    Returns:
        list[Article] | None: The outlet's own articles, of any date. None if the list
            has ended or the crawl was stopped.

    Raises:
        SiteUnavailableError: If the page is disallowed, refused or unrecognisable.

    """
    url = _list_page_url(outlet, page)
    if not client.allowed(url):
        message = f'robots.txt does not allow {url}'
        raise SiteUnavailableError(message)
    resp = client.get(url)
    if client.stop.is_set() or (resp is not None and resp.status_code == HTTP_NOT_FOUND):
        return None
    if resp is None or resp.status_code != HTTP_OK:
        message = f'{url}: {describe(resp)}. Run crawl again to carry on from there'
        raise SiteUnavailableError(message)
    articles = {}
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
            articles[article_url] = _article(outlet, article_url, published, 'month')
    if not articles:
        message = f'{url} held no articles, so its format may have changed'
        raise SiteUnavailableError(message)
    return list(articles.values())


def crawl_list_pages(outlet: Outlet, client: PoliteClient, inventory: Inventory) -> int:
    """List every article in an outlet's numbered list pages, newest first.

    New articles push older ones onto later pages, so a resumed run meets some articles
    twice but misses none. Once SINCE has been reached, later runs read only as far as the
    first page with nothing new.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        inventory (Inventory): The outlet's article list.

    Returns:
        int: Articles added.

    """
    if LIST_COMPLETE in inventory.finished:
        return _update_list_pages(outlet, client, inventory)
    added = old_pages = 0
    page = len(inventory.finished) + 1
    seen: set[str] = set()
    while old_pages < OLD_PAGES_TO_STOP:
        articles = list_page_articles(outlet, client, page)
        if client.stop.is_set():
            return added
        if articles is None:
            break
        # Links pinned to every page would hide that the list has passed SINCE.
        fresh = [article for article in articles if article.url not in seen]
        seen.update(article.url for article in fresh)
        recent = [article for article in fresh if article.pub_date >= SINCE]
        old_pages = 0 if recent else old_pages + 1
        added += inventory.add(recent)
        if page % LOG_EVERY == 0:
            oldest = min((article.pub_date for article in fresh), default='?')
            logger.info('%s: page %d, back to %s', outlet.slug, page, oldest)
        inventory.finish(_list_page_url(outlet, page))
        page += 1
    inventory.finish(LIST_COMPLETE)
    return added


def _update_list_pages(outlet: Outlet, client: PoliteClient, inventory: Inventory) -> int:
    """Add the articles published since the list was last completed.

    They are saved together at the end, so a stopped update leaves no hidden gap.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        inventory (Inventory): The outlet's article list.

    Returns:
        int: Articles added.

    """
    found: list[Article] = []
    page = 1
    while articles := list_page_articles(outlet, client, page):
        new = inventory.missing(item for item in articles if item.pub_date >= SINCE)
        if not new:
            break
        found.extend(new)
        page += 1
    return 0 if client.stop.is_set() else inventory.add(found)


# ---------- WORDPRESS ----------
def crawl_wordpress(outlet: Outlet, client: PoliteClient, inventory: Inventory) -> int:
    """List every article in a WordPress outlet's API, oldest first.

    Starts from the newest day already listed, so a stopped run resumes.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        inventory (Inventory): The outlet's article list.

    Returns:
        int: Articles added.

    """
    added = 0
    start = datetime.combine(inventory.newest or SINCE, time.min)
    for posts in walk_posts(client, start, ('date', 'link')):
        added += inventory.add(
            _article(outlet, post['link'], date.fromisoformat(post['date'][:10]), 'day')
            for post in posts
        )
        logger.info('%s: listed up to %s', outlet.slug, posts[-1]['date'][:10])
    return added


# ---------- MAIN FUNCTION ----------
CRAWLERS = {
    'wp-rest': crawl_wordpress,
    'sitemap': crawl_sitemaps,
    'pages': crawl_list_pages,
}


def crawl(outlet: Outlet, client: PoliteClient) -> str:
    """List every article one outlet has published since SINCE.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.

    Returns:
        str: What was added, and where.

    """
    inventory = Inventory(outlet.slug)
    added = CRAWLERS[outlet.method](outlet, client, inventory)
    return f'{added:,} new articles in {inventory.csv_path}'
