"""Fetch every article in the crawl's inventories, rather than a sample of them.

Uses the same tables as dataset.db, in a separate file, so the capstone's corpus stays as
it is. Pages are compressed, because there are over a million of them. The file is in
data/, which is gitignored: article text must never leave this machine.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import zlib
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime, time
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from crawl.client import DELAY_RANGE, HTTP_OK, SiteUnavailableError
from crawl.inventory import ARCHIVE_DIR, Inventory
from crawl.wordpress import POSTS_PER_REQUEST, walk_posts
from scrape.gript_rest import _REST_FIELDS, _is_premium
from scrape.scrape import DB_PATH, _canonic_url, _outlet_id
from scrape.web_archive import find_copies, saved_time

if TYPE_CHECKING:
    import requests

    from crawl.client import PoliteClient
    from crawl.inventory import Article
    from crawl.outlets import Outlet

logger = logging.getLogger(__name__)

# ---------- CONFIG ----------
ARCHIVE_DB = ARCHIVE_DIR / 'archive.db'
# The capstone's database. Only ever opened read-only.
CAPSTONE_DB = Path(DB_PATH)
SCHEMA = Path(__file__).with_name('schema.sql')
BUSY_TIMEOUT = 60

# Numeric author ID only. It counts bylines without storing a name.
ARTICLE_FIELDS = (*_REST_FIELDS, 'author')

GONE_STATUSES = frozenset({404, 410})
# A page that fails is tried again on the next run, up to this many times in all.
MAX_ATTEMPTS = 3
# Failures in a row before leaving the site alone.
MAX_CONSECUTIVE_FAILURES = 5
LOG_EVERY = 100

SECONDS_PER_DAY = 86_400
# Typical response time on top of the polite delay.
RESPONSE_SECONDS = 0.5


class Page(NamedTuple):
    """Fetched content for one article.

    Attributes:
        content (str): Page HTML, or one WordPress post as JSON.
        final_url (str): URL after redirects.
        source_feed (str): How the article was found. 'wp-rest' means JSON content, and
            'web-archive' is followed by when the copy was saved.
        fetched_date (str): ISO timestamp, or '' for now.

    """

    content: str
    final_url: str
    source_feed: str
    fetched_date: str = ''


# ---------- DATABASE ----------
def create_db(path: Path = ARCHIVE_DB) -> None:
    """Create the archive database if it doesn't exist.

    Args:
        path (Path, optional): Database file. Defaults to ARCHIVE_DB.

    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=BUSY_TIMEOUT)) as conn:
        # Lets each site's thread write without blocking the others for long.
        conn.execute('PRAGMA journal_mode = WAL')
        conn.executescript(SCHEMA.read_text(encoding='utf-8'))


def _connect(path: Path = ARCHIVE_DB) -> sqlite3.Connection:
    """Open the archive. Use one connection per thread.

    Args:
        path (Path, optional): Database file. Defaults to ARCHIVE_DB.

    Returns:
        sqlite3.Connection: Connection to the archive.

    """
    conn = sqlite3.connect(path, timeout=BUSY_TIMEOUT)
    conn.execute('PRAGMA foreign_keys = ON')
    return conn


def _store(conn: sqlite3.Connection, oid: int, canonical: str, page: Page) -> None:
    """Save one article and its page, in one transaction.

    Args:
        conn (sqlite3.Connection): Connection to the archive.
        oid (int): Outlet ID.
        canonical (str): Canonical form of the listed URL.
        page (Page): Fetched content.

    """
    raw = page.content.encode('utf-8', 'replace')
    fetched = page.fetched_date or datetime.now(UTC).isoformat()
    with conn:
        cur = conn.execute(
            'INSERT INTO article '
            '(outlet_id, url, url_canonical, source_feed, scraped_date) '
            'VALUES (?, ?, ?, ?, ?)',
            (oid, page.final_url, canonical, page.source_feed, fetched),
        )
        conn.execute(
            'INSERT INTO raw_page '
            '(article_id, raw_html, http_status, content_hash, fetched_date) '
            'VALUES (?, ?, ?, ?, ?)',
            (
                cur.lastrowid,
                zlib.compress(raw),
                HTTP_OK,
                hashlib.sha256(raw).hexdigest(),
                fetched,
            ),
        )
        conn.execute('DELETE FROM skipped WHERE url_canonical = ?', (canonical,))


def _skip(
    conn: sqlite3.Connection,
    oid: int,
    canonical: str,
    reason: str,
    http_status: int | None = None,
) -> None:
    """Record why an article has no stored page.

    Args:
        conn (sqlite3.Connection): Connection to the archive.
        oid (int): Outlet ID.
        canonical (str): Canonical form of the listed URL.
        reason (str): 'premium', 'gone', 'blocked' or 'failed'.
        http_status (int | None, optional): Response status, if there was one.

    """
    with conn:
        conn.execute(
            'INSERT INTO skipped '
            '(url_canonical, outlet_id, reason, http_status, tried_date) '
            'VALUES (?, ?, ?, ?, ?) ON CONFLICT (url_canonical) DO UPDATE SET '
            'reason = excluded.reason, http_status = excluded.http_status, '
            'tried_date = excluded.tried_date, attempts = attempts + 1',
            (canonical, oid, reason, http_status, datetime.now(UTC).isoformat()),
        )


# ---------- QUEUE ----------
def _left_out_of_sample(outlet: Outlet, section: str) -> bool:
    """Check whether the capstone left this kind of section out of its sample.

    Args:
        outlet (Outlet): Outlet settings.
        section (str): Section from the inventory.

    Returns:
        bool: True for sport, business, property and similar.

    """
    # Imported here because sample.py refuses to load while its pre-ChatGPT draw is on.
    from sample.sample import EXAMINER_EXCLUDE, RTE_EXCLUDE  # noqa: PLC0415

    if outlet.slug != 'rte':
        return section in EXAMINER_EXCLUDE
    top, _, category = section.partition('/')
    return top != 'news' or category == 'nuacht' or category in RTE_EXCLUDE


def _shuffle_key(canonical: str) -> str:
    """Give each URL a fixed pseudo-random position in the queue.

    Fetching in this order means a run stopped part-way holds a random sample of the
    outlet's whole period, not only its newest or oldest articles.

    Args:
        canonical (str): Canonical URL.

    Returns:
        str: Sort key.

    """
    return hashlib.sha256(canonical.encode()).hexdigest()


def _waiting(
    conn: sqlite3.Connection, outlet: Outlet, *, core_only: bool = False
) -> dict[str, Article]:
    """List an outlet's unfetched articles: the capstone's sections first, then the rest.

    Args:
        conn (sqlite3.Connection): Connection to the archive.
        outlet (Outlet): Outlet settings.
        core_only (bool, optional): Leave out sport, business and similar sections.

    Returns:
        dict[str, Article]: Articles by canonical URL, in the order to fetch them.

    """
    oid = _outlet_id(conn, outlet.slug)
    done = {
        row[0]
        for row in conn.execute(
            'SELECT url_canonical FROM article WHERE outlet_id = ? UNION ALL '
            'SELECT url_canonical FROM skipped WHERE outlet_id = ? '
            "AND (reason != 'failed' OR attempts >= ?)",
            (oid, oid, MAX_ATTEMPTS),
        )
    }
    queue = []
    for article in Inventory(outlet.slug).articles():
        canonical = _canonic_url(article.url)
        later = _left_out_of_sample(outlet, article.section)
        if canonical not in done and not (core_only and later):
            queue.append((later, _shuffle_key(canonical), canonical, article))
    queue.sort(key=lambda item: item[:2])
    return {canonical: article for _, _, canonical, article in queue}


# ---------- PAGE BY PAGE ----------
def _reuse_capstone_pages(
    conn: sqlite3.Connection, outlet: Outlet, waiting: dict[str, Article]
) -> None:
    """Copy pages the capstone already fetched, so they aren't requested again.

    Args:
        conn (sqlite3.Connection): Connection to the archive.
        outlet (Outlet): Outlet settings.
        waiting (dict[str, Article]): Unfetched articles. Reused ones are removed.

    """
    if not CAPSTONE_DB.exists():
        return
    oid = _outlet_id(conn, outlet.slug)
    uri = f'file:{CAPSTONE_DB}?mode=ro'
    with closing(sqlite3.connect(uri, uri=True, timeout=BUSY_TIMEOUT)) as capstone:
        held = [
            (capstone_id, canonical)
            for capstone_id, canonical in capstone.execute(
                'SELECT a.id, a.url_canonical FROM article a '
                'JOIN outlet o ON o.id = a.outlet_id '
                'JOIN raw_page r ON r.article_id = a.id '
                'WHERE o.name = ? AND r.http_status = ?',
                (outlet.slug, HTTP_OK),
            )
            if canonical in waiting
        ]
        for capstone_id, canonical in held:
            page = Page(
                *capstone.execute(
                    'SELECT r.raw_html, a.url, a.source_feed, r.fetched_date '
                    'FROM raw_page r JOIN article a ON a.id = r.article_id '
                    'WHERE a.id = ?',
                    (capstone_id,),
                ).fetchone()
            )
            _save_html(conn, outlet, oid, canonical, page)
            del waiting[canonical]
    if held:
        logger.info('%s: reused %d pages from the capstone', outlet.slug, len(held))


def _save_html(
    conn: sqlite3.Connection, outlet: Outlet, oid: int, canonical: str, page: Page
) -> str:
    """Save an article page, unless it is for subscribers only.

    Args:
        conn (sqlite3.Connection): Connection to the archive.
        outlet (Outlet): Outlet settings.
        oid (int): Outlet ID.
        canonical (str): Canonical form of the listed URL.
        page (Page): The page.

    Returns:
        str: 'stored' or 'premium'.

    """
    if outlet.subscriber_only and outlet.subscriber_only(page.content):
        _skip(conn, oid, canonical, 'premium', HTTP_OK)
        return 'premium'
    _store(conn, oid, canonical, page)
    return 'stored'


def _record(
    conn: sqlite3.Connection,
    outlet: Outlet,
    article: Article,
    resp: requests.Response | None,
) -> str:
    """Save the result of one page request.

    Args:
        conn (sqlite3.Connection): Connection to the archive.
        outlet (Outlet): Outlet settings.
        article (Article): The listed article.
        resp (requests.Response | None): The response, or None if there was none.

    Returns:
        str: 'stored', 'premium', 'gone' or 'failed'.

    """
    oid = _outlet_id(conn, outlet.slug)
    canonical = _canonic_url(article.url)
    if resp is not None and resp.status_code == HTTP_OK:
        page = Page(resp.text, resp.url, outlet.method)
        if outlet.web_archive:
            source = f'web-archive {saved_time(resp.url)}'
            page = Page(resp.text, article.url, source)
        return _save_html(conn, outlet, oid, canonical, page)
    status = None if resp is None else resp.status_code
    reason = 'gone' if status in GONE_STATUSES else 'failed'
    _skip(conn, oid, canonical, reason, status)
    return reason


def scrape_pages(
    outlet: Outlet,
    client: PoliteClient,
    limit: int | None = None,
    *,
    core_only: bool = False,
) -> Counter[str]:
    """Fetch an outlet's listed article pages one at a time.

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
    with closing(_connect()) as conn:
        waiting = _waiting(conn, outlet, core_only=core_only)
        _reuse_capstone_pages(conn, outlet, waiting)
        logger.info('%s: %d articles to fetch', outlet.slug, len(waiting))
        queue = dict(islice(waiting.items(), limit))
        addresses = {article.url: article.url for article in queue.values()}
        if outlet.web_archive:
            addresses = find_copies(client, addresses)
        for canonical, article in queue.items():
            address = addresses.get(article.url)
            if address is None:
                # Tried again on the next run, in case a copy has been saved by then.
                _skip(conn, _outlet_id(conn, outlet.slug), canonical, 'failed')
                outcomes['no saved copy'] += 1
                continue
            if not client.allowed(address):
                _skip(conn, _outlet_id(conn, outlet.slug), canonical, 'blocked')
                outcomes['blocked'] += 1
                continue
            resp = client.get(address)
            # A stop signal is not the site's failure, so leave the article waiting.
            if client.stop.is_set() and resp is None:
                break
            outcome = _record(conn, outlet, article, resp)
            outcomes[outcome] += 1
            failures = failures + 1 if outcome == 'failed' else 0
            if failures >= MAX_CONSECUTIVE_FAILURES:
                message = f'{failures} failures in a row'
                raise SiteUnavailableError(message)
            if outcomes.total() % LOG_EVERY == 0:
                logger.info('%s: %s', outlet.slug, dict(outcomes))
    return outcomes


# ---------- WORDPRESS ----------
def scrape_wordpress(
    outlet: Outlet, client: PoliteClient, limit: int | None = None
) -> Counter[str]:
    """Fetch a WordPress outlet's listed articles in batches, oldest first.

    Args:
        outlet (Outlet): Outlet settings.
        client (PoliteClient): The outlet's session.
        limit (int | None, optional): Stop after about this many articles.

    Returns:
        Counter[str]: Articles by outcome.

    """
    outcomes: Counter[str] = Counter()
    with closing(_connect()) as conn:
        oid = _outlet_id(conn, outlet.slug)
        waiting = _waiting(conn, outlet)
        logger.info('%s: %d articles to fetch', outlet.slug, len(waiting))
        if not waiting:
            return outcomes
        start = min(article.pub_date for article in waiting.values())
        for posts in walk_posts(
            client, datetime.combine(start, time.min), ARTICLE_FIELDS
        ):
            for post in posts:
                canonical = _canonic_url(post['link'])
                if waiting.pop(canonical, None) is None:
                    continue
                if _is_premium(post):
                    # The API returns only a teaser for subscriber articles.
                    _skip(conn, oid, canonical, 'premium', HTTP_OK)
                    outcomes['premium'] += 1
                else:
                    content = json.dumps(post, ensure_ascii=False)
                    page = Page(content, post['link'], outlet.method)
                    _store(conn, oid, canonical, page)
                    outcomes['stored'] += 1
            day = posts[-1]['date'][:10]
            logger.info('%s: up to %s %s', outlet.slug, day, dict(outcomes))
            if not waiting or (limit is not None and outcomes.total() >= limit):
                return outcomes
        if not client.stop.is_set():
            # Listed earlier, but no longer offered by the site.
            for canonical in waiting:
                _skip(conn, oid, canonical, 'gone')
            outcomes['gone'] += len(waiting)
    return outcomes


# ---------- STATUS ----------
def status(outlets: list[Outlet]) -> None:
    """Print each outlet's progress and the time its remaining articles will take.

    Args:
        outlets (list[Outlet]): Outlets to report.

    """
    seconds_each = sum(DELAY_RANGE) / 2 + RESPONSE_SECONDS
    with closing(_connect()) as conn:
        for outlet in outlets:
            oid = _outlet_id(conn, outlet.slug)
            stored = conn.execute(
                'SELECT count(*) FROM article WHERE outlet_id = ?', (oid,)
            ).fetchone()[0]
            skipped = conn.execute(
                'SELECT reason, count(*) FROM skipped WHERE outlet_id = ? '
                "AND (reason != 'failed' OR attempts >= ?) GROUP BY reason",
                (oid, MAX_ATTEMPTS),
            ).fetchall()
            waiting = len(_waiting(conn, outlet))
            requests_left = (
                waiting / POSTS_PER_REQUEST if outlet.method == 'wp-rest' else waiting
            )
            days = requests_left * seconds_each / SECONDS_PER_DAY
            print(
                f'{outlet.slug}: {stored:,} stored, {waiting:,} to fetch '
                f'(about {days:.1f} days)'
            )
            if skipped:
                reasons = ', '.join(f'{count:,} {reason}' for reason, count in skipped)
                print(f'  not available: {reasons}')
