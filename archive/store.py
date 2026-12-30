"""SQLite store for the archive: one row per article, page content compressed.

Lives in data/, which is gitignored. Article text must never leave this machine.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Self

from scrape.scrape import _canonic_url

if TYPE_CHECKING:
    from collections.abc import Iterable
    from types import TracebackType

logger = logging.getLogger(__name__)

ARCHIVE_DB = Path('./data/archive.db')
# The capstone's database. Only ever opened read-only.
CAPSTONE_DB = Path('./data/dataset.db')

BUSY_TIMEOUT = 60
# A page that keeps failing is retried on later passes, up to this many times.
MAX_ATTEMPTS = 3
LOG_EVERY = 500

_SCHEMA = """
CREATE TABLE IF NOT EXISTS article (
  id             INTEGER PRIMARY KEY,
  outlet         TEXT NOT NULL,
  url            TEXT NOT NULL,
  url_canonical  TEXT NOT NULL UNIQUE,
  section        TEXT NOT NULL DEFAULT '',
  published_at   TEXT NOT NULL,
  date_precision TEXT NOT NULL
                 CHECK (date_precision IN ('second', 'day', 'month', 'quarter')),
  is_core        INTEGER NOT NULL DEFAULT 1,
  shuffle_key    TEXT NOT NULL,
  status         TEXT NOT NULL DEFAULT 'pending'
                 CHECK (status IN ('pending', 'stored', 'gone', 'premium',
                                   'blocked', 'failed')),
  attempts       INTEGER NOT NULL DEFAULT 0,
  http_status    INTEGER,
  final_url      TEXT,
  fetched_at     TEXT
);
CREATE INDEX IF NOT EXISTS article_queue
  ON article (outlet, status, attempts, is_core DESC, shuffle_key);
CREATE TABLE IF NOT EXISTS page (
  article_id   INTEGER PRIMARY KEY REFERENCES article(id),
  kind         TEXT NOT NULL CHECK (kind IN ('html', 'wp-json')),
  content_zlib BLOB NOT NULL,
  content_hash TEXT NOT NULL
);
"""


class Listing(NamedTuple):
    """An article found in a sitemap or API, before its content is stored.

    Attributes:
        url (str): Article URL.
        published_at (str): ISO date or datetime.
        date_precision (str): 'second', 'day', 'month' or 'quarter'.
        section (str): Section name, if the URL gives one.
        is_core (bool): True if the capstone sampled this section.

    """

    url: str
    published_at: str
    date_precision: str
    section: str = ''
    is_core: bool = True


class Page(NamedTuple):
    """Fetched content for one article.

    Attributes:
        content (str): Page HTML, or one WordPress post as JSON.
        kind (str): 'html' or 'wp-json'.
        http_status (int): Response status.
        final_url (str): URL after redirects.

    """

    content: str
    kind: str
    http_status: int
    final_url: str


def _shuffle_key(canonical: str) -> str:
    """Give each URL a fixed pseudo-random position in the queue.

    Fetching in this order means a crawl stopped part-way holds a random sample of
    the outlet's whole period, not only its newest or oldest articles.

    Args:
        canonical (str): Canonical URL.

    Returns:
        str: Sort key.

    """
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def read_page(conn: sqlite3.Connection, article_id: int) -> str:
    """Read back one article's stored content.

    Args:
        conn (sqlite3.Connection): Connection to the archive.
        article_id (int): Article row ID.

    Returns:
        str: Page HTML or WordPress JSON.

    """
    row = conn.execute(
        'SELECT content_zlib FROM page WHERE article_id = ?', (article_id,)
    ).fetchone()
    return zlib.decompress(row[0]).decode()


class Archive:
    """Connection to the archive database. Use one per thread."""

    def __init__(self, path: Path = ARCHIVE_DB) -> None:
        """Open the archive, creating it if needed.

        Args:
            path (Path, optional): Database file. Defaults to ARCHIVE_DB.

        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=BUSY_TIMEOUT)
        self.conn.execute('PRAGMA journal_mode = WAL')
        self.conn.execute('PRAGMA foreign_keys = ON')
        self.conn.executescript(_SCHEMA)

    def __enter__(self) -> Self:
        """Return the open archive.

        Returns:
            Self: This archive.

        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the connection.

        Args:
            exc_type (type[BaseException] | None): Exception type, if any.
            exc (BaseException | None): Exception, if any.
            traceback (TracebackType | None): Traceback, if any.

        """
        self.conn.close()

    # ---------- LISTING ----------
    def add_listings(self, outlet: str, listings: Iterable[Listing]) -> int:
        """Queue articles that are not in the archive yet.

        Args:
            outlet (str): Outlet slug.
            listings (Iterable[Listing]): Articles to queue.

        Returns:
            int: How many were new.

        """
        before = self.conn.total_changes
        with self.conn:
            self.conn.executemany(
                'INSERT OR IGNORE INTO article (outlet, url, url_canonical, section, '
                'published_at, date_precision, is_core, shuffle_key) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    (
                        outlet,
                        item.url,
                        canonical := _canonic_url(item.url),
                        item.section,
                        item.published_at,
                        item.date_precision,
                        item.is_core,
                        _shuffle_key(canonical),
                    )
                    for item in listings
                ),
            )
        return self.conn.total_changes - before

    def next_pending(self, outlet: str, *, core_only: bool) -> tuple[int, str] | None:
        """Pick the next article to fetch: sampled sections first, then the rest.

        Args:
            outlet (str): Outlet slug.
            core_only (bool): Leave out sections the capstone did not sample.

        Returns:
            tuple[int, str] | None: Article ID and URL, or None if the queue is empty.

        """
        return self.conn.execute(
            "SELECT id, url FROM article WHERE outlet = ? AND status = 'pending' "
            'AND is_core >= ? ORDER BY attempts, is_core DESC, shuffle_key LIMIT 1',
            (outlet, int(core_only)),
        ).fetchone()

    # ---------- RESULTS ----------
    def store(self, article_id: int, page: Page, fetched_at: str = '') -> None:
        """Save an article's content and mark it stored, in one transaction.

        Args:
            article_id (int): Article row ID.
            page (Page): Fetched content.
            fetched_at (str, optional): ISO timestamp. Defaults to now.

        """
        raw = page.content.encode('utf-8', 'replace')
        with self.conn:
            self.conn.execute(
                'INSERT OR REPLACE INTO page VALUES (?, ?, ?, ?)',
                (
                    article_id,
                    page.kind,
                    zlib.compress(raw),
                    hashlib.sha256(raw).hexdigest(),
                ),
            )
            self.conn.execute(
                "UPDATE article SET status = 'stored', http_status = ?, final_url = ?, "
                'fetched_at = ? WHERE id = ?',
                (
                    page.http_status,
                    page.final_url,
                    fetched_at or datetime.now(UTC).isoformat(),
                    article_id,
                ),
            )

    def mark(self, article_id: int, status: str, http_status: int | None = None) -> None:
        """Record why an article has no stored content.

        Args:
            article_id (int): Article row ID.
            status (str): 'gone', 'premium' or 'blocked'.
            http_status (int | None, optional): Response status, if there was one.

        """
        with self.conn:
            self.conn.execute(
                'UPDATE article SET status = ?, http_status = ?, fetched_at = ? '
                'WHERE id = ?',
                (status, http_status, datetime.now(UTC).isoformat(), article_id),
            )

    def mark_attempt(self, article_id: int, http_status: int | None) -> None:
        """Count a failed fetch, giving up after MAX_ATTEMPTS.

        Args:
            article_id (int): Article row ID.
            http_status (int | None): Response status, or None if there was none.

        """
        with self.conn:
            self.conn.execute(
                'UPDATE article SET attempts = attempts + 1, http_status = ?, '
                "status = CASE WHEN attempts + 1 >= ? THEN 'failed' ELSE status END "
                'WHERE id = ?',
                (http_status, MAX_ATTEMPTS, article_id),
            )

    # ---------- LOOKUPS ----------
    def lookup(self, url: str) -> tuple[int, str]:
        """Find a listed article by URL.

        Args:
            url (str): Article URL.

        Returns:
            tuple[int, str]: Row ID and status.

        """
        return self.conn.execute(
            'SELECT id, status FROM article WHERE url_canonical = ?', (_canonic_url(url),)
        ).fetchone()

    def latest(self, outlet: str) -> str | None:
        """Find the newest publication time held for an outlet.

        Args:
            outlet (str): Outlet slug.

        Returns:
            str | None: ISO datetime, or None if the outlet has no articles.

        """
        return self.conn.execute(
            'SELECT max(published_at) FROM article WHERE outlet = ?', (outlet,)
        ).fetchone()[0]

    def counts(self) -> list[tuple[str, str, int, int]]:
        """Count articles by outlet, status and whether the section is core.

        Returns:
            list[tuple[str, str, int, int]]: (outlet, status, is_core, articles).

        """
        return self.conn.execute(
            'SELECT outlet, status, is_core, count(*) FROM article GROUP BY 1, 2, 3'
        ).fetchall()


def reuse_capstone_pages(archive: Archive, source: Path = CAPSTONE_DB) -> int:
    """Copy pages the capstone already fetched, so they aren't requested again.

    Only listed, still-pending articles are filled in. The capstone database is opened
    read-only.

    Args:
        archive (Archive): Open archive.
        source (Path, optional): Capstone database. Defaults to CAPSTONE_DB.

    Returns:
        int: Pages copied.

    """
    if not source.exists():
        logger.warning('no capstone database at %s', source)
        return 0
    wanted = dict(
        archive.conn.execute(
            "SELECT url_canonical, id FROM article WHERE status = 'pending'"
        )
    )
    copied = 0
    capstone = sqlite3.connect(f'file:{source}?mode=ro', uri=True, timeout=BUSY_TIMEOUT)
    try:
        rows = capstone.execute(
            'SELECT a.url_canonical, a.url, r.raw_html, r.http_status, r.fetched_date '
            'FROM article a JOIN raw_page r ON r.article_id = a.id '
            "WHERE a.source_feed = 'sitemap' AND r.http_status = 200"
        )
        for canonical, url, html, status, fetched in rows:
            article_id = wanted.get(canonical)
            if article_id is None:
                continue
            archive.store(article_id, Page(html, 'html', status, url), fetched)
            copied += 1
            if copied % LOG_EVERY == 0:
                logger.info('reused %d capstone pages', copied)
    finally:
        capstone.close()
    logger.info('reused %d capstone pages in total', copied)
    return copied
