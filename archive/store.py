"""SQLite store for the archive: one row per article, page content compressed.

Lives in data/, which is gitignored. Article text must never leave this machine.
"""

from __future__ import annotations

import hashlib
import sqlite3
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Self

from scrape.scrape import _canonic_url

if TYPE_CHECKING:
    from collections.abc import Iterable
    from types import TracebackType

ARCHIVE_DB = Path('./data/archive.db')

BUSY_TIMEOUT = 60
# A page that keeps failing is retried on later passes, up to this many times.
MAX_ATTEMPTS = 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS article (
  id             INTEGER PRIMARY KEY,
  outlet         TEXT NOT NULL,
  url            TEXT NOT NULL,
  url_canonical  TEXT NOT NULL UNIQUE,
  section        TEXT NOT NULL DEFAULT '',
  published_at   TEXT NOT NULL,
  date_precision TEXT NOT NULL
                 CHECK (date_precision IN ('second', 'day', 'month', 'quarter',
                                           'updated')),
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
CREATE TABLE IF NOT EXISTS sitemap_read (
  url TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS river (
  outlet    TEXT PRIMARY KEY,
  next_page INTEGER NOT NULL,
  complete  INTEGER NOT NULL DEFAULT 0
);
"""


class Listing(NamedTuple):
    """An article found in a sitemap or API, before its content is stored.

    Attributes:
        url (str): Article URL.
        published_at (str): ISO date or datetime.
        date_precision (str): 'second', 'day', 'month', 'quarter', or 'updated' if only
            the last update is known.
        section (str): Section name, if the URL gives one.
        is_core (bool): True if the capstone sampled this kind of section.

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

    def missing(self, urls: Iterable[str]) -> int:
        """Count the URLs that are not in the archive.

        Args:
            urls (Iterable[str]): Article URLs.

        Returns:
            int: How many are missing.

        """
        return sum(self.lookup(url) is None for url in urls)

    def sitemaps_read(self) -> set[str]:
        """List the finished sitemaps, whose period is over and which won't change.

        Returns:
            set[str]: Sitemap URLs.

        """
        return {row[0] for row in self.conn.execute('SELECT url FROM sitemap_read')}

    def mark_sitemap_read(self, url: str) -> None:
        """Record a sitemap that need not be read again.

        Args:
            url (str): Sitemap URL.

        """
        with self.conn:
            self.conn.execute('INSERT OR IGNORE INTO sitemap_read VALUES (?)', (url,))

    def river_progress(self, outlet: str) -> tuple[int, bool]:
        """Find where an outlet's numbered list pages were left.

        Args:
            outlet (str): Outlet slug.

        Returns:
            tuple[int, bool]: Next page to read, and whether its start was ever reached.

        """
        row = self.conn.execute(
            'SELECT next_page, complete FROM river WHERE outlet = ?', (outlet,)
        ).fetchone()
        return (row[0], bool(row[1])) if row else (1, False)

    def save_river_progress(self, outlet: str, next_page: int, *, complete: bool) -> None:
        """Record how far an outlet's numbered list pages have been read.

        Args:
            outlet (str): Outlet slug.
            next_page (int): Next page to read.
            complete (bool): True once SINCE has been reached.

        """
        with self.conn:
            self.conn.execute(
                'INSERT OR REPLACE INTO river VALUES (?, ?, ?)',
                (outlet, next_page, complete),
            )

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

    def pending(self, outlet: str) -> dict[str, int]:
        """List an outlet's unfetched articles.

        Args:
            outlet (str): Outlet slug.

        Returns:
            dict[str, int]: Canonical URL to row ID.

        """
        return dict(
            self.conn.execute(
                'SELECT url_canonical, id FROM article '
                "WHERE outlet = ? AND status = 'pending'",
                (outlet,),
            )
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
    def lookup(self, url: str) -> tuple[int, str] | None:
        """Find a listed article by URL.

        Args:
            url (str): Article URL.

        Returns:
            tuple[int, str] | None: Row ID and status, or None if it is not listed.

        """
        return self.conn.execute(
            'SELECT id, status FROM article WHERE url_canonical = ?', (_canonic_url(url),)
        ).fetchone()

    def date_range(self, outlet: str, status: str = '') -> tuple[str | None, str | None]:
        """Find the oldest and newest publication times listed for an outlet.

        Args:
            outlet (str): Outlet slug.
            status (str, optional): Only articles with this status. Defaults to all.

        Returns:
            tuple[str | None, str | None]: ISO times, or None for both if there are none.

        """
        return self.conn.execute(
            'SELECT min(published_at), max(published_at) FROM article '
            "WHERE outlet = ? AND ? IN ('', status)",
            (outlet, status),
        ).fetchone()

    def counts(self) -> list[tuple[str, str, int, int]]:
        """Count articles by outlet, status and whether the section is core.

        Returns:
            list[tuple[str, str, int, int]]: (outlet, status, is_core, articles).

        """
        return self.conn.execute(
            'SELECT outlet, status, is_core, count(*) FROM article GROUP BY 1, 2, 3'
        ).fetchall()
