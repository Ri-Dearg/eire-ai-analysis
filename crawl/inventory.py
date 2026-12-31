"""Each outlet's article list on disk, saved as the crawl goes so it can be resumed."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

# Kept apart from the capstone's own inventories and database in data/.
ARCHIVE_DIR = Path('./data/archive')

CHATGPT_RELEASE = date(2022, 11, 30)

COLUMNS = ('url', 'published_date', 'year', 'period', 'precision', 'section')

# Months covered by a date that is only the first day of its month or quarter.
_MONTHS_COVERED = {'month': 1, 'quarter': 3}
_MONTHS_PER_YEAR = 12


def _clean_url(url: str) -> str:
    """Return a cleaned version of the URL for deduplication.

    Args:
        url (str): URL from the sitemap.

    Returns:
        str: Normalised key.

    """
    return url.strip().split('#', 1)[0].rstrip('/')


def release_period(published: date, precision: str) -> str:
    """Place an article before or after the ChatGPT release.

    Args:
        published (date): Publication date, or the first day of its month or quarter.
        precision (str): 'day', 'month', 'quarter' or 'updated'.

    Returns:
        str: 'pre' or 'post', or '' if the date is too coarse to tell.

    """
    if precision == 'updated':
        # Published on or before this date.
        return 'pre' if published < CHATGPT_RELEASE else ''
    if published >= CHATGPT_RELEASE:
        return 'post'
    if precision == 'day':
        return 'pre'
    months = published.year * _MONTHS_PER_YEAR + published.month - 1
    end = months + _MONTHS_COVERED[precision]
    next_start = date(end // _MONTHS_PER_YEAR, end % _MONTHS_PER_YEAR + 1, 1)
    return 'pre' if next_start <= CHATGPT_RELEASE else ''


@dataclass(frozen=True)
class Article:
    """A single sampleable article and its data.

    Attributes:
        url (str): The article URL as found in the sitemap.
        clean_url (str): Lightly normalised URL used to prevent duplicates.
            Authoritative canonicalisation happens in raw_scraper.
        pub_date (date): Publication date.
        period (str): 'pre' or 'post', relative to the ChatGPT release.
        precision (str): 'day' if pub_date is exact. 'month' or 'quarter' if it is the
            first day of one, 'updated' if only the last update is known.
        section (str): Section name, if the URL gives one.

    """

    url: str
    clean_url: str
    pub_date: date
    period: str
    precision: str = 'day'
    section: str = ''


@dataclass
class Inventory:
    """One outlet's article list, and the sitemaps or list pages already read.

    Attributes:
        slug (str): Outlet slug, used in the file names.
        folder (Path): Directory holding the files.
        newest (date | None): Latest publication date listed.
        finished (set[str]): Sitemaps and list pages that need not be read again.

    """

    slug: str
    folder: Path = ARCHIVE_DIR
    newest: date | None = None
    finished: set[str] = field(default_factory=set)
    _captured: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        """Load what earlier runs saved."""
        self.folder.mkdir(parents=True, exist_ok=True)
        for path in (self.csv_path, self._log_path):
            _drop_partial_line(path)
        for article in self.articles():
            self._captured.add(article.clean_url)
            self.newest = max(self.newest or article.pub_date, article.pub_date)
        if self._log_path.exists():
            self.finished.update(self._log_path.read_text(encoding='utf-8').splitlines())

    @property
    def csv_path(self) -> Path:
        """Path to the article list.

        Returns:
            Path: The outlet's inventory CSV.

        """
        return self.folder / f'{self.slug}_inventory.csv'

    @property
    def _log_path(self) -> Path:
        """Path to the list of finished sitemaps and pages.

        Returns:
            Path: The outlet's crawl log.

        """
        return self.folder / f'{self.slug}_crawled.log'

    def articles(self) -> list[Article]:
        """Read the saved article list.

        Returns:
            list[Article]: Every article listed so far.

        """
        if not self.csv_path.exists():
            return []
        with self.csv_path.open(encoding='utf-8', newline='') as file:
            return [
                Article(
                    url=row['url'],
                    clean_url=_clean_url(row['url']),
                    pub_date=date.fromisoformat(row['published_date']),
                    period=row['period'],
                    precision=row['precision'],
                    section=row['section'],
                )
                for row in csv.DictReader(file)
            ]

    def missing(self, articles: Iterable[Article]) -> list[Article]:
        """Pick the articles that are not listed yet, without repeats.

        Args:
            articles (Iterable[Article]): Articles found.

        Returns:
            list[Article]: The new ones.

        """
        unique = {article.clean_url: article for article in articles}
        return [unique[key] for key in unique if key not in self._captured]

    def add(self, articles: Iterable[Article]) -> int:
        """Save the articles that are not listed yet.

        Args:
            articles (Iterable[Article]): Articles found.

        Returns:
            int: How many were new.

        """
        new = self.missing(articles)
        needs_header = not self.csv_path.exists() or not self.csv_path.stat().st_size
        with self.csv_path.open('a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file, lineterminator='\n')
            if needs_header:
                writer.writerow(COLUMNS)
            writer.writerows(
                (
                    article.url,
                    article.pub_date.isoformat(),
                    article.pub_date.year,
                    article.period,
                    article.precision,
                    article.section,
                )
                for article in new
            )
        self._captured.update(article.clean_url for article in new)
        return len(new)

    def finish(self, name: str) -> None:
        """Record a sitemap or list page that need not be read again.

        Args:
            name (str): Its URL.

        """
        self.finished.add(name)
        with self._log_path.open('a', encoding='utf-8') as file:
            file.write(f'{name}\n')


def _drop_partial_line(path: Path) -> None:
    """Cut off a last line left unfinished by a crash or power cut.

    Args:
        path (Path): File to repair. Nothing happens if it is absent or complete.

    """
    if not path.exists():
        return
    content = path.read_bytes()
    if content and not content.endswith(b'\n'):
        path.write_bytes(content[: content.rfind(b'\n') + 1])
