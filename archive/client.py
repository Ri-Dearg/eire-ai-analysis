"""Slow, identifiable HTTP client that obeys robots.txt and stops when refused."""

from __future__ import annotations

import logging
import os
import random
from http.cookiejar import DefaultCookiePolicy
from typing import TYPE_CHECKING

import requests
from dotenv import load_dotenv
from protego import Protego

if TYPE_CHECKING:
    from threading import Event

logger = logging.getLogger(__name__)

# Contact address sent to every site, read from .env so it stays out of the repo.
CONTACT_VAR = 'ARCHIVE_CONTACT'
BOT_NAME = 'IrishNewsResearchBot'

REQUEST_TIMEOUT = 30
# Seconds between requests to one site (min, max). A longer Crawl-delay wins.
DELAY_RANGE = (4.0, 6.0)

MAX_RETRIES = 3
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
PAUSE_BASE = 10.0
PAUSE_CAP = 300.0

HTTP_CLIENT_ERROR = 400
HTTP_SERVER_ERROR = 500


class SiteUnavailableError(RuntimeError):
    """Raised when a site cannot, or should not, be crawled at the moment."""


def user_agent() -> str:
    """Build the User-Agent header, including a contact address.

    Returns:
        str: User-Agent that tells the site who is crawling and how to object.

    Raises:
        SystemExit: If no contact address is configured.

    """
    load_dotenv()
    contact = os.environ.get(CONTACT_VAR, '').strip()
    if not contact:
        message = f'Add a contact email to .env first: {CONTACT_VAR}=you@example.com'
        raise SystemExit(message)
    return f'{BOT_NAME}/0.2 (non-commercial academic research; contact: {contact})'


class PoliteClient:
    """One site's session: identified, rate limited and bound by robots.txt.

    Attributes:
        base_url (str): Site root.
        stop (Event): Set to interrupt any wait and end the crawl cleanly.

    """

    def __init__(
        self,
        base_url: str,
        stop: Event,
        delay_range: tuple[float, float] = DELAY_RANGE,
    ) -> None:
        """Open the session and read robots.txt.

        Args:
            base_url (str): Site root.
            stop (Event): Shared stop signal.
            delay_range (tuple[float, float], optional): Seconds between requests.

        """
        self.base_url = base_url
        self.stop = stop
        self._agent = user_agent()
        self._session = requests.Session()
        self._session.headers.update({'User-Agent': self._agent})
        # Every request stands alone: no cookies are accepted or sent back.
        self._session.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
        self._robots = self._read_robots()
        crawl_delay = float(self._robots.crawl_delay(self._agent) or 0)
        self._delay_range = (
            max(delay_range[0], crawl_delay),
            max(delay_range[1], crawl_delay),
        )
        logger.info('%s: %.0f-%.0fs between requests', base_url, *self._delay_range)

    def _read_robots(self) -> Protego:
        """Fetch and parse robots.txt.

        Protego is used because the standard library's parser ignores wildcards and
        repeated groups, and The Journal's rules use both.

        Returns:
            Protego: The site's rules (none if it has no file).

        Raises:
            SiteUnavailableError: If the rules can't be read, so can't be obeyed.

        """
        url = f'{self.base_url}/robots.txt'
        try:
            resp = self._session.get(url, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as err:
            message = f'could not read {url}: {err}'
            raise SiteUnavailableError(message) from err
        if resp.status_code >= HTTP_SERVER_ERROR:
            message = f'{url} returned {resp.status_code}'
            raise SiteUnavailableError(message)
        return Protego.parse('' if resp.status_code >= HTTP_CLIENT_ERROR else resp.text)

    def allowed(self, url: str) -> bool:
        """Check a URL against robots.txt.

        Args:
            url (str): URL to check.

        Returns:
            bool: True if the site allows this crawler to fetch it.

        """
        return self._robots.can_fetch(url, self._agent)

    def get(self, url: str) -> requests.Response | None:
        """Wait the polite delay, then fetch, retrying temporary failures.

        Args:
            url (str): URL to fetch.

        Returns:
            requests.Response | None: The final response, or None if the site never
                answered or the crawl was stopped.

        """
        self.stop.wait(random.uniform(*self._delay_range))
        for attempt in range(MAX_RETRIES + 1):
            if self.stop.is_set():
                return None
            pause = min(PAUSE_BASE * 2**attempt, PAUSE_CAP)
            try:
                resp = self._session.get(url, timeout=REQUEST_TIMEOUT)
            except requests.RequestException as err:
                logger.warning('no answer from %s (%s)', url, err)
            else:
                if resp.status_code not in RETRY_STATUSES or attempt == MAX_RETRIES:
                    # Without a declared charset, requests would guess Latin-1.
                    if 'charset' not in resp.headers.get('Content-Type', '').lower():
                        resp.encoding = 'utf-8'
                    return resp
                retry_after = resp.headers.get('Retry-After', '')
                if retry_after.isdigit():
                    pause = min(max(pause, float(retry_after)), PAUSE_CAP)
                logger.warning('%d from %s', resp.status_code, url)
            if attempt < MAX_RETRIES:
                self.stop.wait(pause)
        return None
