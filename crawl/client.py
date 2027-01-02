"""Slow, identifiable HTTP client that obeys robots.txt, with one thread per site."""

from __future__ import annotations

import logging
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from http.cookiejar import DefaultCookiePolicy
from threading import Event
from typing import TYPE_CHECKING

import requests
from protego import Protego
from urllib3.exceptions import NewConnectionError

if TYPE_CHECKING:
    from collections.abc import Callable

    from crawl.outlets import Outlet

logger = logging.getLogger(__name__)

USER_AGENT = (
    'CapstoneResearchBot/0.1 (HDip Data Analytics, DBS; contact: 20074605@mydbs.ie)'
)

REQUEST_TIMEOUT = 30
# Seconds between requests to one site (min, max). A longer Crawl-delay wins.
DELAY_RANGE = (4.0, 6.0)

MAX_RETRIES = 3
# Retries when no connection can be made at all, waiting about half an hour in total.
OFFLINE_RETRIES = 10
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
PAUSE_BASE = 10.0
PAUSE_CAP = 300.0

HTTP_OK = 200
HTTP_CLIENT_ERROR = 400
HTTP_SERVER_ERROR = 500


class SiteUnavailableError(RuntimeError):
    """Raised when a site cannot, or should not, be crawled at the moment."""


def describe(resp: requests.Response | None) -> str:
    """Name a response's status for a log or error message.

    Args:
        resp (requests.Response | None): Response, or None if the site didn't answer.

    Returns:
        str: The status code, or 'no answer'.

    """
    return 'no answer' if resp is None else str(resp.status_code)


def _offline(err: requests.RequestException) -> bool:
    """Check whether no connection could be made, as when the internet is down.

    Args:
        err (requests.RequestException): Error from a request.

    Returns:
        bool: True if the request never reached the site.

    """
    cause = err.args[0] if err.args else None
    return isinstance(getattr(cause, 'reason', None), NewConnectionError)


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
        self._session = requests.Session()
        self._session.headers.update({'User-Agent': USER_AGENT})
        # Every request stands alone: no cookies are accepted or sent back.
        self._session.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
        self._robots = self._read_robots()
        crawl_delay = float(self._robots.crawl_delay(USER_AGENT) or 0)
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
        return self._robots.can_fetch(url, USER_AGENT)

    def get(self, url: str) -> requests.Response | None:
        """Wait the polite delay, then fetch, retrying temporary failures.

        A lost internet connection is waited out for longer than a site's own failures.

        Args:
            url (str): URL to fetch.

        Returns:
            requests.Response | None: The final response, or None if the site never
                answered or the crawl was stopped.

        """
        self.stop.wait(random.uniform(*self._delay_range))
        retries = MAX_RETRIES
        for attempt in range(OFFLINE_RETRIES + 1):
            if self.stop.is_set():
                return None
            pause = min(PAUSE_BASE * 2**attempt, PAUSE_CAP)
            try:
                resp = self._session.get(url, timeout=REQUEST_TIMEOUT)
            except requests.RequestException as err:
                logger.warning('no answer from %s (%s)', url, err)
                retries = OFFLINE_RETRIES if _offline(err) else MAX_RETRIES
            else:
                if resp.status_code not in RETRY_STATUSES or attempt >= MAX_RETRIES:
                    # Without a declared charset, requests would guess Latin-1.
                    if 'charset' not in resp.headers.get('Content-Type', '').lower():
                        resp.encoding = 'utf-8'
                    return resp
                retry_after = resp.headers.get('Retry-After', '')
                if retry_after.isdigit():
                    pause = min(max(pause, float(retry_after)), PAUSE_CAP)
                logger.warning('%d from %s', resp.status_code, url)
            if attempt >= retries:
                break
            self.stop.wait(pause)
        return None


def run_each(
    outlets: list[Outlet],
    job: Callable[[Outlet, PoliteClient], object],
    site: Callable[[Outlet], str] = lambda outlet: outlet.base_url,
) -> int:
    """Run a job for several outlets at once, one thread and one session per site.

    Args:
        outlets (list[Outlet]): Outlets to run.
        job (Callable[[Outlet, PoliteClient], object]): Work to do for each.
        site (Callable[[Outlet], str], optional): Gives the root of the site to read an
            outlet from. Defaults to the outlet's own.

    Returns:
        int: How many outlets stopped with a problem.

    """
    stop = Event()

    def run(outlet: Outlet) -> bool:
        """Run one outlet and report how it ended.

        Args:
            outlet (Outlet): Outlet to run.

        Returns:
            bool: True if it finished without a problem.

        """
        try:
            result = job(outlet, PoliteClient(site(outlet), stop))
        except SiteUnavailableError as err:
            logger.error('%s stopped: %s', outlet.slug, err)  # noqa: TRY400
            return False
        logger.info(
            '%s finished: %s',
            outlet.slug,
            dict(result) if isinstance(result, Counter) else result,
        )
        return True

    with ThreadPoolExecutor(max_workers=max(len(outlets), 1)) as pool:
        futures = [pool.submit(run, outlet) for outlet in outlets]
        try:
            wait(futures)
        except KeyboardInterrupt:
            logger.info('stopping after the current requests')
            stop.set()
        return sum(not future.result() for future in futures)
