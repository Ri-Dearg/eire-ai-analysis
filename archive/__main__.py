"""Command line for the archive crawl.

python -m archive check     try every live site in about a minute, saving nothing
python -m archive list      list every article since 2019 (no articles fetched)
python -m archive fetch     fetch the articles, resuming where the last run stopped
python -m archive status    show progress and the time left

Stop at any time with Ctrl+C.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event
from typing import TYPE_CHECKING

from archive.check import check
from archive.client import DELAY_RANGE, PoliteClient, SiteUnavailableError
from archive.fetch import fetch_pages
from archive.listing import list_river, list_sitemaps
from archive.outlets import OUTLETS, Outlet
from archive.store import Archive
from archive.wordpress import fetch_wordpress, list_wordpress

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

SECONDS_PER_DAY = 86_400
# Typical response time on top of the polite delay.
RESPONSE_SECONDS = 0.5
# Outcomes that leave an article without content.
UNAVAILABLE = ('premium', 'gone', 'blocked', 'failed')


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line.

    Args:
        argv (list[str] | None): Arguments, or None for sys.argv.

    Returns:
        argparse.Namespace: Parsed arguments.

    """
    parser = argparse.ArgumentParser(
        prog='python -m archive',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('command', choices=('check', 'list', 'fetch', 'status'))
    parser.add_argument(
        '--outlet',
        action='append',
        choices=tuple(OUTLETS),
        help='only this outlet (repeat for more)',
    )
    parser.add_argument(
        '--limit', type=int, help='stop after about this many articles per outlet'
    )
    parser.add_argument(
        '--core-only',
        action='store_true',
        help='skip sport, business and the other sections the capstone left out',
    )
    return parser.parse_args(argv)


def _chosen(names: list[str] | None) -> list[Outlet]:
    """Pick the outlets to run.

    Args:
        names (list[str] | None): Outlets named on the command line.

    Returns:
        list[Outlet]: Named outlets, or all of them.

    """
    return [OUTLETS[name] for name in dict.fromkeys(names or OUTLETS)]


def _run_each(
    outlets: list[Outlet], job: Callable[[Outlet, PoliteClient], object]
) -> int:
    """Run a job for several outlets at once, one thread and one session per site.

    Args:
        outlets (list[Outlet]): Outlets to run.
        job (Callable[[Outlet, PoliteClient], object]): Work to do for each.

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
            result = job(outlet, PoliteClient(outlet.base_url, stop))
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


def _list(outlets: list[Outlet]) -> int:
    """List every chosen outlet's article URLs.

    Args:
        outlets (list[Outlet]): Outlets to run.

    Returns:
        int: How many outlets stopped with a problem.

    """
    listers = {'wp-rest': list_wordpress, 'sitemap': list_sitemaps, 'river': list_river}
    return _run_each(
        outlets, lambda outlet, client: listers[outlet.method](outlet, client)
    )


def _fetch(outlets: list[Outlet], args: argparse.Namespace) -> int:
    """Fetch every chosen outlet.

    Args:
        outlets (list[Outlet]): Outlets to run.
        args (argparse.Namespace): Command line options.

    Returns:
        int: How many outlets stopped with a problem.

    """

    def job(outlet: Outlet, client: PoliteClient) -> Counter[str]:
        """Fetch one outlet by its own method.

        Args:
            outlet (Outlet): Outlet to fetch.
            client (PoliteClient): The outlet's session.

        Returns:
            Counter[str]: Articles by outcome.

        """
        if outlet.method == 'wp-rest':
            return fetch_wordpress(outlet, client, args.limit)
        return fetch_pages(outlet, client, args.limit, core_only=args.core_only)

    return _run_each(outlets, job)


def _status() -> None:
    """Print each outlet's progress and the time its queue will take."""
    totals: defaultdict[str, Counter[str]] = defaultdict(Counter)
    with Archive() as archive:
        for slug, status, is_core, number in archive.counts():
            totals[slug][status] += number
            if status == 'pending' and not is_core:
                totals[slug]['other sections'] += number
    if not totals:
        print('The archive is empty. Start with: python -m archive list')
        return
    seconds_each = sum(DELAY_RANGE) / 2 + RESPONSE_SECONDS
    for slug, counts in totals.items():
        pending, other = counts['pending'], counts['other sections']
        missing = ', '.join(
            f'{counts[name]:,} {name}' for name in UNAVAILABLE if counts[name]
        )
        print(f'{slug}: {counts["stored"]:,} stored, {pending:,} to fetch')
        if missing:
            print(f'  not available: {missing}')
        if pending:
            days, other_days = (
                number * seconds_each / SECONDS_PER_DAY for number in (pending, other)
            )
            print(
                f'  about {days:.1f} days left, {other_days:.1f} of them on sections '
                'such as sport and business'
            )


def main(argv: list[str] | None = None) -> int:
    """Run the chosen command.

    Args:
        argv (list[str] | None, optional): Arguments. Defaults to sys.argv.

    Returns:
        int: 0 if every outlet finished, 1 if any stopped with a problem.

    """
    args = _parse_args(argv)
    if args.command == 'status':
        _status()
        return 0
    outlets = _chosen(args.outlet)
    if args.command == 'check':
        problems = _run_each(outlets, check)
        print(f'{len(outlets) - problems} of {len(outlets)} outlets work')
        return int(problems > 0)
    # Creates the database once, before the outlet threads share it.
    with Archive():
        pass
    problems = _list(outlets) if args.command == 'list' else _fetch(outlets, args)
    return int(problems > 0)


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )
    sys.exit(main())
