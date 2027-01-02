"""Fetch articles into the database.

python -m scrape             the sampled URLs, into data/dataset.db
python -m scrape --all       every article the crawl listed, into data/archive/archive.db
python -m scrape --status    progress of --all and the time left

--all resumes where the last run stopped. Stop it at any time with Ctrl+C.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import TYPE_CHECKING

from crawl.client import PoliteClient, run_each
from crawl.outlets import Outlet, add_outlet_option, chosen

from .archive import create_db, scrape_pages, scrape_wordpress, status
from .scrape import main as scrape_sample
from .web_archive import WEB_ARCHIVE

if TYPE_CHECKING:
    from collections import Counter


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line.

    Args:
        argv (list[str] | None): Arguments, or None for sys.argv.

    Returns:
        argparse.Namespace: Parsed arguments.

    """
    parser = argparse.ArgumentParser(
        prog='python -m scrape',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--all', action='store_true', help='fetch every listed article')
    mode.add_argument('--status', action='store_true', help='show the progress of --all')
    add_outlet_option(parser)
    parser.add_argument(
        '--limit', type=int, help='stop after about this many articles per outlet'
    )
    parser.add_argument(
        '--core-only',
        action='store_true',
        help='skip sport, business and the other sections the sample leaves out',
    )
    args = parser.parse_args(argv)
    if (args.limit or args.core_only) and not args.all:
        parser.error('--limit and --core-only need --all')
    if args.outlet and not (args.all or args.status):
        parser.error('--outlet needs --all or --status')
    return args


def main(argv: list[str] | None = None) -> int:
    """Fetch the sample, or everything the crawl listed.

    Args:
        argv (list[str] | None, optional): Arguments. Defaults to sys.argv.

    Returns:
        int: 0 if every outlet finished, 1 if any stopped with a problem.

    """
    args = _parse_args(argv)
    if not (args.all or args.status):
        scrape_sample()
        return 0
    # Created once, before the outlet threads share it.
    create_db()
    outlets = chosen(args.outlet)
    if args.status:
        status(outlets)
        return 0

    def job(outlet: Outlet, client: PoliteClient) -> Counter[str]:
        """Fetch one outlet by its own method.

        Args:
            outlet (Outlet): Outlet to fetch.
            client (PoliteClient): The outlet's session.

        Returns:
            Counter[str]: Articles by outcome.

        """
        if outlet.method == 'wp-rest':
            return scrape_wordpress(outlet, client, args.limit)
        return scrape_pages(outlet, client, args.limit, core_only=args.core_only)

    def site(outlet: Outlet) -> str:
        """Choose where to read an outlet's articles.

        Args:
            outlet (Outlet): Outlet to fetch.

        Returns:
            str: Root of the outlet's own site or of the Internet Archive.

        """
        return WEB_ARCHIVE if outlet.web_archive else outlet.base_url

    return int(run_each(outlets, job, site) > 0)


if __name__ == '__main__':
    # Basic logging setup.
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )
    sys.exit(main())
