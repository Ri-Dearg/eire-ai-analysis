"""List every article each outlet has published since 2019.

python -m crawl            list the articles, resuming where the last run stopped
python -m crawl --check    try every live site in about a minute, saving nothing

Writes data/archive/<outlet>_inventory.csv. Stop at any time with Ctrl+C.
"""

from __future__ import annotations

import argparse
import logging
import sys

from .check import check
from .client import run_each
from .crawler import crawl
from .outlets import add_outlet_option, chosen


def main(argv: list[str] | None = None) -> int:
    """List the chosen outlets' articles, or only check their sites.

    Args:
        argv (list[str] | None, optional): Arguments. Defaults to sys.argv.

    Returns:
        int: 0 if every outlet finished, 1 if any stopped with a problem.

    """
    parser = argparse.ArgumentParser(
        prog='python -m crawl',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_outlet_option(parser)
    parser.add_argument(
        '--check', action='store_true', help='try every site, saving nothing'
    )
    args = parser.parse_args(argv)
    outlets = chosen(args.outlet)
    problems = run_each(outlets, check if args.check else crawl)
    print(f'{len(outlets) - problems} of {len(outlets)} outlets worked')
    return int(problems > 0)


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )
    sys.exit(main())
