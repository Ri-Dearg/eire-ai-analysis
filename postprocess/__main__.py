"""Module parses and curates collected raw articles.

python -m postprocess          the sampled corpus: parse, then curate
python -m postprocess --all    every article from scrape --all: parse only, into
                               data/archive/parsed_all.csv, with authors as codes
"""

import argparse
import logging
import sys
from datetime import UTC, datetime

from .curate import main as curator_main
from .parse import ARCHIVE_DB, ARCHIVE_DIR, read_author_key
from .parse import main as parser_main

# LOGGING
logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Parse and curate the sample, or parse everything.

    Args:
        argv (list[str] | None, optional): Arguments. Defaults to sys.argv.

    Returns:
        int: 0 if the pass finished.

    """
    parser = argparse.ArgumentParser(
        prog='python -m postprocess',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--all', action='store_true', help='parse every article from scrape --all'
    )
    if parser.parse_args(argv).all:
        # Articles dated after today are out of range, as in the capstone's snapshot.
        today = datetime.now(UTC).date().isoformat()
        key = read_author_key(ARCHIVE_DIR)
        return parser_main(ARCHIVE_DB, ARCHIVE_DIR, today, key)
    parser_main()
    curator_main()
    return 0


if __name__ == '__main__':
    # Basic logging setup.
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )
    sys.exit(main())
