"""Classifier stage entry point -- build the splits if needed, then cross-validate."""

import logging

from .crossval import main as crossval_main
from .dataset import OUTPUT_DIR
from .dataset import main as dataset_main

logger = logging.getLogger(__name__)


def main() -> int:
    """Cross-validate the classifiers, building the splits first if there are none.

    Existing splits are kept, because the published results were measured on them. Run
    ``python -m classify.dataset`` to rebuild them on purpose.

    Returns:
        int: 0 on success, 1 if a required input is missing.

    """
    names = ('train', 'validation', 'test')
    if all((OUTPUT_DIR / f'{name}.csv').exists() for name in names):
        logger.info('using the splits already in %s', OUTPUT_DIR)
        return crossval_main()
    return dataset_main() or crossval_main()


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )
    raise SystemExit(main())
