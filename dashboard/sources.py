"""Where the dashboard finds its tables: the local run first, then the published copy."""

from __future__ import annotations

from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parent.parent
LOCAL: Final = ROOT / 'data'
PUBLISHED: Final = ROOT / 'sub_data'

# `data/` is gitignored, so a deployed copy only has `sub_data/`.
PUBLISHED_FOLDERS: Final = (
    'corpus_metadata',
    'analysis_outputs',
    'repo_only',
    'generation_ladder',
)


def source(relative: str) -> Path:
    """Return the path to a table, preferring the local pipeline output.

    Args:
        relative (str): Path under ``data/``, e.g. ``detection/primary_effects.csv``.

    Returns:
        Path: The local file if it exists, else the published copy, else the local
        path so that callers report it as missing.

    """
    local = LOCAL / relative
    if local.exists():
        return local
    for folder in PUBLISHED_FOLDERS:
        published = PUBLISHED / folder / local.name
        if published.exists():
            return published
    return local
