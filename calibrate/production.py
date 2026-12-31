"""Production-side evidence: byline concentration, output volume and implied workload.

Why this is a finding rather than a confound
--------------------------------------------
The Interim Report describes outlet and author as *"confounded"*, and treats byline
concentration as a nuisance. That framing is too weak. If an outlet adopts writing
assistance, the observable consequences are fewer people producing more and longer
copy -- so byline concentration and per-author output are **evidence about production
practice**, measured from publication metadata with no detector involved at all.

Nothing here reads article text. It joins three quantities:

* **byline share per year**, from the curated corpus sample
* **true publication volume per year**, from the crawl inventory (not the sample, which
  is balanced by design and therefore says nothing about volume)
* **median article length per year**, from the corpus sample

and reports the implied words-per-day carried by the busiest byline. That figure is an
estimate with stated assumptions, not a measurement, and the docstring of
:func:`implied_workload` sets them out.

Ethics
------
**No individual is named in any output.** Bylines are reduced to ranks -- ``byline_1``,
``byline_2`` -- before anything is written. An inference about AI assistance attached to
a named journalist would be an allegation about a person, which this study does not make
and is not designed to support. The unit of analysis is the outlet.

    python -m calibrate.production
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# ---------- FILE SYSTEM ----------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
CORPUS = DATA / 'corpus.csv'
REPORT = DATA / 'detection' / 'production_evidence.csv'

# ---------- SETTINGS ----------
OUTLETS = ('rte', 'irish_examiner', 'the_liberal', 'gript')
TOP_N = 3
# The corpus snapshot date is 2026-06-09, so 2026 is a partial year.
DAYS_IN_YEAR = 365
DAYS_IN_2026 = 160
# A workload figure is only interpretable when the byline names a person. Three of the
# four outlets credit their highest-volume output to a desk -- 'RTE News' (6,269
# articles), 'Gript News', 'Digital Desk staff' -- for which words-per-day is a
# statement about an organisation and means nothing. Detected, not assumed.
DESK_MARKERS = ('news', 'desk', 'staff', 'team', 'correspondent', 'reporters')
UNATTRIBUTED = '(unattributed)'


def inventory_volume(outlet: str) -> pd.Series:
    """Return true articles published per year, from the crawl inventory.

    The corpus is balanced at 5,608 per outlet x period cell by construction, so it
    cannot answer "how much did this outlet publish". The sitemap inventory can.

    Args:
        outlet (str): Outlet slug.

    Returns:
        pd.Series: Article count indexed by year, empty if the inventory is absent.

    """
    path = DATA / f'{outlet}_inventory.csv'
    if not path.exists():
        logger.warning('%s not found; volume unavailable for %s', path.name, outlet)
        return pd.Series(dtype=int)
    frame = pd.read_csv(path, usecols=['year'])
    return frame.groupby('year').size()


def byline_profile(corpus: pd.DataFrame, outlet: str) -> pd.DataFrame:
    """Return per-year byline concentration and article length for one outlet.

    Args:
        corpus (pd.DataFrame): Corpus metadata; needs ``outlet``, ``year``,
            ``author`` and ``word_count``.
        outlet (str): Outlet slug.

    Returns:
        pd.DataFrame: One row per year.

    """
    cell = corpus[corpus['outlet'] == outlet]
    records = []
    for year, rows in cell.groupby('year', sort=True):
        counts = rows['author'].value_counts()
        top = str(counts.index[0])
        named = [a for a in counts.index if not _is_desk(str(a))]
        records.append(
            {
                'outlet': outlet,
                'year': int(year),
                'n_sampled': len(rows),
                'n_bylines': int(rows['author'].nunique()),
                'n_named_bylines': len(named),
                'top1_is_desk': _is_desk(top),
                'unattributed_share': float((rows['author'] == UNATTRIBUTED).mean()),
                'top1_share': float(counts.iloc[0] / len(rows)),
                'top2_share': float(counts.iloc[:2].sum() / len(rows)),
                f'top{TOP_N}_share': float(counts.iloc[:TOP_N].sum() / len(rows)),
                'median_words': float(rows['word_count'].median()),
            }
        )
    return pd.DataFrame(records)


def _is_desk(byline: str) -> bool:
    """Return True if a byline credits a desk or organisation rather than a person.

    Args:
        byline (str): The byline string.

    Returns:
        bool: True for desk credits and unattributed rows.

    """
    lowered = byline.lower()
    return byline == UNATTRIBUTED or any(marker in lowered for marker in DESK_MARKERS)


def implied_workload(profile: pd.DataFrame, volume: pd.Series) -> pd.DataFrame:
    """Return the words per day implied for the busiest byline.

    The estimate is ``top1_share x published_volume x median_words / days``, and it
    rests on four assumptions, all of which should be stated wherever it is quoted:

    * the sampled byline distribution is representative of the year's output, which
      follows from the sample being stratified by year and month rather than by author,
      but is not guaranteed;
    * the byline names an author rather than a desk or a syndication credit;
    * median length stands in for mean length;
    * output is spread over calendar days. Restricting to working days raises every
      figure by roughly 45%, so calendar days is the conservative choice.

    Args:
        profile (pd.DataFrame): Output of :func:`byline_profile`.
        volume (pd.Series): Articles published per year.

    Returns:
        pd.DataFrame: ``profile`` with volume and workload columns added.

    """
    output = profile.copy()
    output['published'] = output['year'].map(volume).astype('Float64')
    output['days'] = output['year'].map(
        lambda year: DAYS_IN_2026 if year == 2026 else DAYS_IN_YEAR  # noqa: PLR2004
    )
    output['implied_articles'] = output['top1_share'] * output['published']
    output['implied_words_per_day'] = (
        output['implied_articles'] * output['median_words'] / output['days']
    )
    # Blank the figure where the busiest byline is a desk credit. RTE's is 'RTE News'
    # (6,269 articles), Gript's is 'Gript News', and the Examiner's is 'Digital Desk
    # staff' or unattributed -- for those, words-per-day describes an organisation and
    # says nothing about any person's output.
    output.loc[output['top1_is_desk'], 'implied_words_per_day'] = pd.NA
    output.loc[output['top1_is_desk'], 'implied_articles'] = pd.NA
    return output


def main() -> int:
    """Build the production-evidence table for every outlet.

    Returns:
        int: 0 on success, 1 if the corpus is absent.

    """
    if not CORPUS.exists():
        logger.error('%s not found; the corpus is local-only.', CORPUS)
        return 1

    corpus = pd.read_csv(
        CORPUS, usecols=['outlet', 'year', 'period', 'author', 'word_count']
    )
    corpus['author'] = corpus['author'].fillna('(unattributed)')

    frames = []
    for outlet in OUTLETS:
        profile = byline_profile(corpus, outlet)
        if profile.empty:
            continue
        frames.append(implied_workload(profile, inventory_volume(outlet)))

    report = pd.concat(frames, ignore_index=True)
    report.to_csv(REPORT, index=False)

    for outlet in OUTLETS:
        rows = report[report['outlet'] == outlet]
        if rows.empty:
            continue
        note = (
            '  [busiest byline is a desk credit -- workload N/A]'
            if bool(rows['top1_is_desk'].all())
            else ''
        )
        logger.info('%s:%s', outlet, note)
        for row in rows.itertuples():
            flag = ''
            if row.unattributed_share > 0.5:  # noqa: PLR2004
                flag = f'  <-- {row.unattributed_share:.0%} UNATTRIBUTED, parse gap'
            logger.info(
                '  %d  bylines=%4d (named %4d)  top1=%4.0f%%  top2=%4.0f%%'
                '  med_words=%4.0f  published=%6s  words/day=%6s%s',
                row.year,
                row.n_bylines,
                row.n_named_bylines,
                row.top1_share * 100,
                row.top2_share * 100,
                row.median_words,
                f'{row.published:.0f}' if pd.notna(row.published) else '--',
                f'{row.implied_words_per_day:.0f}'
                if pd.notna(row.implied_words_per_day)
                else '--',
                flag,
            )
    logger.info('wrote %s', REPORT.name)
    return 0


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )
    sys.exit(main())
