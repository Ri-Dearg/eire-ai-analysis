# Éire AI Analysis 📰

![Python Badge](https://img.shields.io/badge/Code-Python-8f7891?style=flat&logo=python&logoColor=white)
![PyTorch Badge](https://img.shields.io/badge/Data-PyTorch-8f7891?style=flat&logo=pytorch&logoColor=white)
![Transformers Badge](https://img.shields.io/badge/Data-Transformers-8f7891?style=flat&logo=huggingface&logoColor=white)
![Pandas Badge](https://img.shields.io/badge/Data-pandas-8f7891?style=flat&logo=pandas&logoColor=white)
![Scikit-learn Badge](https://img.shields.io/badge/Data-scikit--learn-8f7891?style=flat&logo=scikitlearn&logoColor=white)
![Streamlit Badge](https://img.shields.io/badge/Data-Streamlit-8f7891?style=flat&logo=streamlit&logoColor=white)
![SQLite Badge](https://img.shields.io/badge/Tools-SQLite-8f7891?style=flat&logo=sqlite&logoColor=white)

<div align="center">
  <img src="https://github.com/user-attachments/assets/6b01a01f-7d57-4ce7-87bd-24aba7a1e09e" width="100%" alt="Share of articles flagged by year, four Irish news outlets">
</div>

## Machine Learning Showcase

**Measuring AI-Generated Content in Irish News: Comparing Legacy and Counter-consensus Outlets.** I came across a news article for an Irish news outlet that still had an AI response at the bottom, and disallowed normal archiving of the site. This made me consider the question: Which sites are using AI and for what? Irish news has no measure of how much AI-generated content it carries, and disclosure is unregulated. This project seeks to examine this question. This is a work in progress.

I framed the question this way because of my discovery, however, I have learned the framing is more complex than that. RTÉ and the Irish Examiner describe themselves as primary news providers. The Liberal and Gript describe themselves as challenging the consensus those outlets set. And it is likely production process has more influence on AI use than positioning.

I built a corpus of 44,864 articles, balanced at 5,608 per outlet on each side of the ChatGPT release, scored by four detectors thresholded per outlet against a held-out human anchor of 7,797 articles, with sensitivity measured against 4,162 AI-written articles from seven models spanning 2019 to 2026.

## What It Found

**The pre-specified comparison is null.** Counter-consensus against legacy in the post-ChatGPT period showed no material difference.

**The control run explains the result.** The same test on pre-ChatGPT articles, which cannot contain AI text, also separates the two groups: a between-group comparison of these outlets was never measuring AI, it was measuring prose and writing style. The design was the wrong test.

**The detectors cannot see which models people use.** The zero-shot AI detectors could not detect frontier models. Scored against a set of articles I generated myself, the detector ensemble caught roughly 85% of writing from a 2019 model and 2.5% of writing from GPT-4.1. So a low detection rate says more about the detector than about the outlet.
<div align="center">
  <img src="https://github.com/user-attachments/assets/f98128c0-7bb2-4b18-ace7-03fb071fe315" width="100%" alt="Recall by generator: the detectors collapse on frontier models where the trained classifiers hold up">
</div>

**A simple model had better performance.** I trained a classifier on the AI articles I had generated, so it learned what these specific models write like. Detectability improved enormously.

| Model that wrote the text | Detector ensemble catches | Trained classifier catches |
| --- | --- | --- |
| GPT-2 (2019) | 85% | 57% |
| GPT-Neo (2021) | 88% | 66% |
| Llama 2 (2023) | 93% | 95% |
| Mistral (2023) | 87% | 96% |
| Qwen 2.5 (2024) | 47% | 99% |
| GPT-4.1 (2025) | 2.5% | 91% |
| Claude Opus (2026) | 11% | 85% |

The two approaches have contrasting results: the classifier is weakest on the old models that the detectors find easy, and strongest where they collapse. Run over 22,432 pre-ChatGPT articles, it flags 4.94%. That is its error rate which is used to contextualise the results below.

**One outlet stands apart.** Three of the four outlets hold flat. The Liberal has a dramatic increase: 2.2% of its articles flagged in 2021 and 40.7% in 2026. Corrected for the classifier's own error rate, The Liberal in 2026 is somewhere between 29% and 39%. Over the same years, the outlet went from nine credited writers to two, while articles roughly quadrupled in length and total output more than doubled.

| Year | Distinct bylines | Median words | Articles published |
| --- | --- | --- | --- |
| 2019 | 7 | 214 | 6,776 |
| 2021 | 5 | 95 | 7,360 |
| 2022 | 9 | 94 | 5,732 |
| 2024 | 4 | 205 | 3,473 |
| 2025 | 3 | 362 | 4,390 |
| 2026 | 2 | 398 | 1,919 (to 1 June) |

<div align="center">
  <img src="https://github.com/user-attachments/assets/b81015a2-6898-4296-8025-b78c58df919f" width="100%" alt="The Liberal: fewer bylines and longer articles alongside a rising flag rate">
</div>

Gript also shows some signal but it is much smaller. To examine further, the classifier would need to be trained on more models.

## The Corpus

Four outlets sampled by month across 2019–2026, split at the ChatGPT release on 30 November 2022. Articles published before that date are assumed to contain little or no AI generated text. They are the control as any detected AI text is a false positive.

64,133 articles were parsed, 59,798 survived curation, and a stratified draw brought that to a balanced 44,864. Articles were dropped for thin or empty bodies, non-prose layouts such as election tables and photo grids, subscriber-exclusive stubs, and duplicate bodies.

## The Pipeline

Each stage is its own package, running as a sequence of commands and any stage can be re-run on its own.

| Stage | Command | Purpose |
| --- | --- | --- |
| Crawl | `python -m crawl` | Lists every article URL since 2019 at ten outlets, from sitemaps, public APIs and list pages |
| Sample | `python -m sample` | Draws a month-stratified sample per outlet |
| Scrape | `python -m scrape` | Fetches and stores raw HTML in SQLite, canonicalising URLs and deduplicating. `--all` fetches every listed article instead of the sample |
| Postprocess | `python -m postprocess` | Extracts bodies, strips template tails, applies the drop rules, builds the corpus |
| Detect | `python -m detect` | Scores the corpus with four detectors |
| Calibrate | `python -m calibrate` | Sets a threshold per outlet, then measures the differences between them |
| Generate | `generate/` | Writes AI articles from the corpus's own headlines, to measure AI detection |
| Classify | `python -m classify` | Trains and cross-validates the classifiers |
| Dashboard | `python -m dashboard` | Serves the Streamlit evidence explorer |

**Detection.** Four detectors score every article: raw perplexity, [Fast-DetectGPT][1], [Binoculars][2] and [RADAR][3]. Outlets are scored against their own baseline, so prose and style that reads as predictable cannot masquerade as AI. RADAR is scored and reported but left out of the ensemble as RADAR is too length-confounded for practical use.

**The sensitivity ladder.** 4,162 articles were generated from the corpus's own headlines by seven models, from GPT-2 through Mistral and Llama 2 up to GPT-4.1 and Claude Opus, then scored exactly like real articles for better interpretability.

**Classification.** Two classifiers were trained on the generated set and cross-validated: TF-IDF, and a frozen DistilBERT encoder. Both beat the 0.85 F1 target set in the proposal. A DeBERTa-v3-base fine-tune was attempted and abandoned on an unresolved MPS optimiser fault; `classify/train.py` is still here.

**Collecting everything.** The corpus above is a sample from four outlets. The crawl now lists every article since 1 January 2019, and adds the Irish Times, The Journal, BreakingNews.ie, The Burkean, Village and The Ditch. It keeps its files in `data/archive/`, so the corpus stays as it is.

```
python -m crawl --check     # try every live site in about a minute, saving nothing
python -m crawl             # list every article: data/archive/<outlet>_inventory.csv
python -m scrape --all      # fetch them all: data/archive/archive.db
python -m scrape --status   # progress and time left
python -m postprocess --all # extract the text, with authors as codes: data/archive/parsed_all.csv
```

Each stage resumes where it stopped. The crawl and scrape obey robots.txt, wait 4 to 6 seconds between requests to a site, and leave a site alone when it refuses. Pages are fetched in a fixed random order, so a part-finished run is still a random sample. Subscriber-only articles are not kept. The Burkean's site fails for the crawler, so its articles come from the earliest copies saved by the [Internet Archive](https://web.archive.org), and `source_feed` records when each was saved. Some sites only give an article's month or quarter in advance, and the inventory's `precision` column says so. BreakingNews.ie's sitemap runs from July 2020 to 1 September 2026, so its later articles are not listed yet. Curation is not run on the full set yet, because it depends on how articles are selected.

## The Dashboard

A ten-panel Streamlit app reading the scored corpus and the analysis outputs. No article text is loaded. It runs locally and is not deployed.

- **Corpus** — composition, length and wire share; score distributions; trends over time; a filterable article table.
- **Findings** — effect sizes, a divergence page covering trajectory and drift controls, and a raw side-by-side comparison.
- **Method** — calibration, prevalence bounds, the generation ladder and classifier performance.

## Technologies Used

- [Python][4], [pandas][5] and [NumPy][6]
  - The pipeline, and all data handling.
- [PyTorch][7] and [Transformers][8]
  - Running the detectors and the language models behind them.
- [scikit-learn][9], [SciPy][10] and [statsmodels][11]
  - Classifiers, bootstrap intervals and the statistical tests.
- [BeautifulSoup][12] and [lxml][13]
  - Sitemap walking and body extraction.
- [SQLite][14]
  - Storing raw pages and article metadata during collection.
- [Streamlit][15] and [Matplotlib][16]
  - The evidence explorer and the charts above.
- [GitHub Actions][17]
  - Flake8 linting on every push, plus semantic versioning and changelog generation on merge.

The analysis outputs in `sub_data/` can be read directly with pandas, and `sub_data/table_index.csv` says which file backs which result. The collection and scoring stages need the article database, which is not distributed.

## Credit and Contact

### Detectors and data

[Fast-DetectGPT][1] (Bao et al.), [Binoculars][2] (Hans et al.) and [RADAR][3] (Hu et al.). The known-AI calibration anchor comes from the [Defactify 4][18] dataset (Roy et al.).

### Legal basis

Collection relies on the text and data mining research exceptions in ss.53A and 53B of the Copyright and Related Rights Act 2000. Article text is retained for research and is not redistributed.

### Contact

Please feel free to contact me on [LinkedIn][19].

[1]: https://arxiv.org/abs/2310.05130
[2]: https://arxiv.org/abs/2401.12070
[3]: https://huggingface.co/TrustSafeAI/RADAR-Vicuna-7B
[4]: https://www.python.org/
[5]: https://pandas.pydata.org/
[6]: https://numpy.org/
[7]: https://pytorch.org/
[8]: https://huggingface.co/docs/transformers/
[9]: https://scikit-learn.org/
[10]: https://scipy.org/
[11]: https://www.statsmodels.org/
[12]: https://www.crummy.com/software/BeautifulSoup/
[13]: https://lxml.de/
[14]: https://www.sqlite.org/
[15]: https://streamlit.io/
[16]: https://matplotlib.org/
[17]: https://github.com/features/actions
[18]: https://huggingface.co/datasets/gsingh1-py/train
[19]: https://www.linkedin.com/in/rp-sheridan/
