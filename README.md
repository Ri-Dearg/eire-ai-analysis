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
