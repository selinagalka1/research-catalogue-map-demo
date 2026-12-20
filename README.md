# Research Catalogue Map Demo

A research prototype for exploring the [Research Catalogue](https://www.researchcatalogue.net/) (RC), the platform for artistic research run by the Society for Artistic Research. For any exposition it lists related expositions. Users choose which kind of similarity counts, and every result shows the evidence for its similarity.

> **Status: hackathon prototype.** Developed within two days at [CRASH – Cultural Heritage Advanced Search Hackathon](https://crash-this.github.io/) (Graz, 30 November – 1 December 2026), focus area *Control*. This repository contains the version presented at the event on 1 December 2026, with one change: it includes only published expositions (see [Data and rights](#data-and-rights)). It is a demonstrator, not a finished product, and not an official service of the Research Catalogue.

## Background

The RC search matches exact words in titles, texts and keywords. Keywords are free text: 47% of expositions have none, and 69% of all keywords occur only once. Related work is therefore hard to find, especially across languages.

## Features

- **Map** of the 2,988 published expositions, placed by the meaning of their title, abstract and keywords, with 24 named themes. A filter selects journals, institutional portals and self-published work.
- **Related expositions:** ten for every exposition, ranked by seven similarity signals. Presets and sliders change the weighting, and the list updates immediately.
- **Explanations:** each result shows shared keywords, shared terms and the contribution of each signal.
- **Concept search** over a vocabulary of 726 terms derived from the authors' own keywords. It finds expositions by author keyword, AI keyword or meaning, also in other languages and without matching keywords.
- **AI summaries and AI keywords**, generated for 2,138 published expositions with at least 200 words of text (2,102 of them appear in the demo), always labelled as AI-generated.

The demo is a single static page. It runs in the browser without a server or login.

## What counts as similar

"Similar" is not one thing. The demo offers seven definitions and leaves the weighting to the user.

| Signal | Computation | Typically finds |
|---|---|---|
| Topic meaning (embeddings) | Cosine similarity of embeddings of title, abstract and author keywords (`qwen3-embedding-8b`) | The same subject, also in other words or languages |
| Full-text meaning (embeddings) | The page text (first 5,000 words) in 400-word passages, 37,345 in total, each embedded. For each passage of exposition A, its best-matching passage in B; the score is the mean of the three best matches | Shared content anywhere in the text |
| Same words (abstract) | TF-IDF cosine over title, abstract and keywords: rare shared words count, common ones barely | Shared terminology, names, places |
| Same words (full text) | TF-IDF cosine over the page text (first 5,000 words) | Shared projects, people, sources |
| Shared keywords | Overlap (Jaccard) of the normalised author keywords | Connections stated by the authors themselves |
| Media mix | Cosine similarity of the share of text, images, video, audio, PDFs and other content | Similar form, e.g. video essays |
| Cover similarity (image embeddings) | Cosine similarity of cover image embeddings (`qwen3-vl-embedding-8b`), available for 3,773 expositions | Covers that look alike; says nothing about content |

**Combining the signals.** The raw scores have very different scales. Each score is therefore converted into its rarity among 50,000 random pairs: `rarity = −log10(share of random pairs scoring at least as high)`, so 1 means as similar as the top 10% of random pairs, 2 the top 1%, 3 the top 0.1%. The ranking score is the weighted mean of these rarities, with the slider values as weights. A signal that is not available for a pair (no text, no cover) is left out of the mean for that pair. Optionally, at most two results per author are shown.

**Presets:** *Meaning* (topic and full-text meaning), *Same words* (both TF-IDF signals and half-weighted keywords), *Keywords*, *Looks* (covers only) and *Balanced* (all seven equally).

**What may be recommended.** Placeholders (abstract under 40 characters and under 50 words of text), duplicates (134 expositions sharing an abstract with another; one copy is kept) and institutional portal pages (28) are never recommended.

## Method and models

| Step | Model or method |
|---|---|
| Data cleaning: 7,055 → 6,634 expositions | – |
| Topic and full-text embeddings | `qwen3-embedding-8b` |
| Word matching, keywords, media mix | TF-IDF, Jaccard, cosine |
| Cover image embeddings | `qwen3-vl-embedding-8b` |
| Map layout | t-SNE of the topic embeddings |
| Concept vocabulary: author keywords used by at least 5 authors, spelling variants and translations merged | `qwen3-embedding-8b` |
| Concept search, with a correction for generic texts that would match every concept ("hubness") | `qwen3-embedding-8b` |
| AI summaries (at most 40 words) and 3–8 keywords from the vocabulary | `deepseek-v4.1-flash` |

All models are open-weights models and ran on the [DHinfra](https://dhinfra.at) cluster of the University of Graz; no data was sent to a commercial AI provider. Processing the catalogue once required about 61 million tokens, roughly €30. All signals were computed over the 6,634 expositions of the cleaned snapshot; the public demo shows the 2,988 published ones.

The code was developed with AI coding agents (Claude Code, model Claude Opus 5.5). Design decisions, evaluation and manual checks were carried out by the team. The development log kept during the hackathon is in [docs/JOURNAL.md](docs/JOURNAL.md). Some tools it mentions are not part of this release: the automated checks, the rating sheets, the chat server, the cover mosaic and the scripts for images inside expositions.

## Evaluation

All results refer to the version presented at CRASH. Its lists of published expositions are identical to those in this repository.

**Linked expositions** (expositions that link to each other, used as a reference), share found among the top 10:

| Signal | Same author | Different author |
|---|---|---|
| Full-text meaning (embeddings) | 58% | 32% |
| Same words, full text (TF-IDF) | 50% | 37% |
| Shared keywords | 19% | 4% |
| Random | 0.15% | 0.15% |

- **Across languages** (157 linked pairs with abstracts in different languages): embeddings find 26% in the top 10, word matching on the full text 12%.
- **The signals disagree:** two signals share at most 2–3 of their top 10, so the choice of signal changes the results substantially.
- **Blind relevance rating:** 10 randomly drawn published expositions; for each, the top 5 of *Meaning*, the top 5 of word matching and 5 random expositions, shuffled and unlabelled, rated by one person (2 = clearly related, 1 = somewhat, 0 = unrelated). *Meaning*: mean 1.76, 76% clearly related, 0% unrelated. Word matching: 1.40, 50% and 10%. Random: 0.18, 2% and 84%.
- **AI summaries:** 30 randomly drawn summaries were checked against the expositions by two people. Of 29 rated (one exposition contained only a bibliography, and the AI correctly declined), 28 were accurate and 1 partly accurate; none of the 226 AI keywords was wrong.
- **Concept search** returns a median of 6.5 times as many published expositions per concept as a search by author keyword.
- **Determinism:** the pipeline gives identical output on a rerun. AI summaries and keywords do not (about 68% keyword overlap between runs); they were generated once and stored.

## Limitations

- **Text cut-off:** full texts are cut after 5,000 words; 36% of the expositions with text are longer.
- **Long expositions favoured:** the full-text meaning score favours long expositions, because more passages give more chances for a good match (68% of the top-10 neighbours have at least 10 passages, against 43% of the collection). The score is also directional (A → B can differ from B → A).
- **Biographies:** full-text matches are sometimes driven by shared biographies rather than shared topics.
- **Text and covers only:** video and audio are counted, not analysed. Cover similarity reflects surface features; identical journal templates appear very similar.
- **Map distortion:** the 2D map distorts distances; 24% of the closest neighbours lie far apart on it. The lists are exact; the map is for orientation.
- **AI texts:** AI summaries and keywords can be wrong.
- **Images:** loaded from the RC through expiring signed links. If there is no cover, the first image in the exposition's copyright media list is shown instead; otherwise a placeholder is used. These fallback images are not used in cover similarity.
- **Small checks:** one rater, 10 expositions, 30 summaries. Only what the demo finds was checked, not what it misses.
- **Data snapshot:** the RC from 1 November 2026; newer work is missing.

The full-text length effect and the 5,000-word cut-off were addressed in later work after the event. This repository intentionally keeps the version presented at CRASH.

## Usage

Open `app/map/index.html` in a browser, or serve the folder locally:

```bash
python3 -m http.server -d app/map 8000   # then open http://localhost:8000
```

The "Ask the catalogue" chat shown at the event needs a server and the cluster's language models. It is not part of this repository, and its button stays hidden.

GitHub Pages is deployed by `.github/workflows/pages.yml` on pushes to `main` and daily. The workflow refreshes image URLs from RC metadata pages, at most one request per second, caching URLs until two days before expiry and missing images for seven days. It stores no images; browsers load visible images directly from RC. The first run may take around 50 minutes. A failed refresh stops deployment and retains completed lookups in the GitHub Actions cache for the next run. Local checkouts start with placeholders; run `node scripts/refresh-covers.cjs` to generate fresh URLs locally (Node.js 20 or newer).

## Rebuilding the data

This requires the RC JSON dump (`rc_dict.json`, about 3 GB) and access to the DHinfra models. Create `.env` with:

```
DHINFRA_API_KEY=...
DHINFRA_BASE_URL=https://api.dhinfra.uni-graz.at/v1
```

Then, from the repository folder:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/prepare.py rc_dict.json data/expositions.jsonl
.venv/bin/python scripts/stats.py              # data facts (optional)
.venv/bin/python scripts/baselines.py          # word matching, keywords, media mix
.venv/bin/python scripts/embed.py topic        # needs DHinfra from here on
.venv/bin/python scripts/embed.py fulltext     # ~1 h
.venv/bin/python scripts/neighbours.py
.venv/bin/python scripts/vocab.py
.venv/bin/python scripts/summarize.py          # ~2.5 h
.venv/bin/python scripts/map.py
.venv/bin/python scripts/name_themes.py
.venv/bin/python scripts/fetch_thumbnails.py
.venv/bin/python scripts/embed_thumbnails.py
.venv/bin/python scripts/rec.py                # slider data
.venv/bin/python scripts/concepts.py
.venv/bin/python scripts/export_summaries.py
.venv/bin/python scripts/kinds.py
.venv/bin/python scripts/authors.py
.venv/bin/python scripts/published_only.py     # public version: published expositions only
```

## Repository contents

```
app/map/     the demo: index.html and the generated data files (*-data.js)
scripts/     the pipeline that builds the data files
docs/        development log of the hackathon
slides.pdf   slides of the presentation at CRASH
```

## Data and rights

The RC records, texts and images are not part of this repository. The data files in `app/map/` are derived from the RC: titles, author names, years, portals, author keywords, map positions, similarity scores, links to the expositions and images, and the AI summaries and keywords. Abstracts and texts are not included.

Only published expositions are included. On the Research Catalogue, work in progress is private by default; its authors may share it, change it and withdraw it again. In a check on 20 December 2026, 5 of 100 randomly sampled in-progress expositions no longer opened without login. The version presented at CRASH also contained 3,646 expositions in progress or under review, hidden by default. `scripts/published_only.py` removes them without recomputing anything, so all map positions, scores and lists of published expositions are identical to the presented version.

Each exposition remains under its authors' licence; of the published expositions, 49% are "all rights reserved", 47% CC BY-NC-ND and 3% under other Creative Commons licences or in the public domain.

## Licence

- Code: MIT, see [LICENSE](LICENSE).
- Slides: CC BY 4.0.
- RC data: the licences of the respective expositions.

## Team

Selina Galka and Daniele Pozzi.

Computing resources: [DHinfra](https://dhinfra.at), University of Graz.
