# Development log: Research Catalogue Map Demo (CRASH hackathon, 30 Nov – 1 Dec 2026)

A running record of the work during the hackathon: what was done, why, and what came out. Data facts are in §2, limits in §3, compute and time in §4, the log with all decisions in §5, the checks in §6.

---

## 1. Summary

- **What the tool does:** for any exposition in the Research Catalogue, it lists related expositions, ranked by seven similarity signals that the user weights; every result shows its evidence. A map, a concept search and AI summaries support browsing.
- **Focus area / check:** Control. Checks: blind relevance rating, agreement between the signals, linked expositions as a reference, AI summaries checked by hand (§6).
- **Main result of the check:** "Meaning" 1.76 of 2 (76% clearly related, 0% unrelated) against word matching 1.40 and random 0.18; two signals share at most 2–3 of their top 10, so the choice of signal matters.
- **Demo link / repo:** see the README.

## 2. Data facts (from `stats.py`, `data/stats.json`)

Source: `rc_dict.json`, a 3.0 GB dump of the Research Catalogue (file dated 1 Nov 2026). It is one JSON object `{exposition_id: record}`, and each record has the keys `id, url, meta, pages, text, hyperlinks, copyrights`.

| Fact | Value |
|---|---|
| Expositions | **7,055** |
| Status | progress 3,782 · **published 3,099** · review 65 · none 39 · archived 31 · other 39 |
| Has an abstract | 7,016 (99.4%), but **738 are under 40 characters** (placeholders such as "Dette er...", "In progress") |
| Has keywords | 3,769 (53.4%). Median 2 per exposition |
| Distinct keywords (normalised) | 11,489. **7,978 of them (69%) are used only once** |
| Full text of 50+ words | 5,078 (72%). Median 957 words, 90th percentile 12,343 |
| Has neither abstract nor keywords and under 50 words | 39 (0.6%) |
| Abstract language | en 5,569 · too short 738 · no 187 · nl 91 · pt 89 · sv 75 · fi 73 · de 55 · es 53 · fr 44 · … |
| Media (expositions using the tool type) | picture 4,930 · video 3,306 · pdf 1,975 · audio 1,884 · slideshow 1,185 · embed 531 |
| Links to other expositions | 1,186 (16.8%) |
| Years | 2011–2026, growing: 607 in 2020, 1,016 in 2025 |
| Largest portals | Research Catalogue 1,141 · KC Research Portal 385 · Journal of Sonic Studies 260 · JAR 227 · RUUKKU 220 |
| Licences | cc-by-nc-nd 3,563 · all-rights-reserved 3,186 · public-domain 103 · other CC 165 |
| Top keywords | artistic research 486 · performance 272 · improvisation 181 · art 168 · music 166 · composition 143 · dance 105 · sound 102 · **photography 94** |

**Observations that matter for the recommender**
- **Many unfinished student or test expositions** are in status `progress`, e.g. course groups with keywords `gruppe23`, `gruppeprosjekt` and abstracts like "Dette er...". 193 expositions share an abstract with at least one other. If we include them, they produce false "very similar" pairs.
- **One author series dominates some keywords.** 56 published expositions by one author share the same 8–10 keywords, which accounts for the "dorian vale", "museum of one" and "absential aesthetics" entries in the top-keyword list. The most prolific author has 151 expositions. Without a diversity rule, similar lists would fill up with one person's work.
- **Keywords alone are weak.** Half of the expositions have none, and most keywords are unique. Text-based similarity is needed.
- **The collection is mostly English** but has a real Nordic, Dutch and Portuguese share, so we need a multilingual embedding model.
- **Video and audio** have no transcripts in the dump. We only know that they exist (tool counts and titles).

## 3. Limits (collect them here as they appear)

- No audio or video content is used, only its presence. (Transcription is a possible later step.)
- Keyword quality is uneven: author-chosen, often missing, mostly unique.
- Placeholder and test expositions exist. The filtering rule is in §5, decision D2.
- The language detector (`langdetect`) is unreliable on short texts. Abstracts under 40 characters are counted as "too short".
- Snapshot of 1 Nov 2026. Newer expositions are missing, and some records are older than the live site. Example: 3851099 has 0 pages and 0 words in the dump, but 8,720 words online. 5 expositions have 0 pages, all with status `progress`.
- Full-text similarity uses only the first 5,000 words of each exposition (D5). That cuts 1,815 of 5,078 expositions with text (36%), and we embed only 42% of all words. The long expositions hold 85% of all words.
- The topic embedding is only as good as the abstract. If the abstract is a placeholder ("Thesis proposal"), the exposition lands in a meaningless place on the map and gets odd neighbours, even when it has thousands of words of full text (fix A, open).
- The 2D map keeps only part of the true neighbourhoods. Only 58% of an exposition's 5 most similar ones share its theme colour, and 24% land more than 1,000 dots away. The neighbour *lists* are exact; the map is for orientation.
- Full-text similarity rewards a single shared passage, and that is often a biography or an institution blurb, not the topic.
- One exposition (3729293) uses text as visual material (Ethiopic numerals); 3 of its chunks were embedded shortened.
- LLM summaries and keywords are not reproducible even at temperature 0 (keywords overlap ≈ 68% between runs). They are generated once and stored.
- Within one language, embeddings do not beat TF-IDF on our silver-standard tests; their clear advantage is across languages.
- The "both mention" words are statistical, not semantic: they can be generic ("look", "time", "students") when two expositions share little. That is honest about weak matches, but not always illuminating.
- The map's search box matches letters in titles, not meaning ("sex" also finds "Sextet"). Semantic search needs the embedding model live at query time, so a server.
- Some "in progress" expositions are behind a login on the RC, so a link to them may not open for visitors (link check in §6).
- TF-IDF baselines are English-centred (English stop words) and cannot match across languages.
- 1,489 expositions (21%) have no full text (`wordcount` 0 or missing). For these, only the title, abstract and keywords count.

## 4. Cost and compute log

| Step | Where | Time | Notes |
|---|---|---|---|
| `prepare.py`: 3 GB → 218 MB JSONL | laptop (MacBook, 16 GB RAM) | 29 s | streaming parser, constant memory |
| `stats.py` incl. language detection | laptop | about 1 min | |
| `baselines.py`: 4 signals × top 50 for 7,055 expositions | laptop | 48 s, 2 GB RAM | no cluster needed |
| Embedding speed test, `qwen3-embedding-8b` | DHinfra | first call 372 s (model cold start), then 64 abstracts in 3.0 s (~3,300 tokens/s) | |
| `map.py`: PCA + t-SNE + k-means for 6,660 points | laptop | 21 s | |
| `embed.py fulltext`: 37,345 chunks of 400 words in 1,168 batches of 32 | DHinfra | about 1 h of compute (~20 batches/min ≈ 250k words/min); started 13:41, cluster down 13:43–14:00, expected done ≈ 15:00 | embedding only published expositions would need 56% of the chunks (−44% compute). Not done, because the "work in progress" switch needs their full text too |
| `embed.py topic`: 7,055 × title+abstract+keywords | DHinfra | ≈ 6 min of compute, 847k tokens for the resumed half (191 s) | one batch of 4 parallel requests hung for >8 min; restarted with a 120 s timeout, resumed from saved shards |

## 5. Log

### 2026-11-30, Mon

**Data preparation (`prepare.py`).** Streamed `rc_dict.json` with `ijson` and wrote `data/expositions.jsonl`, one line per exposition, 218 MB. 0 errors. Kept: title, abstract, keywords (raw and normalised: lowercase, whitespace, punctuation trimmed), author, coauthors, status, licence, created, year, portals, DOI, URL, page count, counts per media type, IDs of linked expositions, full text (`text.content`). Dropped: HTML, CSS, layout metrics, per-image copyright entries.
- Finding: the dump already contains a combined plain-text field `text.content` (with `wordcount`) per exposition, so the page tools did not need parsing.
- Date formats are mixed (`20/11/2011` and ISO 8601), so we normalised them to `year`.

**Slim data also saved as plain JSON.** `prepare.py` now writes `data/expositions.json` alongside the JSONL: one object `{"<id>": exposition}`, the same shape as the original dump, 218 MB. It loads with a plain `json.load`. Runtime with both outputs: 37 s.

**Statistics (`stats.py`).** See §2.

**Decisions**
- **D1:** Keep all 7,055 in the prepared file. Filtering happens later, at recommendation time, so it stays visible and adjustable.
- **D2 (proposed):** By default, recommend only expositions that have an abstract of at least 40 characters or 50+ words of text, and hide exact duplicates. The status filter (`published` only vs. all) is a user setting.
- **D3 (proposed):** Diversity rule: at most 2 results per author in a top-10 list. This also counts towards Discovery.

### 2026-11-30, Mon (afternoon)

**DHinfra access.** API key stored in `.env` (git-ignored, never in code). The cluster offers: chat LLMs `deepseek-v4.1-flash`, `glm-5.3-flash`; text embeddings `qwen3-embedding-8b`, `nemotron-3-embed-8b`, `nemotron-3-embed-1b`, `embeddinggemma-2`; image+text embeddings `qwen3-vl-embedding-8b`; reranker `qwen3-reranker-4b`.

**Choosing the embedding model.** Quick test with 3 sentences: German "Fotografie als künstlerische Forschung" vs. English "photography as artistic research" (should be close), and the English one vs. "improvisation in jazz" (should be far).

| Model | Dim | de ↔ en | en ↔ jazz | Gap |
|---|---|---|---|---|
| qwen3-embedding-8b | 4096 | 0.937 | 0.537 | **0.40** |
| embeddinggemma-2 | 768 | 0.936 | 0.761 | 0.18 |
| nemotron-3-embed-1b | 2048 | 0.649 | 0.537 | 0.11 |

- **D4:** Use `qwen3-embedding-8b`: the best cross-lingual match and the clearest separation, and an 8k-token context. (A 3-sentence test is only a sanity check, not an evaluation.)

**Baselines (`baselines.py` → `data/neighbours_baseline.json`).** Four separate signals, top 50 each: `keywords` (Jaccard), `topic` (TF-IDF over title + abstract + keywords, vocab 25k), `fulltext` (TF-IDF over the first 5,000 words, vocab 154k), `form` (cosine over the media mix). D2 applied to the candidates: 6,660 of 7,055 can be recommended, and 134 duplicate abstracts are hidden.
- Spot check, query 1021721 "Photography Bound" (keywords: photobooks, photography…): `keywords` finds another photography exposition first (good). `topic` TF-IDF then fills with generic course pages ("MA seminar on Artistic Research-25", "Introduction to research"). `fulltext` returns school and forum pages. `form` gives many ties at 1.0 with unrelated topics.
- Takeaway: TF-IDF matches words, not meaning, and only within one language. `form` alone is too coarse to rank and works only as a secondary signal. Both points go on the Limits slide.

**Embeddings (`embed.py`).** `topic`: one vector per exposition. `fulltext`: chunks of 400 words, at most 5,000 words per exposition, about 37.7k chunks (≈21M tokens). Without the cap it would be 85k chunks. The chunk texts are kept as evidence for "why". Vectors are stored as float16, unit length.
- **D5:** Cap the full text at 5,000 words per exposition, to keep the cluster job at about 1–2 h. Limit: later parts of long expositions are not compared.

**Neighbours (`neighbours.py` → `data/neighbours.json`).** Merges the embedding signals with the baselines: `topic_emb`, `fulltext_emb` (once the chunks are embedded), `keywords`, `topic` (TF-IDF), `fulltext` (TF-IDF), `form`. `fulltext_emb` = the best-matching pair of 400-word chunks between two expositions, and the two chunk numbers are stored as the "why" passage. Checked against a brute-force computation on synthetic data: identical up to rounding in the 4th decimal. Runtime without full text: 9 s.

**First Control evidence: the signals disagree.** Average overlap of the top 10 between signals, over 2,503 expositions that have 10+ results in every signal:

| | topic_emb | topic (TF-IDF) | keywords | fulltext (TF-IDF) | form |
|---|---|---|---|---|---|
| topic_emb | 10 | 2.4 | 0.9 | 1.2 | 0.1 |
| topic (TF-IDF) | | 10 | 1.1 | 1.3 | 0.1 |
| keywords | | | 10 | 0.6 | 0.1 |
| fulltext (TF-IDF) | | | | 10 | 0.2 |

The lists share at most 2–3 of 10 results. So the choice of "what similar means" really changes the results, which is the point of the Control focus. (Overlap alone says nothing about which list is *better*. That needs the user test.)

**Visual map of the catalogue (`map.py` → `app/map/`).** A static page (GitHub Pages ready, no server, no login) with the 6,660 recommendable expositions as dots, placed by topic embedding.
- Method: PCA 4096 → 50 dims, then t-SNE → 2D (cosine, fixed seed: same map every run). UMAP was planned, but `umap-learn` does not install on this Mac (its numba/llvmlite build fails). Runtime 21 s on the laptop.
- Themes: k-means, k = 24, **on the 2D map**. First try: k-means in 50 dims. Those themes were scattered all over the 2D map, so the labels did not match what you see.
- Theme names are **counted, not generated**: the keywords most over-represented in the theme, used by ≥ 5 expositions from ≥ 3 different authors. Without the author rule, one author's series ("dorian vale") and course codes named themes. If a theme has too few such keywords, typical abstract words are used instead (marked * in the legend).
- The map makes known data problems **visible**: a "test · editorial" region (test and placeholder pages that passed the D2 filter), "minor · portfolio" (Dutch student minor projects), "idg2000 · ntnu" (one NTNU course). Useful for the Limits slide, and a hint that the D2 filter could be stricter.
- Interaction: hover for the title; click for the 5 nearest neighbours (lines on the map plus a list with RC links); search over titles; colour by theme, portal, year or status; "published only". Shareable links: `#id=<exposition>` and `#q=<words>`. Works at phone width, and in light and dark mode.
- Published fields: id, title, year, portal, status, RC link and neighbour ids only (because of the licences of the RC records). `map-data.js` is 1.2 MB.
- Limit: t-SNE keeps *local* neighbourhoods but not global distances. Clusters are meaningful, the gaps between far-apart clusters are not. This is stated on the page.

**DHinfra outage.** At about 13:42 the cluster stopped answering, even a one-word embedding request timed out after 60 s. The `fulltext` job had 41 of 1,168 batches saved. `embed.py` is resumable, so it continues from there when the cluster is back.

### 2026-11-30, Mon (late afternoon): what the map taught us

**Search box ≠ embeddings.** Searching the map for "sex" also returned "Divertimento Sextet". The search box is plain letter matching over titles; embeddings are used only for the dot positions and the "most similar" lists. Real semantic search would need to embed the query live (DHinfra), which a static public page cannot do without exposing the API key. Fix: the box is now labelled "Search titles", and the results say "This matches letters in titles, not meaning". Semantic search is planned together with the chat (step 4), which needs the same machinery.

**Why "similar" lines jump across the map.** The neighbour lists are computed in the full 4,096-dimensional embedding space and are exact. The map squeezes that into 2D, which must distort: an exposition that is about two topics can sit next to only one of them. Measured over all 33,300 (exposition, top-5 neighbour) pairs:

| Where a true top-5 neighbour lands on the map | Share |
|---|---|
| same theme colour | 58% |
| among the 5 / 20 / 50 closest dots | 26% / 39% / 46% |
| among the 1,000 closest dots | 76% |
| further away | 24% |

A typical neighbour is still 10× closer than a random pair (median map distance 0.041 vs 0.384). The neighbours that land far away are also the weaker matches (median similarity 0.61 vs 0.65 for the close ones). Not yet tested: the PCA step to 50 dimensions before t-SNE probably loses some neighbourhoods. More dimensions or other t-SNE settings could keep more (open experiment; the score is "% of true neighbours kept").

**Worked example: "KABK Lectorate Art, Theory & Practice: Thesis Awards" (982859).** Its lines seemed to go far away, into other themes. Looking at the 5 neighbours one by one:
- 3 were close on the map and in the same theme.
- "Konstfack Research Catalogue portal" was at map distance 0.02, right next door, but across a theme border, so it had another colour. Theme colours are regions we drew, not natural boundaries.
- "Research Seminar" (857696) was really far (0.24). Its abstract is just "Thesis proposal", with no keywords, so its topic embedding rests on 4 words. It matched on "thesis". Its 5,129 words of full text are not part of the topic embedding.

That example led to two findings:
- **Fix A (open, needs the cluster):** if the abstract is a placeholder, build the topic embedding from the start of the full text instead. This affects up to 987 expositions with an abstract under 80 characters (135 of them published).
- **Fix B → D7:** the query and its neighbours were institution and portal landing pages ("KABK – Portal", "Konstfack portal", "Institution Portal", …). They are not research, and they match each other strongly.

- **D7:** Institution and portal landing pages are never recommended. The rule (in `baselines.py`): title patterns ("portal page", "research portal", "landing page", "institutional portal", "- Portal", …; bracketed suffixes like "[resubmitted to KC Research Portal]" are ignored) or the first 100 characters of the abstract ("landing page", "research catalogue portal", "here you can browse the archive", …). A first, broader rule caught real research ("Vertigo and the Sound Portal", an oboe-reed exposition, NARP bulletins) and was narrowed. Result: **28 pages flagged, 2 false positives fixed by hand-checking the list** (a PhD exposition that mentions its "landing page" mid-abstract, and a thesis "[resubmitted to KC Research Portal]"). 6,634 expositions remain recommendable.

**Published only?** Comparison of the 6,660 recommendable expositions:

| | published (2,988) | in progress (3,545) |
|---|---|---|
| median abstract length | 1,056 characters | 404 |
| has keywords | 71% | 42% |
| median full text | 2,956 words | 791 |
| abstract under 80 characters | 135 | ~850 |
| portal pages | 5 | 29 |

The problem regions on the map are mostly unpublished: "minor · portfolio" 11% published, "idg2000 · ntnu" 12%, "test · editorial" 19%. But 286 in-progress expositions look substantial (abstract over 600 characters, 3+ keywords, 2,000+ words), e.g. "Timbral Microperspectives". A quick test also showed that at least one in-progress link redirects to the RC login page, so not all of them are public.

- **D6:** Published only is the **default** (map and recommendations); "include work in progress" is a switch the user controls. Reasons: higher quality, links that open, and authors may not want unfinished work pushed to strangers. Not a hard cut, because of the 286 substantial in-progress expositions and the Control focus.

**Map, version 2.** Published only by default (2,988 dots), with the switch for work in progress. Each exposition now has two top-5 lists, one among all and one among published only. The legend and labels count only visible dots, and a theme with under 10 visible dots shows no label. In the published view "test · editorial" shrinks from 370 to 73 and "minor · onderzoek" from 274 to 31. The page now loads its data from `map-data.js` instead of `map.json`, so it also works when opened straight from disk (browsers block `fetch()` on `file://`). Search is labelled honestly (see above). Tested in headless Chrome: desktop, phone width (390 px, inside an iframe, because headless Chrome won't make a window narrower), light and dark mode, `#id=` and `#q=` links.

**The 5,000-word cap (D5), revisited.** It was a speed decision, not a tested one. Numbers: 1,815 of 5,078 expositions with text (36%) are longer (1,218 published); 330 are over 20,000 words; the longest is 259,059 words ("Dorsal Practices"). We embed 42% of all words. A cap also keeps very long texts from being "similar to everything": the full-text score is the best match over all passage pairs, so 600+ passages give many chances of a lucky match.
- **Proposed D5b:** for long texts, embed about 12 chunks spread evenly across the whole text instead of only the first 5,000 words. That covers the whole exposition at about the same cost, as an extra pass (≈ 15–20 min) after the current job.

**Explained along the way (for the slides):** a *chunk* is a 400-word piece of an exposition's text; a *batch* is one request to the cluster with 32 chunks. Every full text is sent (up to the cap), cut into pieces because the model takes at most ~6,000 words, and because passage-level vectors let us show *which paragraph* matches.

**`embed.py` robustness.** During the outage, 4 batches gave up after 6 attempts and the error stopped the progress output. Now a failed batch is logged and skipped; the script ends with "rerun to retry", and finished batches are always kept.

**Link check (Trust) started.** `checks/links.py`: a random sample of 100 published and 100 in-progress expositions (fixed seed), one request every 4 s, a 60 s pause after "429 Too Many Requests" (the RC rate-limits quick requests). A link is OK when it gives HTTP 200 and does not redirect to the login page. Results in §6.

**Link check stopped (14:30).** After 20 links (all published, all OK) we stopped it. It is not needed for the Control focus, and the RC kept answering "429 Too Many Requests", so 200 links would take over an hour and put load on their server. The script and the partial result (`checks/links_result.json`) stay for later.

**"Why similar?" on the map (Trust).** Each result in a "most similar" list has a collapsible *Why similar?* panel. Everything in it is counted from the data in `map.py`, nothing is generated:
- **Shared keywords:** the intersection of the two expositions' keywords.
- **Both mention:** the 5 words that add most to their word overlap, i.e. the highest products of the two TF-IDF weights over title + abstract + keywords (the baseline `topic` settings, accents kept for display).
- **One bar per signal:** topic (embedding), same words (TF-IDF), keywords (Jaccard), media mix. The raw scores live on very different scales (embedding ≈ 0.5–0.6 for top results, TF-IDF ≈ 0.03–0.06), so each bar shows a **percentile against 200,000 random pairs**, labelled e.g. "top 0.4%". The raw score is in the tooltip.
- Example "Photography Bound" → "The Networked Audience": shared keyword *photography*; both mention *photography · publishing · books*; topic top 0.4%, same words top 5%, keywords top 0.3%, media mix none. The weakest result, "[in]visible_illustrating the absence", shows its weak link openly: no shared keywords; both mention only *seminar · university · students*.
- Observation: the topic bar is almost always full (top 1–2%), because the lists are *ranked* by topic. The other three bars are where the lists differ, which is a natural lead-in to the Control sliders.
- Cost: explanations for 42,578 pairs, about 45 s extra in `map.py`; `map-data.js` grows from 1.3 MB to 5.7 MB (it could be trimmed later).
- Published data now also includes keywords and single words from titles and abstracts. Still no text passages.

**Full-text embeddings done (≈ 15:10).** 37,345 chunks, all embedded (`data/emb/fulltext.npy`, 37,345 × 4,096, float16). Two batches kept failing even while the cluster answered. The cause was **one exposition, 3729293 "Capture images through the screen"** (https://www.researchcatalogue.net/view/3729293/3729294/350), whose text contains long runs of Ethiopic numerals (፴፯፫…) as part of the work. 400 such "words" are far more than 8,192 tokens, so the server rejected those chunks. `embed.py` now falls back to sending a failing batch one input at a time and halving an input that is still rejected; 3 chunks of that exposition were embedded shortened (to 2,872–3,000 characters). A nice example of what is specific about artistic research data: **text can be material, not just description**, and it breaks NLP assumptions.

**Full-text neighbours (`neighbours.py`, 94 s on the laptop).** `fulltext_emb` = the best-matching pair of 400-word passages. Updated overlap of the top 10 (2,308 expositions with 10+ results in every signal): `fulltext_emb` shares 2.1 of 10 with `topic_emb` and 2.3 with TF-IDF full text, and below 1.5 with the rest. So it is again a different view of "similar".
- **Weakness seen right away:** for "Photography Bound" the best passage matches are **biographies and institution blurbs** ("X was born in Barcelona…", "Fotogalleriet is dedicated to…", "studies in the BFA programme…"). Taking the *maximum* over all passage pairs rewards one shared bio paragraph. Sometimes that is a real link (the same artist, Adrià Julià, appears in both), but it is not a topical one. Possible fix: average the top 3 passage matches instead of the single best, or down-weight passages that look like bios or CVs.
- **Tried: mean of the 3 best passage matches (now the default, `--fulltext-agg 3`).** The effect is small: 7.6 of 10 results stay the same, agreement with `topic_emb` rises from 1.91 to 2.03 shared in the top 10, and with keywords from 0.65 to 0.68. Pairs where *both* evidence passages look like a bio or CV (regex) are rare either way (1.1% of top-5 evidence). So the bio effect is concentrated in expositions that consist mostly of bios themselves: "Photography Bound" is an event page full of speaker bios and still matches "PhD candidates – Norwegian Artistic Research School" and "Artistic Research Fellows Graduated". Kept, because it is more robust; down-weighting bio passages stays open.

**Shared keyword vocabulary (`vocab.py` → `data/vocab.json`).** The authors' keywords are free text (47% of expositions have none, 69% of keywords are used once), so we built a fixed list for an LLM to choose from:
1. candidates: keywords used by ≥ 5 different authors (848);
2. dropped: institution, programme and course tags (*ntnu, kabk, bachelor photography, research by teachers of the royal conservatoire* …) and catch-all terms (*artistic research, art, research*): 42 terms;
3. merged near-duplicates and translations by embedding each term (`qwen3-embedding-8b`) and joining terms with cosine ≥ 0.90, named after the term most authors use: *soundart → sound art, theater → theatre, vr → virtual reality, archives → archive*.
- First try at 0.86 merged too much: different instruments (*clarinet → flute, cello → double bass, viola → violin*) and different concepts (*loss → failure, musicology → ethnomusicology, postmodernism → metamodernism*). The digit rule also dropped *18th century* and *3d printing*. Both fixed.
- Result: **726 terms** at 0.90 (640 at the first try with 0.86), flat (no hierarchy). Some near-duplicates stay apart at 0.90, e.g. *memory* / *memories*. Still questionable: *care ← health*. A typo term *artistic reasearch* survived as its own entry.
- **D9 (proposed):** an LLM gives every exposition 3–8 terms from this list, in the same call as the one-line summary. A second level of ~15–20 top categories ("entry points" for the map and search) is still to be chosen, with terms placed under them by embedding similarity and reviewed.

**One-line summaries (planned).** 1–2 sentences per exposition, generated from the **whole text**, not the abstract. Timing per exposition with `deepseek-v4.1-flash`, run one at a time: 454 words 2.3 s, 2,977 words 4.2 s, 9,133 words 4.7 s, 33,315 words (46k tokens) 7.4 s. An earlier parallel test hit 500 errors and 30 s answers while the cluster was busy. `glm-5.3-flash` gives similar quality but spends ~700 reasoning tokens per answer, against ~175 for deepseek. Switching reasoning off with the usual flags had no effect. Estimate: published expositions with text (2,138) ≈ 45 min with 4 in parallel. Use: readable descriptions for the map and lists, and a cheaper input for the "but A…, while B…" contrast. Hardly any gain for ranking, since the full-text embeddings already cover the content.

**Generated contrast sentences (tested, not run).** "Both … But A …, while B …" from the two abstracts with `glm-5.3-flash`, ~2–5 s per pair. On two hand-checked pairs both sentences were faithful to the abstracts. The weak pair was described honestly ("both are seminars … but A …, while B … Portuguese elementary school textbooks"). The first try returned empty answers because reasoning used up the whole `max_tokens` of 200.

**Summaries + vocabulary keywords running (`summarize.py` → `data/summaries.jsonl`).** `deepseek-v4.1-flash`, temperature 0, the whole page text (halved only if the server rejects it), published expositions with 200+ words (2,138), 4 in parallel. The 640-term vocabulary comes first in every prompt so the server can cache it. Output: a summary of at most 40 words plus 3–8 terms; terms outside the vocabulary are dropped and counted (variants are mapped back, e.g. *soundart → sound art*). Test on 6 expositions: all summaries faithful when read against the text, 0 terms dropped, 8–14 s each (≈ 3 s per exposition with 4 in parallel → ≈ 1.5–2 h for all). Two of the six had no author keywords and now have 8 each. Example, "Of Haunted Spaces": *"…an artistic research project and essay film on Chinese ghost cities, using performative documentary, reflexive ethnography, and staged re-enactments…"*, keywords *filmmaking, documentary, ethnography, urban space, capitalism, fiction…*.
- **D8:** Generated summaries are always labelled as AI-generated and never replace the author's abstract.

**Slide deck (first draft).** 7 slides for the 3-minute pitch, with speaker notes and timings: cover, problem, demo, Control, check, limits, try it and cost. The check slide holds placeholders `[_]` for the tests planned for Tuesday morning (testers' preferred setting, blind relevance rating vs. TF-IDF and random, 30 AI lines checked against the source, determinism).

### 2026-11-30, Mon (evening): the Control feature

**Slider recommender on the map (`rec.py` → `app/map/rec-data.js`, panel in `app/map/index.html`).** Clicking an exposition now shows six sliders, one per signal (topic meaning, full-text meaning, same words in abstract, same words in full text, shared keywords, media mix), plus presets ("Meaning", "Same words", "Keywords", "Form", "Balanced"). The list of 10 re-ranks live, and the lines on the map follow.
- **Comparable scores.** The six raw scores live on very different scales (an embedding cosine of 0.6 is high, a keyword Jaccard of 0.1 is high, a media-mix cosine of 0.9 is common). Each is turned into a **rarity against random pairs**: rarity = −log10(share of random pairs scoring at least as high), so 1 = top 10%, 2 = top 1%, 3 = top 0.1%. Reference: 50,000 random pairs among the map's expositions (28,309 for full text, where both need text). The cap is log10 of the reference size (≈ 4.7).
- **Exact scores for every candidate.** Candidates = the union of the top 8 of each signal (from `neighbours.json`). For each candidate all six signals are computed exactly, not only the one that found it, so any slider mix ranks them fairly. A signal that is missing for a pair (no full text) is left out of that pair's weighted mean instead of counting as 0.
- **Explanations follow the mix.** Each result shows a stacked bar of how much each signal contributes to its score, and "Why similar?" with a rarity bar per signal and the shared keywords (and shared words where available).
- **D3 (now implemented):** "at most 2 results per author" is on by default and can be switched off.
- Weights are remembered per browser (localStorage); nothing is sent anywhere.
- Tested in headless Chrome, light and dark, with "Photography Bound": **"Meaning"** gives photography expositions (blue/teal bars), **"Form"** a completely different list carried by media mix (green), and **"Balanced"** puts "Not Even the Dead Will Survive" first, mainly via *same words in the full text* (top 0.02%), which is the shared Adrià Julià biography again. The bars make that visible, which is a good demo moment for "you can see why".
- First version labelled each result "top x% on your mix". Removed: a weighted mean of rarities is not itself a rarity. Now just "score", with the meaning in the tooltip.
- Cost: `rec.py` 123 s on the laptop; 33 candidates per exposition on average; `rec-data.js` 4.8 MB, so the page now loads ≈ 10.5 MB in total (map + explanations + recommender). Could be trimmed (e.g. published only, or fewer candidates) before publishing.

**Search ideas beyond the RC search.** The RC's advanced search filters by exact full text, title, author, keyword, portal, access and date. Ideas that our data supports **without a server**: concept search (autocomplete over the 640 vocabulary terms, ranked by embedding similarity to the term, across languages), search by method or perspective (AI vocabulary keywords), search by form (media mix), "bridges" between two themes, and "surprise me" (related, but from another theme or portal). Visualisations worth one slide: themes over time, portals × themes. A keyword network and the link graph (17% of expositions link to others) seem less worthwhile.

**Adjustable results panel.** The panel beside the map can be resized: drag the handle, or focus it and use the arrow keys (Shift for bigger steps); a double-click resets it to 400 px. At least 320 px of map always stays; the width is remembered per browser. It is hidden on phones, where the panel sits below the map.

**Automated checks (`checks/eval.py` → `checks/eval_result.json`).** "Silver standard" tests from the data itself, no human raters. Run at ≈ 15:50, with 481 summaries done.

*1. Linked expositions:* recall of the expositions an exposition links to. Averaged per source; index pages with > 20 links left out; random recall@10 = 0.0015.

| Signal | same author (747 sources) @10 / @50 | different author (451 sources) @10 / @50 |
|---|---|---|
| topic_emb | 0.42 / 0.56 | 0.17 / 0.28 |
| **fulltext_emb** | **0.58 / 0.74** | 0.32 / 0.47 |
| keywords | 0.19 / 0.25 | 0.04 / 0.07 |
| topic (TF-IDF) | 0.47 / 0.62 | 0.20 / 0.32 |
| fulltext (TF-IDF) | 0.50 / 0.63 | **0.37 / 0.51** |
| form | 0.05 / 0.11 | 0.02 / 0.05 |

*2. Hidden keywords:* share of the top 10 neighbours *by other authors* that share at least one author keyword with the query (3,681 queries): topic_emb 0.22 · topic TF-IDF 0.24 · fulltext_emb 0.17 · fulltext TF-IDF 0.13 · form 0.04 · **random pairs 0.03** · (keywords 1.00 by construction). Caveat: both topic signals see the keywords in their input text, so this test favours them.

*3. Across languages:* 157 linked pairs whose abstracts are in different languages (da, de, el, es, fi, fr … ↔ en). recall@10 / @50: **topic_emb 0.26 / 0.51, fulltext_emb 0.26 / 0.56** vs. topic TF-IDF 0.23 / 0.41, **fulltext TF-IDF 0.12 / 0.36**, keywords 0.10 / 0.26.

*4. AI vocabulary keywords* (first 481): 164 of 165 expositions without author keywords now have some; 7.8 terms on average; at least one term agrees with the author's own keywords in 77% of cases; 15 suggested terms dropped as not in the vocabulary.

*5. Determinism:* `neighbours.py` rerun gives a **byte-identical** output ✅. The LLM does **not**: 5 summaries regenerated at temperature 0 all came out worded differently, and their keywords overlapped only 45–100% (mean ≈ 68%) with the first run.

**What the numbers say (honestly):**
- Embeddings are **not better everywhere**. Within one language, TF-IDF matches or beats them on links between different authors (0.37 vs 0.32 @10) and on shared keywords (0.24 vs 0.22). Linked expositions share names, places and project terms, which word matching catches well.
- Embeddings clearly win **across languages**: full-text embeddings find more than twice as many cross-language links in the top 10 as full-text TF-IDF (0.26 vs 0.12).
- Full-text embeddings are the strongest single signal for linked work (0.58 @10 for same author).
- Keywords alone are weak (0.04 @10 across authors), which confirms the free-keyword problem. Media mix finds almost no linked work, as expected: it is about form, not content.
- So no single signal is "right", which is **the argument for Control**: different signals catch different kinds of relatedness.
- LLM output is not reproducible even at temperature 0. → **D10:** generated texts are produced once, stored with model name and date, and never regenerated on the fly; the keyword overlap between runs (≈ 68%) is reported as a limit.

**Rating sheets for Tuesday (`checks/make_rating.py`, scored by `checks/score_rating.py`).**
- *Relevance:* 20 random published expositions (seed 0; abstract 300+ characters, 200+ words of text). For each, the top 5 from "Meaning" (the map's preset, reimplemented in Python), from TF-IDF words and 5 random published ones, merged, de-duplicated and **shuffled, with no system names**: 277 rows in `checks/rating/relevance.csv`. Raters give 2 = clearly related, 1 = somewhat, 0 = unrelated. Which system proposed which row is in `relevance_key.csv` (not for raters). "Meaning" and "words" share only 23 of their 100 results.
- *AI summaries:* 30 random summaries with their keywords in `checks/rating/summaries.csv`. Raters fill `summary_ok` (yes / partly / no) and `wrong_keywords`. To regenerate once the summary job is done, since the current sample is from the first 540.
- The scorer was dry-run with made-up ratings (meaning = 2, words = 1, random = 0) to check the plumbing. With several raters it also reports their agreement.
- Effort: 277 rows ≈ 1–1.5 h for one person; better split the 20 queries between 2–3 raters, or have 2 raters do the same 10 to get agreement.

**Concept search (`concepts.py` → `app/map/concept-data.js`, 0.3 MB).** Search by meaning on the static page, with no server:
- Every vocabulary term (721, without catch-alls like *artistic research*, *practice-led research* and the typo *artistic reasearch*) is embedded once with `qwen3-embedding-8b` **as a query**, with the instruction "Given a concept, retrieve artistic research expositions that are about it". That took 24 s on DHinfra.
- Score per exposition: z-score of the cosine with its topic embedding and z-score of the mean of its 3 best full-text passages, averaged (topic only without full text). Kept: z ≥ 3 (at most 80) plus **every exposition that has the term as a keyword**, so the result always includes what keyword search finds.
- Each result is flagged: **author keyword**, **AI keyword** (from the summary job, as far as done) or **meaning only**.
- Map UI: the search box suggests concepts while typing (and their variants, e.g. *soundart → sound art*), with "Titles containing …" as the last option. It is an accessible combobox (arrow keys, Enter, Escape). The panel shows the counts per flag, the languages reached, and a ranked list with badges. Shareable link `#c=<concept>`.
- Examples (published): **grief** 13 results, keyword search finds 5; also 5 via AI keywords and 3 by meaning only ("Grammer of Grief", "Lost and Shared: … collective mourning", "From the abyss to the afterglow"). **memory** finds the Norwegian "Minne som materiale", **walking** the Finnish "Kävellen kuvailtu, kävellen koettu", **silence** "Silence as Medium" and "The Matter of Silence" without the keyword.
- Over all concepts (published, AI keywords for the first ~600 summaries only): 6,845 results via author keywords, + 3,488 via AI keywords, + 1,153 by meaning only. Per concept, **median 1.58× as many results as a keyword search** (mean 1.82×, 646 concepts with 3+ keyword hits). 250 of 721 concepts reach more than one language.
- **Hubness fix.** "The Exhibition as Performance. Performance as Research." (22132; 165 words, no keywords, never mentions love) appeared under the concept *love* as "meaning only". Cause: **hubness**. Short, generic texts about artistic research in general sit near the centre of the embedding space and score fairly high for every concept, especially vague ones. Before the fix, "The Exposition of Artistic Research: Publishing Art in Academia" appeared as a "meaning only" hit in **352 of 721 concepts**, and 22132 in 199. Fix (standard in embedding retrieval): subtract each exposition's mean z over all concepts, then re-standardise per concept, so only what is *specific* to the concept counts. After: no exposition appears in more than 34 concepts; 22132 and the other hubs are gone from *love* and *grief*, and the lists find far more real hits, many in other languages: *love* → "De liefde / Het leven", "Ik hou van jou" (Dutch); *grief* → "Onderzoek minor – Rouw" (Dutch "mourning"), "Un tocco della morte", "Il peso morto" (Italian); *silence* → "Hitaus ja hiljaisuus", "Miltä hiljaisuus kuulostaa?" (Finnish). "Meaning only" results over all concepts: 2,460 → 39,961; about half the concepts now reach the cap of 80. The tails were spot-checked and are mostly plausible (*love* #51 "Afstudeerproject Aseksualiteit", *grief* #41 "Lessons in the Shadow of Death"). Recomputed after the fix: per concept a **median of 5.7× as many published results as keyword search** (was 1.6×), and **576 of 721 concepts reach more than one language** (was 250). That second number is **mostly a list-length effect**: the median list grew from 10 to 39 published results, and a longer list is far more likely to contain at least one non-English exposition, so it should not go on a slide. A fairer measure: the non-English share among "meaning only" hits rose from **3.3% to 6.4%**, against 7.6% non-English in the collection (published, detectable abstract language). Before, non-English work was under-represented; the hub correction removes most of that bias. Non-English texts score systematically lower against English concept words for *every* concept, and subtracting each exposition's own average cancels that penalty. Caution: more results is not the same as more *relevant* results. The rise is partly the cap of 80 filling up, so this needs the human relevance check before it goes on a slide. `--no-hub-correction` restores the old behaviour.
- To rerun when the summary job is done (55 s), so the AI-keyword flags cover all published expositions.
- Limits: only the vocabulary's concepts, no free text (that needs a server); a single word is a thin query, so the threshold z ≥ 3 is a trade-off between missing things and loosely related results; language detection on short abstracts is unreliable.

### 2026-11-30, Mon (visual mosaic of the thumbnails)

**Goal:** a mosaic of the exposition images ordered by visual similarity, using the multimodal model `qwen3-vl-embedding-8b` on DHinfra. No image is stored locally: the API server fetches the image URL itself.

- **API format.** `POST /v1/embeddings` with `input` as a plain string embeds *text*, even if it is an image URL (checked: URL with and without its query string gives cos 0.986). Images work only as `{"model": ..., "input": "", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": ...}}]}]}`. The same image sent as URL or as base64 gives identical vectors (cos 1.0). The `dimensions` option is not supported: vectors have 4096 values. Text and images share one space (a query describing a collage scored 0.22 against it and 0.09 against an unrelated photo).
- **Expired image links.** All image links in `rc_dict.json` are signed and expired (HTTP 403), and `map.rcdata.org` returns the same expired links. Fresh links exist only on live pages (`_expiration` and `_hash` in the URL). `extract_pictures.py` writes all `tool-picture` entries (4,930 expositions, 175,569 pictures) to `data/pictures.json`. `refresh_pictures.py` re-reads them from the live pages. The site answers with HTTP 429 above 3 parallel requests, and the embedding API handles only about 0.5–4 images/s. Embedding all pictures would not finish by Tuesday, so the picture-level run was stopped (about 1,300 vectors in `data/embeddings.f16`, `embed_pictures.py`).
- **D6:** Use only the **thumbnail of each exposition** (`meta.thumb`, present for 4,303 of 7,055 expositions). The dump's link is expired too, and the exposition pages do not show the cover. The search result cards do, so `fetch_thumbnails.py` looks each exposition up by title and matches the card by exposition id. `embed_thumbnails.py` embeds the 2x card image (about 200 px) into `data/thumb_embeddings.f16`.
- **Mosaic (`mosaic.py`).** PCA (50) → t-SNE (cosine) → optimal assignment of the points to a 16:9 grid (`scipy.optimize.linear_sum_assignment`) → `data/mosaic.html` and `data/mosaic.json`. The page loads the images from the Research Catalogue, so the signed links expire (the page header shows the date). On the first 1,264 thumbnails, similar images clearly cluster (portraits, engravings and drawings, dark abstract images). This is a visual check, not an evaluation.
- **Limits:** only expositions with a thumbnail (about 61%) and found by title search (about 94% of those). Lookup by title can miss expositions. t-SNE positions depend on the seed and are not stable when more items are added.

**"Ask the catalogue": chat with retrieval (`chat/server.py`, panel in the map).** A small Python server (standard library only) serves the map and one endpoint, `POST /api/chat`. The API key stays on the server; the button appears only when the page is served by it, so the public static map is unchanged.
1. *Retrieve:* the question is embedded as a query ("Given a question about artistic research, retrieve expositions that help answer it") and compared with all topic embeddings and all 37,345 full-text passages (in memory, about 0.6 GB). 40 expositions by topic plus 40 by best passage.
2. *Rerank:* `qwen3-reranker-4b` (DHinfra `/v1/rerank`) reads the question with each candidate (title, abstract, best passage) and keeps the best 8.
3. *Answer:* `deepseek-v4.1-flash`, temperature 0, answers **only from those 8 sources**, citing [1]–[8], at most 150 words, in the language of the question, and says so if the sources do not answer. Citations to non-existent sources are removed and reported. Published only, unless "include work in progress" is ticked.
- UI: example questions, answer with clickable citations, the 8 sources with "cited / not cited" and the matching passage; the sources light up on the map; "← Back to the chat" after opening one. Labelled as an AI answer that can be wrong.
- First tests (while the summary job was using the same LLM): *"Who works with walking and listening in forests?"* → a careful answer citing 3 of 8 sources, incl. the Swedish "Lyssna på Myrstack – Närvaro med skogen och leran"; it said plainly that the sources name no single person. *"Expositions about grief and mourning"* → sources incl. "Lost and Shared", "An archive of consolation", the French "Remuer les cendres". 0 invalid citations. Time: embed 0.1–0.2 s, retrieve 0.05 s, rerank 1.4 s, **answer 28–34 s** (the LLM was shared with the summary job; to be measured again without it).
- Not on GitHub Pages (needs the key): a live demo from a laptop, with the cluster as a single point of failure. Fallback: a screen recording.
- Cost: ≈ 3,000 input + ≈ 1,000 output tokens per question (the output includes the model's reasoning).

**Concepts as an entry point (map).** A "Concepts" button opens a browsable index of the 721 concepts, with four views:
- *By theme:* each concept under the map theme where most of its expositions sit, an automatic two-level grouping (themes → concepts) without hand-made categories;
- *Most used:* by number of expositions;
- *Hidden:* topics people write about but rarely tag, i.e. the number of **strong** meaning-only matches (z ≥ 5) for concepts with 3+ keyword hits. A first version used the *share* of meaning-only results and was topped by vague words (*reality, creation, connection, study*: 90–100%) and a journal tag (*ruukku voices*), because vague words match a little of everything. With strong matches: *art criticism* (+24), *generative ai* (+21), *photographic practice* (+20), *ceramics*, *queer theory* (+19), *weaving*, *game design*, *trees*, *textiles*, *plants*, *religion*;
- *Rising:* share of a concept's expositions from 2023–2026, relative to the whole collection.
Hovering a concept highlights its expositions on the map; clicking opens them; "← All concepts" and "← Back to <concept>" lead back. "Names on map" now offers themes, **concepts** (concepts that are concentrated in one region, ≥ 8 expositions, ≥ 35% in one theme, placed at the median of their expositions in that theme; more appear when zooming in) or none. On the map the concept names read like a finer table of contents: *opera, piano, jazz, spatial audio, listening, dance, deleuze, trauma, collective memory, pandemic*.

**7th slider: "Looks similar (cover)" (`rec.py`, map).** Uses poz's cover-thumbnail embeddings (`qwen3-vl-embedding-8b`, `embed_thumbnails.py`; files copied from `app/mosaic-data/` to `data/`). Cosine of the two covers' embeddings, turned into a rarity against random pairs like the other six signals. Coverage: 3,361 of 6,634 expositions on the map (1,955 of 2,988 published) have a cover; for pairs without both covers the signal is "not available" and is left out of the weighted mean, as for missing full text. The 8 visually nearest covers are added to each exposition's candidates (37 candidates per exposition on average now). New preset **"Looks"**; with the slider on, each result shows its cover, and "Why similar?" shows **both covers side by side**, which is the most direct explanation for this signal. Cover links are signed RC links that expire on 8 Dec 2026 (02:00 UTC).
- Example, "Photography Bound" with "Looks": the first result, "MULTILAYERING AS METHOD: Forest Sensoriums…", has a cover with the same dark tones and text overlay (top 2.5% visually) but little shared content (topic top 25%). That shows a genuinely different meaning of "similar": the look of the cover, not the content.
- Limit: it compares only the **cover thumbnail** (~200 px), not the images, videos or layout inside the exposition.
- `rec-data.js` grows from 4.8 to 6.8 MB. `checks/make_rating.py` was updated to 7 signals; the relevance sheet was not regenerated (the "Meaning" preset does not use the cover signal).

**Explanations in the interface.** Every control now explains itself on hover *and* on keyboard focus (the same text is given to screen readers as `aria-description`): the search box, colour, work in progress, names on map, Concepts, Ask; the six presets; each of the seven sliders (what the signal compares, what it is good for, its main limit); "at most 2 per author"; the colour bar and the score of each result; the concept badges (author keyword / AI keyword / meaning only) and the concept tabs. Under the sliders, a collapsible **"How does the ranking work?"** explains the rarity scale in plain words (1 = top 10% of random pairs, 2 = top 1%, 3 = top 0.1%), how missing signals are handled, and that "unusual" is not the same as "meaningful".

**Open question on the cover signal.** The top 0.1% of cover-image pairs have cosine 1.0: about 17,300 near-identical pairs among 341 covers, 99% within the same portal or journal (one journal uses the same cover for ~184 expositions). On the rarity scale these become "extremely similar". Proposed fix: treat a cover that is near-identical (≥ 0.95) to 5+ others as a template ("no individual cover"). Image and topic similarity are uncorrelated (r = −0.005), so the cover signal reflects surface features (colour, layout), not subject matter.

**Covers and design.**
- **Cover images everywhere:** large at the top of the panel of a selected exposition, small (72 × 54 px) in every list (similar results, concept and title search, chat sources), and in the map tooltip. 3,378 of 6,634 map expositions have one (poz's `fetch_thumbnails.py`); the others show none. Signed RC links, valid until 8 Dec 2026.
- **Covers as circles on the map:** when zoomed in (scale ≥ 2.5) and at most 800 covers are in view, the dots of expositions with a cover become round, centre-cropped covers with a ring in their colour; with a selection or search, the other covers are faded to 25%. When zoomed out or with too many in view, only the highlighted ones (selection and its results, or a concept's expositions) are shown as covers, slightly larger. Images load lazily, only those in view; checkbox "covers" switches it off. The first version limited it to 500 covers and showed nothing at the zoom used for a selection (611 in view), hence the fallback.
- **Design layer** matching the slides: EB Garamond headings and title, IBM Plex Sans for the interface (Google Fonts, with system fallbacks offline), warm paper palette with the slides' blue accent and a matching dark palette, a separate map background, a toolbar of equal-height controls, "Ask the catalogue" as the primary button, result rows with dividers and hover state, sliders in a soft card, floating zoom group, softer shadows. Checked in light and dark mode.

**Summary job finished (≈ 17:45).** All 2,138 published expositions with 200+ words, 0 failed, 152 min, **35.1 M input + 1.7 M output tokens**. Occasional non-JSON answers were retried automatically. Afterwards:
- The catch-all typo term *artistic reasearch* (it survived `vocab.py`) was removed from the AI keywords, 245 times; the raw output is kept in `data/summaries.raw.jsonl`.
- Final numbers (`checks/eval.py`): 632 of 634 summarised expositions without author keywords now have AI keywords; 7.7 terms on average; at least one agrees with the author's keywords in **75%**; 64 suggested terms dropped as not in the vocabulary. Published expositions with any keywords (author or AI): **2,742 of 2,988 (92%)**, up from 71%.
- `concepts.py` rerun with the full AI keywords: published concept results via author keyword 6,845, AI keyword 13,140, meaning only 16,937; median **6.5×** the results of keyword search per concept.
- New sample of 30 for `checks/rating/summaries.csv` (`make_rating.py --only summaries`; the relevance sheet was checked to be unchanged).
- Chat server restarted; it now has all 2,138 summaries.
- **poz's final cover set** (3,903 embeddings) copied into `data/`: `rec.py` rerun (3,773 of 6,634 map expositions now have a cover, before 3,361; `rec-data.js` 6.9 MB) and `mosaic.py` rerun (3,903 covers, 84 × 47 grid).

**Cost estimate.** At €0.50 per million tokens: AI summaries ≈ 36.8 M tokens ≈ **€18**; embeddings ≈ 24 M ≈ €12; the whole catalogue once ≈ **€30**. Chat ≈ 34,000 tokens ≈ €0.02 per question. All on the university cluster.

**AI summaries in the interface (`export_summaries.py` → `app/map/summary-data.js`, 0.8 MB).** 2,102 of the map's expositions have one (the rest: not published, under 200 words, or "too little text"). Shown always with a purple **AI** tag that explains its origin on hover: (1) in the panel of a selected exposition, a box with the AI summary, the **author keywords** and the **AI keywords** in separate rows; (2) as a grey line (at most 2 lines) under every title in all lists: similar results, concept and title search, chat sources; (3) in the map tooltip. Cryptic titles become readable: "D.E.A.D.line" → "This experimental article explores glacier funerals and ecological grief…". Rerun `export_summaries.py` whenever `data/summaries.jsonl` changes.

**Theme names and start page.**
- The 24 theme names came from raw author keywords and read badly: doubles ("filmmaking · film-making", "19th century · 18th century"), course and institution tags ("idg2000 · ntnu", "bachelor interior architecture & furniture design"), non-English catch-alls ("taiteellinen tutkimus", "portfolio · arbeid"), a journal name ("journal of sonic studies") and "test · editorial". `name_themes.py` renames them **without changing the layout** (points checked identical): terms from the shared vocabulary plus the AI keywords, used by ≥ 4 expositions from ≥ 3 authors in the theme, ranked by how typical they are; catch-alls and institution names left out; no near-doubles in one name; each term in one theme name only, so names stay distinct. Examples: "sound studies · soundscape · listening", "historically informed performance · early music · baroque", "algorithmic composition · computer music · software", "social design · architectural research · place-making", "traditional music · cultural appropriation · folklore"; the former "test · editorial" region is "sound art · acoustic ecology · field recording" (its published expositions are sound editorials). The old names are kept as `keyword_name`. Order: map.py → summarize.py → name_themes.py.
- **Caveat: the names rest largely on AI keywords.** In the theme "sound studies · soundscape · listening" (316 published), *listening* comes from the author in 22 expositions and only from the AI in 155; *sound studies* 19 vs. 86. So the names reflect how the AI describes the expositions as much as how their authors do. This is stated on the page (theme list and "How it is made") and belongs on the limits slide.
- The **start panel** is no longer a long colour legend. "Explore the Research Catalogue" with four entry points (search a concept, browse concepts, click any dot, ask the catalogue when the chat server runs), 14 popular concepts as chips (catch-alls like *performance* and *collaboration* left out; hover shows them on the map, click opens them), and the theme list as a collapsible "Themes on the map (24)", where hovering a theme highlights it on the map.

**Cleaner interface, Back and Clear.** The header keeps only the search, "include work in progress" and "covers" (plus "Ask the catalogue" with the server). "Colour by" and "Names on map" moved into a collapsible **View** menu at the bottom left of the map; "Concepts" is reached from the start page. A fixed bar at the top of the results panel shows **← Back** (the previous view: exposition, concept, search, concepts list, chat; last 50 steps; Alt+←), the current context, and **✕ Clear results** (back to the start view; Esc). The old scattered links ("← Back to …", "← All concepts", "Clear selection" at the bottom) were removed. Tested: concept → exposition → Back → concept → Clear → start → Back → concept.

**Slides (evening).** Added to the deck: a **before/after for the same exposition** ("Photography Bound": "Meaning" vs "Form" share 1 of 5 results), a **concrete failure case** on the limits slide (under "Balanced", the top match "Not Even the Dead Will Survive" shares no topic but the same person, Adrià Julià, curator of one and artist of the other; his biography in both texts drives the full-text word match; the colour bar shows it and the slider can turn it down), a line on how we worked (AI coding agents; everything logged in this journal), and a slide of screenshots as a backup for the live demo. Added an MIT `LICENSE` (code only; the RC data keeps its own licences). Still open for a strong Control check: the short test with people from outside the team; still open for bonuses: organisers' OK for a public demo link, and a transfer check on another team's dataset.

## 6. Checks

| Check | Setup | Result |
|---|---|---|
| Links open without login (Trust) | `checks/links.py`, planned 100 published + 100 in progress, random sample, seed 0 | **stopped after 20** (all published): 20/20 OK. Not pursued: our focus is Control, and the RC rate-limits hard (429 after a few requests), so a full check would take > 1 h and load their server. Earlier quick test: one in-progress link redirected to the login page. Rerun the script if Trust becomes the focus. |
| Map keeps neighbourhoods | all 33,300 (exposition, top-5 neighbour) pairs | 58% same theme; 46% among the 50 closest dots; 24% further than 1,000 dots |
| Signals disagree (Control) | top-10 overlap between signals, 2,503 expositions (2,308 once full-text embeddings were added) | at most 2.4 of 10 shared (see §5) |
| Usefulness of the settings (Control) | 3–5 testers from other teams compare the lists per setting | not done (optional, "would be nice") |
| Relevance | blind rating (`checks/rate.py`, sheet `checks/rating/relevance_A.csv`): 10 expositions (queries 1–10), top 5 of "Meaning" (embeddings) vs. top 5 of TF-IDF vs. 5 random, shuffled and unlabelled, 139 rows rated 0–2 by one rater (Selina); queries 11–20 not rated | **Meaning 1.76 / 2: 76% clearly related, 0% unrelated**; TF-IDF 1.40: 50% / 10%; random 0.18: 2% / 84% (50 ratings per system). Limits: one rater, no agreement figure, 10 expositions |
| AI summaries and keywords (Trust) | 30 random AI summaries checked by hand against the exposition, rows 1–15 Selina, 16–30 Daniele | **28 of 29 accurate, 1 partly, 0 wrong; 0 of 226 AI keywords wrong.** Row 9 not rated: the AI correctly declined (page text is only a bibliography). |
| Linked expositions found (silver standard) | `checks/eval.py`, 747 + 451 sources | fulltext_emb best for same author (0.58 @10); fulltext TF-IDF best across authors (0.37 @10); random 0.0015 |
| Across languages | 157 cross-language link pairs | embeddings 0.26 @10 vs full-text TF-IDF 0.12 |
| Determinism (Trust) | rerun `neighbours.py`; regenerate 5 summaries at temperature 0 | pipeline byte-identical ✅; LLM wording always differs, keywords overlap ≈ 68% ⚠️ |
| | | |

## 7. Reproduce

See the README, section "Rebuilding the data".
