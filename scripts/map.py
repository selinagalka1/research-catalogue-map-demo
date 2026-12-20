"""2D map of the catalogue from the topic embeddings -> app/map/map-data.js.

1. PCA 4096 -> 50 dims, then t-SNE -> 2D (cosine distance, fixed seed, so the
   map is the same on every run). UMAP was planned but does not install here.
2. Themes: k-means (k=24) on the 2D map, so every theme is a region you can see
   (grouping in 50 dims gave themes scattered across the map). Named by the
   keywords that are most typical for it (share inside the theme vs. overall),
   so labels are counted, not generated.
3. Per exposition: the 5 nearest neighbours by topic embedding, for the
   "similar" lines when a dot is clicked; once among all recommendable
   expositions and once among published ones only (decision D6: the map
   shows published work by default, work in progress is a switch).

4. "Why similar?" for every pair shown: shared keywords, the words that add
   most to their word overlap ("both mention"), and one score per signal
   (topic embedding, word overlap, keywords, media mix). Each score is shown
   as a percentile against 200,000 random pairs ("higher than 99% of random
   pairs"), because the raw scales of the signals differ a lot. Everything is
   counted from the data; nothing is generated.

Published fields are limited to id, title, year, portal, status, link,
neighbour ids, keywords and single words from title/abstract, because of the
licences of the RC records. No text passages.

Usage: .venv/bin/python scripts/map.py [--k 24]
"""
import argparse
import html
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=24)
ap.add_argument("--out", default="app/map/map-data.js")
args = ap.parse_args()
t0 = time.time()

ids = json.load(open("data/emb/topic_ids.json"))
E = np.load("data/emb/topic.npy").astype(np.float32)
rows = {r["id"]: r for r in map(json.loads, open("data/expositions.jsonl", encoding="utf-8"))}
nb = json.load(open("data/neighbours.json"))
eligible = set(nb["eligible"])

# Only map expositions with real content (decision D2); placeholders would form a junk cloud.
keep = [i for i, e in enumerate(ids) if e in eligible]
ids = [ids[i] for i in keep]
E = E[keep]
print(f"{len(ids)} expositions on the map")

P = PCA(50, random_state=0).fit_transform(E)
xy = TSNE(2, metric="cosine", init="pca", perplexity=30, random_state=0).fit_transform(P)
xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0)).max()  # into [0, 1], keep aspect ratio
print(f"t-SNE done ({time.time() - t0:.0f}s)")

labels = KMeans(args.k, n_init=10, random_state=0).fit_predict(xy)

# Name each theme by its most over-represented keywords. A keyword qualifies only if
# >= 5 expositions by >= 3 different authors in the theme use it, so one author's
# series or a course code cannot name a theme. Fallback: typical abstract words.
kw = [set(rows[e]["keywords"]) for e in ids]
author = [rows[e]["author_id"] or rows[e]["author"] for e in ids]
overall = Counter(k for s in kw for k in s)
N = len(ids)
tf = TfidfVectorizer(stop_words="english", min_df=20, max_df=0.2, sublinear_tf=True, token_pattern=r"(?u)\b[^\W\d_]{4,}\b")
A = tf.fit_transform([f'{rows[e]["title"]} {rows[e]["abstract"]}' for e in ids])
vocab = np.array(tf.get_feature_names_out())
themes = []
for c in range(args.k):
    members = [i for i in range(N) if labels[i] == c]
    inside = Counter(k for i in members for k in kw[i])
    authors = {k: len({author[i] for i in members if k in kw[i]}) for k in inside}
    score = {k: (v / len(members)) / (overall[k] / N) * np.log1p(v)
             for k, v in inside.items() if v >= 5 and authors[k] >= 3}
    top = [k for k, _ in sorted(score.items(), key=lambda x: -x[1])[:2]]
    source = "keywords"
    if len(top) < 2:  # too few shared keywords: use distinctive abstract words instead
        lift = np.asarray(A[members].mean(0)).ravel() / (np.asarray(A.mean(0)).ravel() + 1e-9)
        top = list(vocab[np.argsort(-lift)[:2]])
        source = "abstracts"
    cx, cy = np.median(xy[members], 0)
    themes.append({"name": " · ".join(top), "from": source, "n": len(members),
                   "x": round(float(cx), 4), "y": round(float(cy), 4)})

pos = {e: i for i, e in enumerate(ids)}
portals = Counter(p for e in ids for p in rows[e]["published_in"][:1])
top_portals = [p for p, _ in portals.most_common(11)]
points = []
for i, e in enumerate(ids):
    r = rows[e]
    portal = (r["published_in"] or ["(none)"])[0]
    points.append([
        e, round(float(xy[i, 0]), 4), round(float(xy[i, 1]), 4), int(labels[i]),
        html.unescape(r["title"]).strip()[:160], r["year"] or 0,
        top_portals.index(portal) if portal in top_portals else -1,
        r["status"] or "", r["url"],
        [pos[x[0]] for x in nb["neighbours"][str(e)]["topic_emb"] if x[0] in pos][:5],
        # D6: published-only view gets its own top 5, drawn from the same top-50 list
        [pos[x[0]] for x in nb["neighbours"][str(e)]["topic_emb"]
         if x[0] in pos and rows[x[0]]["status"] == "published"][:5],
    ])

# --- 4. "Why similar?" per shown pair ------------------------------------------------
# Word overlap: TF-IDF over title + abstract + keywords, the same settings as the
# baseline `topic` signal in baselines.py, except accents are kept for display.
docs = [f'{html.unescape(rows[e]["title"])}. {rows[e]["abstract"]} {" ".join(rows[e]["keywords"])}' for e in ids]
wtf = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english",
                      token_pattern=r"(?u)\b[^\W\d_][^\W\d_]+\b")
W = wtf.fit_transform(docs).tocsr()
words = wtf.get_feature_names_out()
TOOLS = ["text", "simpletext", "picture", "slideshow", "video", "audio", "pdf", "embed", "shape"]
M = np.array([[rows[e]["tools"].get(t, 0) for t in TOOLS] for e in ids], dtype=np.float32)
M /= np.maximum(M.sum(1, keepdims=True), 1)
M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def scores(a, b):
    ka, kb = kw[a], kw[b]
    return (float(E[a] @ E[b]), float(W[a].multiply(W[b]).sum()),
            len(ka & kb) / len(ka | kb) if ka | kb else 0.0, float(M[a] @ M[b]))


# Reference: the same four scores for 200,000 random pairs, to turn raw scores into percentiles.
rng = np.random.default_rng(0)
ra, rb = rng.integers(0, N, 200_000), rng.integers(0, N, 200_000)
ra, rb = ra[ra != rb], rb[ra != rb]
ref = np.array([
    np.einsum("ij,ij->i", E[ra], E[rb]),
    np.asarray(W[ra].multiply(W[rb]).sum(1)).ravel(),
    [len(kw[a] & kw[b]) / len(kw[a] | kw[b]) if kw[a] | kw[b] else 0.0 for a, b in zip(ra, rb)],
    np.einsum("ij,ij->i", M[ra], M[rb]),
])
ref.sort(axis=1)


def pct(k, v):  # share of random pairs with a strictly lower score, 0..100
    return round(100 * np.searchsorted(ref[k], v - 1e-9) / ref.shape[1], 1)


why = {}
for i, p in enumerate(points):
    for j in set(p[-1]) | set(p[-2]):
        key = f"{min(i, j)}-{max(i, j)}"
        if key in why:
            continue
        sc = scores(i, j)
        prod = W[i].multiply(W[j]).tocoo()
        top = [words[c] for c in prod.col[np.argsort(-prod.data)][:5]]
        why[key] = [[round(v, 3) for v in sc], [pct(k, v) for k, v in enumerate(sc)],
                    sorted(kw[i] & kw[j])[:8], top]
print(f"explanations for {len(why)} pairs ({time.time() - t0:.0f}s)")

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
payload = json.dumps({
    "fields": ["id", "x", "y", "theme", "title", "year", "portal", "status", "url", "similar", "similar_pub"],
    "themes": themes, "portals": top_portals, "points": points,
    "signals": ["topic (meaning)", "same words", "keywords", "media mix"],
    "why": why,  # "i-j" (i<j) -> [[raw scores], [percentiles vs random pairs], [shared keywords], [both mention]]
    "source": "Research Catalogue dump of 1 Nov 2026; topic embeddings qwen3-embedding-8b; t-SNE; k-means",
}, ensure_ascii=False, separators=(",", ":"))
# A .js file (not .json) so the page also works when opened straight from disk (file://),
# where browsers block fetch().
Path(args.out).write_text(f"window.MAP_DATA = {payload};\n", encoding="utf-8")
print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")
for t in sorted(themes, key=lambda t: -t["n"]):
    print(f'  {t["n"]:5}  {t["name"]}  [{t["from"]}]')
