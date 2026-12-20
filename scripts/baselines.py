"""Cheap similarity baselines -> data/neighbours_baseline.json.

Signals, each computed separately so the frontend can weight them later:
  keywords : Jaccard overlap of normalised author keywords
  topic    : TF-IDF cosine over title + abstract + keywords
  fulltext : TF-IDF cosine over the page text (first 5,000 words)
  form     : cosine over the media mix (share of each tool type)

Candidates follow journal decision D2: an exposition can be *recommended* only if
it has an abstract of >= 40 characters or >= 50 words of text, is not an
institution/portal landing page (D7), and of several
expositions with an identical abstract only the lowest id is kept. Every
exposition still gets a neighbour list as a *query* (D1).

Usage: .venv/bin/python scripts/baselines.py [data/expositions.jsonl] [--top 50]
"""
import argparse
import html
import json
import re
import time
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

TOOLS = ["text", "simpletext", "picture", "slideshow", "video", "audio", "pdf", "embed", "shape"]
MIN_ABSTRACT, MIN_WORDS, MAX_WORDS = 40, 50, 5000

ap = argparse.ArgumentParser()
ap.add_argument("path", nargs="?", default="data/expositions.jsonl")
ap.add_argument("--top", type=int, default=50)
ap.add_argument("--out", default="data/neighbours_baseline.json")
args = ap.parse_args()

t0 = time.time()
rows = [json.loads(l) for l in open(args.path, encoding="utf-8")]
ids = [r["id"] for r in rows]
n = len(rows)

# --- D2: which expositions may be recommended -------------------------------
eligible = np.array(
    [len(r["abstract"].strip()) >= MIN_ABSTRACT or (r["wordcount"] or 0) >= MIN_WORDS for r in rows]
)
by_abstract = defaultdict(list)
for i, r in enumerate(rows):
    a = " ".join(r["abstract"].split()).lower()
    if len(a) >= MIN_ABSTRACT:
        by_abstract[a].append(i)
n_dupes = 0
for group in by_abstract.values():
    for i in sorted(group, key=lambda i: ids[i])[1:]:
        eligible[i] = False
        n_dupes += 1
# --- D7: institution / portal landing pages are not research, never recommend them ---
PORTAL_TITLE = re.compile(r"portal (page|front page|landing)|research portal|catalogue portal|\brc portal|"
                          r"institution(al)? portal|portal admins|portal feeds|portal partner|^portal of |"
                          r"landing page|- portal$", re.I)
PORTAL_ABSTRACT = re.compile(r"portal (page|landing page)|landing page|portal on research catalogue|"
                             r"research catalogue portal|here you can browse the archive|"
                             r"overview of research (projects|activities)|welcome to the portal", re.I)


def is_portal(r):
    title = re.sub(r"\[.*?\]", "", html.unescape(r["title"])).strip()  # drop "[resubmitted to … Portal]"
    return bool(PORTAL_TITLE.search(title) or PORTAL_ABSTRACT.search(" ".join(r["abstract"].split())[:100]))


portal = np.array([is_portal(r) for r in rows])
eligible &= ~portal
print(f"{n} expositions, {eligible.sum()} eligible as recommendations "
      f"({n_dupes} duplicate abstracts and {portal.sum()} portal pages hidden)")


def top_n(S, query_rows=None):
    """Top-N eligible neighbours per row of dense similarity matrix S (n x n)."""
    S = S.astype(np.float32, copy=True)
    S[:, ~eligible] = -1
    np.fill_diagonal(S, -1)
    k = args.top
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    part = np.take_along_axis(S, idx, axis=1)
    order = np.argsort(-part, axis=1, kind="stable")
    idx, part = np.take_along_axis(idx, order, 1), np.take_along_axis(part, order, 1)
    out = []
    for i in range(n):
        keep = part[i] > 0
        out.append([[ids[j], round(float(s), 4)] for j, s in zip(idx[i][keep], part[i][keep])])
    return out


signals = {}

# --- keywords: Jaccard ------------------------------------------------------
vocab = {}
kw_sets = [set(r["keywords"]) for r in rows]
data, ri, ci = [], [], []
for i, ks in enumerate(kw_sets):
    for k in ks:
        ri.append(i); ci.append(vocab.setdefault(k, len(vocab))); data.append(1)
from scipy.sparse import csr_matrix  # sklearn dependency

K = csr_matrix((data, (ri, ci)), shape=(n, len(vocab)), dtype=np.float32)
inter = (K @ K.T).toarray()
sizes = np.asarray(K.sum(1)).ravel()
union = sizes[:, None] + sizes[None, :] - inter
with np.errstate(divide="ignore", invalid="ignore"):
    signals["keywords"] = top_n(np.where(union > 0, inter / union, 0))
del inter, union
print(f"keywords done ({time.time() - t0:.0f}s)")

# --- topic: TF-IDF on title + abstract + keywords ---------------------------
docs = [f'{r["title"]}. {r["abstract"]} {" ".join(r["keywords"])}' for r in rows]
tf = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english", strip_accents="unicode")
X = tf.fit_transform(docs)
signals["topic"] = top_n((X @ X.T).toarray())
print(f"topic done, vocab {X.shape[1]} ({time.time() - t0:.0f}s)")

# --- fulltext: TF-IDF on page text ------------------------------------------
docs = [" ".join(r["text"].split()[:MAX_WORDS]) for r in rows]
tf = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english",
                     strip_accents="unicode", max_features=200_000)
X = tf.fit_transform(docs)
signals["fulltext"] = top_n((X @ X.T).toarray())
print(f"fulltext done, vocab {X.shape[1]} ({time.time() - t0:.0f}s)")

# --- form: media mix ----------------------------------------------------------
F = normalize(np.array([[r["tools"].get(t, 0) for t in TOOLS] for r in rows], dtype=np.float32), norm="l1")
F = normalize(F)  # unit length for cosine
signals["form"] = top_n(F @ F.T)
print(f"form done ({time.time() - t0:.0f}s)")

out = {
    "signals": list(signals),
    "top": args.top,
    "eligible": [ids[i] for i in range(n) if eligible[i]],
    "neighbours": {str(ids[i]): {s: signals[s][i] for s in signals} for i in range(n)},
}
json.dump(out, open(args.out, "w"), separators=(",", ":"))
print(f"wrote {args.out} in {time.time() - t0:.0f}s")
