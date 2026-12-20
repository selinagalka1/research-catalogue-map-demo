"""Data for the slider recommender on the map (Control) -> app/map/rec-data.js.

For every exposition on the map: the candidates = the union of the top --per-signal
results of each of the six signals in data/neighbours.json, and for each candidate the
EXACT score of all six signals (not only of the signal that found it), so the browser
can re-rank them live for any slider weights.

The six signals live on very different scales (an embedding cosine of 0.6 is high, a
keyword Jaccard of 0.1 is high, a media-mix cosine of 0.9 is common). Each raw score is
therefore turned into a *rarity* against --ref random pairs:
    rarity = -log10(share of random pairs that score at least as high)
so 1 = as similar as the top 10% of random pairs, 2 = top 1%, 3 = top 0.1% (capped at
log10(--ref)). Rarities are comparable across signals; a slider weights them.

Also per exposition: an author index (for the "at most 2 per author" rule, D3; no names
are published) and its normalised keywords (to show shared keywords for any pair).

Seventh signal, "visual": cosine of the cover-thumbnail embeddings (qwen3-vl-embedding-8b,
from embed_thumbnails.py), where both expositions have a cover; otherwise "not available".

Usage: .venv/bin/python scripts/rec.py [--per-signal 8] [--ref 50000]
"""
import argparse
import html
import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ap = argparse.ArgumentParser()
ap.add_argument("--per-signal", type=int, default=8)
ap.add_argument("--ref", type=int, default=50_000)
ap.add_argument("--fulltext-agg", type=int, default=3)
ap.add_argument("--out", default="app/map/rec-data.js")
args = ap.parse_args()
t0 = time.time()

SIGNALS = ["topic_emb", "fulltext_emb", "topic", "fulltext", "keywords", "form", "visual"]
LABELS = ["Topic meaning (embeddings)", "Full-text meaning (embeddings)", "Same words (abstract)", "Same words (full text)",
          "Shared keywords", "Media mix", "Looks similar (cover, image embeddings)"]
K = len(SIGNALS)

# --- the map's points, in the map's order ---
m = json.loads(Path("app/map/map-data.js").read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";"))
ids = [p[0] for p in m["points"]]
pos = {e: i for i, e in enumerate(ids)}
N = len(ids)
rows = {r["id"]: r for r in map(json.loads, open("data/expositions.jsonl", encoding="utf-8"))}
R = [rows[e] for e in ids]
nb = json.load(open("data/neighbours.json"))["neighbours"]
print(f"{N} expositions")

# --- the six raw signals, computed exactly for any pair ---
tpos = {e: i for i, e in enumerate(json.load(open("data/emb/topic_ids.json")))}
E = np.load("data/emb/topic.npy").astype(np.float32)[[tpos[e] for e in ids]]

# Full-text chunks, sorted by the map position of their exposition, so each exposition's
# chunks are one contiguous block C[start:end].
C = np.load("data/emb/fulltext.npy").astype(np.float32)
owner = np.array([pos.get(json.loads(l)["expo"], -1) for l in open("data/emb/fulltext_chunks.jsonl")])
order = np.argsort(owner, kind="stable")
C, owner = C[order], owner[order]
uniq, first = np.unique(owner, return_index=True)
SPAN = {int(o): (int(a), int(b)) for o, a, b in zip(uniq, first, np.r_[first[1:], len(owner)]) if o >= 0}
span = SPAN.get

tf = dict(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english", strip_accents="unicode")
W_topic = TfidfVectorizer(**tf).fit_transform(
    [f'{html.unescape(r["title"])}. {r["abstract"]} {" ".join(r["keywords"])}' for r in R]).tocsr()
W_full = TfidfVectorizer(max_features=200_000, **tf).fit_transform(
    [" ".join(r["text"].split()[:5000]) for r in R]).tocsr()
kw = [set(r["keywords"]) for r in R]
TOOLS = ["text", "simpletext", "picture", "slideshow", "video", "audio", "pdf", "embed", "shape"]
M = normalize(normalize(np.array([[r["tools"].get(t, 0) for t in TOOLS] for r in R], dtype=np.float32), norm="l1"))
# Cover images: poz's thumbnail embeddings (qwen3-vl-embedding-8b, embed_thumbnails.py).
# Only expositions with a cover thumbnail have them; for the others the signal is "not available".
VIS = np.full(N, -1)
V = np.zeros((0, 4096), dtype=np.float32)
THUMB, VNB = {}, {}
if Path("data/thumb_embeddings.f16").exists():
    vids = [int(l) for l in open("data/thumb_embeddings_ids.txt") if l.strip()]
    Vall = np.fromfile("data/thumb_embeddings.f16", dtype=np.float16).reshape(len(vids), -1).astype(np.float32)
    Vall /= np.linalg.norm(Vall, axis=1, keepdims=True) + 1e-9
    keep = [(k, pos[e]) for k, e in enumerate(vids) if e in pos]
    V = Vall[[k for k, _ in keep]]
    for row, (_, i) in enumerate(keep):
        VIS[i] = row
    for l in open("data/thumbnails.jsonl", encoding="utf-8"):
        x = json.loads(l)
        if int(x["id"]) in pos and (x.get("thumb_2x") or x.get("thumb")):
            THUMB[pos[int(x["id"])]] = x.get("thumb_2x") or x.get("thumb")
    # visual top neighbours, for the candidate lists
    S = V @ V.T
    np.fill_diagonal(S, -1)
    for row in range(len(V)):
        top = np.argpartition(-S[row], args.per_signal)[: args.per_signal]
        VNB[keep[row][1]] = [keep[t][1] for t in top[np.argsort(-S[row][top])]]
    del S
print(f"signals ready, {len(V)} cover images ({time.time() - t0:.0f}s)")


def fulltext_scores(i, cands):
    """Mean of the K best passage matches of i into each candidate; NaN if either has no text."""
    out = np.full(len(cands), np.nan, dtype=np.float32)
    si = span(i)
    if si is None:
        return out
    Q = C[si[0]:si[1]]
    for k, j in enumerate(cands):
        sj = span(j)
        if sj is None:
            continue
        best = (Q @ C[sj[0]:sj[1]].T).max(1)  # each query passage's best match in j
        out[k] = np.sort(best)[::-1][: args.fulltext_agg].mean()
    return out


def scores(i, cands):
    cands = np.asarray(cands)
    kj = [len(kw[i] & kw[j]) / len(kw[i] | kw[j]) if kw[i] | kw[j] else 0.0 for j in cands]
    return np.vstack([
        E[cands] @ E[i],
        fulltext_scores(i, cands),
        np.asarray(W_topic[cands].multiply(W_topic[i]).sum(1)).ravel(),
        np.asarray(W_full[cands].multiply(W_full[i]).sum(1)).ravel(),
        np.array(kj, dtype=np.float32),
        M[cands] @ M[i],
        np.array([float(V[VIS[i]] @ V[VIS[j]]) if VIS[i] >= 0 and VIS[j] >= 0 else np.nan for j in cands], dtype=np.float32),
    ])  # K x len(cands)


# --- reference: the same six scores for random pairs ---
rng = np.random.default_rng(0)
ref = [[] for _ in SIGNALS]
for _ in range(args.ref):
    a, b = rng.integers(0, N, 2)
    if a == b:
        continue
    s = scores(a, [b])[:, 0]
    for k in range(K):
        if not np.isnan(s[k]):
            ref[k].append(s[k])
ref = [np.sort(np.array(x, dtype=np.float32)) for x in ref]
print(f"reference from random pairs: {[len(x) for x in ref]} ({time.time() - t0:.0f}s)")
CAP = [np.log10(len(x)) for x in ref]


def rarity(k, v):
    if np.isnan(v):
        return -1  # signal not available for this pair (no full text / no cover image)
    at_least = len(ref[k]) - np.searchsorted(ref[k], v - 1e-7)  # random pairs scoring >= v
    return round(float(min(CAP[k], -np.log10(max(at_least, 1) / len(ref[k])))), 1)


# --- candidates and their rarities ---
cand_out, rar_out, n_c = [], [], []
for i, e in enumerate(ids):
    c = []
    for s in SIGNALS[:-1]:  # text-based signals: from neighbours.json
        for x in nb[str(e)][s][: args.per_signal]:
            j = pos.get(x[0])
            if j is not None and j != i and j not in c:
                c.append(j)
    for j in VNB.get(i, []):  # visual: nearest covers
        if j != i and j not in c:
            c.append(j)
    S = scores(i, c) if c else np.zeros((K, 0))
    cand_out.append(c)
    rar_out.append([int(round(rarity(k, S[k, n]) * 10)) for n in range(len(c)) for k in range(K)])
    n_c.append(len(c))
    if i % 1000 == 0:
        print(f"  {i}/{N} ({time.time() - t0:.0f}s)", flush=True)

authors = {}
author_idx = [authors.setdefault(r["author_id"] or r["author"], len(authors)) for r in R]
payload = json.dumps({
    "signals": SIGNALS, "labels": LABELS, "cap": [round(c, 2) for c in CAP],
    "cand": cand_out, "rarity10": rar_out,  # rarity * 10 per (candidate, signal); -10 = not available
    "author": author_idx, "kw": [sorted(k)[:12] for k in kw],
    # cover thumbnails (signed RC links, they expire: see data/thumbnails.jsonl); index -> url
    "thumb": {str(i): u for i, u in THUMB.items()},
}, ensure_ascii=False, separators=(",", ":"))
Path(args.out).write_text(f"window.REC_DATA = {payload};\n", encoding="utf-8")
print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB), "
      f"{np.mean(n_c):.0f} candidates per exposition on average, {time.time() - t0:.0f}s")
