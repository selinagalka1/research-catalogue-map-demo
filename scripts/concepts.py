"""Concept search data for the map -> app/map/concept-data.js.

Search by meaning without a server: every term of the shared vocabulary
(data/vocab.json) is embedded once with qwen3-embedding-8b, as a search *query*
(with an instruction, which Qwen3 embeddings expect for queries). Each exposition on
the map gets two scores per concept:
  topic    : cosine with the exposition's title + abstract + keywords embedding
  fulltext : mean of its 3 best-matching 400-word passages
Each score becomes a z-score over all expositions for that concept, and the concept
score is their mean (topic alone if there is no full text). Kept per concept: all
expositions with z >= --min-z (at most --top), plus every exposition that carries the
term as a keyword, so the result always includes what a keyword search would find.

Each result is flagged:
  1 = the author gave this keyword (or a variant of it)
  2 = the AI vocabulary keywords include it (data/summaries.jsonl, where done)
  0 = found by meaning only
Also per exposition: the language of its abstract (langdetect, seeded), to count how
many languages a concept reaches.

Usage: .venv/bin/python scripts/concepts.py [--top 80] [--min-z 3.0]
"""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from langdetect import DetectorFactory, detect

DetectorFactory.seed = 0
ap = argparse.ArgumentParser()
ap.add_argument("--top", type=int, default=80)
ap.add_argument("--min-z", type=float, default=3.0)
ap.add_argument("--no-hub-correction", action="store_true")
ap.add_argument("--out", default="app/map/concept-data.js")
args = ap.parse_args()
t0 = time.time()

for line in open(".env"):
    if "=" in line and not line.startswith("#"):
        k, v = line.strip().split("=", 1)
        os.environ.setdefault(k, v)

# Terms: the vocabulary minus catch-alls and a typo that survived vocab.py.
SKIP = {"artistic reasearch", "arts-based research", "practice-led research", "creative practice", "methods"}
vocab = [v for v in json.load(open("data/vocab.json"))["vocab"] if v["term"] not in SKIP]
terms = [v["term"] for v in vocab]

# --- map points ---
m = json.loads(Path("app/map/map-data.js").read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";"))
ids = [p[0] for p in m["points"]]
pos = {e: i for i, e in enumerate(ids)}
N = len(ids)
rows = {r["id"]: r for r in map(json.loads, open("data/expositions.jsonl", encoding="utf-8"))}

# --- embed the concepts as queries ---
INSTRUCT = "Instruct: Given a concept, retrieve artistic research expositions that are about it\nQuery: "
url = os.environ["DHINFRA_BASE_URL"].rstrip("/") + "/embeddings"
Q = []
for s in range(0, len(terms), 64):
    req = urllib.request.Request(url, json.dumps({"model": "qwen3-embedding-8b", "input": [INSTRUCT + t for t in terms[s:s + 64]]}).encode(),
                                 {"Authorization": f"Bearer {os.environ['DHINFRA_API_KEY']}", "Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=300))
    Q += [x["embedding"] for x in sorted(d["data"], key=lambda x: x["index"])]
Q = np.array(Q, dtype=np.float32)
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
print(f"{len(terms)} concepts embedded ({time.time() - t0:.0f}s)")

# --- topic scores ---
tpos = {e: i for i, e in enumerate(json.load(open("data/emb/topic_ids.json")))}
E = np.load("data/emb/topic.npy").astype(np.float32)[[tpos[e] for e in ids]]
T = Q @ E.T  # concepts x expositions

# --- full-text scores: mean of the 3 best passages per exposition ---
C = np.load("data/emb/fulltext.npy").astype(np.float32)
owner = np.array([pos.get(json.loads(l)["expo"], -1) for l in open("data/emb/fulltext_chunks.jsonl")])
keep = owner >= 0
C, owner = C[keep], owner[keep]
order = np.argsort(owner, kind="stable")
C, owner = C[order], owner[order]
uniq, first = np.unique(owner, return_index=True)
bounds = np.r_[first, len(owner)]
F = np.full((len(terms), N), np.nan, dtype=np.float32)
for s in range(0, len(terms), 64):
    S = Q[s:s + 64] @ C.T  # concepts x chunks
    for g, o in enumerate(uniq):
        block = S[:, bounds[g]:bounds[g + 1]]
        k = min(3, block.shape[1])
        F[s:s + 64, o] = -np.sort(-block, axis=1)[:, :k].mean(1)
print(f"full-text scores ({time.time() - t0:.0f}s)")


def z(M):
    mu = np.nanmean(M, axis=1, keepdims=True)
    sd = np.nanstd(M, axis=1, keepdims=True) + 1e-9
    return (M - mu) / sd


ZT, ZF = z(T), z(F)
Z = np.where(np.isnan(ZF), ZT, (ZT + np.nan_to_num(ZF)) / 2)
Z_raw = Z.copy()
if not args.no_hub_correction:
    # Hubness: short, generic texts ("artistic research in general") sit near the centre and
    # score high for *every* concept, e.g. "The Exhibition as Performance" ranked for "love"
    # without a single mention. Keep only what is specific to the concept: subtract each
    # exposition's mean z over all concepts, and re-standardise per concept.
    Z = z(Z - Z.mean(axis=0, keepdims=True))

# --- keyword flags ---
variants = {v["term"]: {v["term"], *v["variants"]} for v in vocab}
ai_kw = {}
p = Path("data/summaries.jsonl")
if p.exists():
    for l in open(p, encoding="utf-8"):
        x = json.loads(l)
        ai_kw[x["id"]] = set(x["keywords"])
author_kw = [set(rows[e]["keywords"]) for e in ids]


def lang(t):
    try:
        return detect(t) if len(t) >= 100 else ""
    except Exception:
        return ""


langs = [lang(rows[e]["abstract"]) for e in ids]
print(f"languages detected ({time.time() - t0:.0f}s)")

concepts, stats = [], []
for c, t in enumerate(terms):
    has_author = {i for i in range(N) if author_kw[i] & variants[t]}
    has_ai = {i for i in range(N) if t in ai_kw.get(ids[i], ())}
    order_c = np.argsort(-Z[c])
    top = [int(i) for i in order_c[: args.top] if Z[c, i] >= args.min_z]
    res = sorted(set(top) | has_author | has_ai, key=lambda i: -Z[c, i])
    concepts.append({"term": t, "variants": sorted(variants[t] - {t}),
                     "r": [[i, round(float(Z[c, i]), 1), 1 if i in has_author else (2 if i in has_ai else 0)] for i in res]})
    stats.append((t, len(has_author), sum(1 for i in res if i not in has_author and i not in has_ai)))

payload = json.dumps({"concepts": concepts, "lang": langs,
                      "note": "z = how far above the average exposition, for this concept; flags 1 author keyword, 2 AI keyword, 0 meaning only"},
                     ensure_ascii=False, separators=(",", ":"))
Path(args.out).write_text(f"window.CONCEPT_DATA = {payload};\n", encoding="utf-8")
hub = Z_raw.mean(axis=0)
print("most 'hubby' expositions (mean z over all concepts):",
      [(rows[ids[i]]["title"][:40], round(float(hub[i]), 2)) for i in np.argsort(-hub)[:5]])
print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")
for t, a, mo in sorted(stats, key=lambda x: -x[1])[:12]:
    print(f"  {t:28} author keyword: {a:4}   meaning only: {mo:3}")
