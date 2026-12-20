"""Shared keyword vocabulary from the authors' own keywords -> data/vocab.json.

Author keywords are free text: half the expositions have none and 69% of all
keywords are used once. This builds a fixed list that an LLM can later choose
from, so every exposition gets keywords from the same vocabulary (decision D9).

1. Candidates: keywords used by >= 5 different authors (so one author's series
   or one course cannot add a term).
2. Drop institution / programme / course tags and terms too generic to help.
3. Merge near-duplicates and translations (soundart = sound art, fotografia =
   photography) by embedding each term with qwen3-embedding-8b on DHinfra and
   joining terms with cosine >= --merge (0.90; at 0.86 different instruments
   and concepts merged, e.g. clarinet -> flute, loss -> failure). The term used by most authors names
   the group.

Usage: .venv/bin/python scripts/vocab.py [--min-authors 5] [--merge 0.90]
"""
import argparse
import json
import os
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--min-authors", type=int, default=5)
ap.add_argument("--merge", type=float, default=0.90)
ap.add_argument("--out", default="data/vocab.json")
args = ap.parse_args()

for line in open(".env"):
    if "=" in line and not line.startswith("#"):
        k, v = line.strip().split("=", 1)
        os.environ.setdefault(k, v)

rows = [json.loads(l) for l in open("data/expositions.jsonl", encoding="utf-8")]
authors, uses = defaultdict(set), Counter()
for r in rows:
    for k in r["keywords"]:
        authors[k].add(r["author_id"] or r["author"])
        uses[k] += 1

INSTITUTIONAL = re.compile(
    r"\b(bachelor|master|ma|ba|phd|ntnu|kabk|koncon|conservatoire|conservatory|academy|university|"
    r"universit|hogeschool|school|faculty|lectorate|lectoraat|course|module|semester|thesis|"
    r"exam|student|group|gruppe|class|portal|teachers of|kmd|kmd_\w+)\b|\b[a-z]*\d{3,}|covid", re.I)
GENERIC = {"artistic research", "research", "art", "arts", "artistic practice", "practice",
           "practice-based research", "practice based research", "art research", "kunstnerisk forskning",
           "taiteellinen tutkimus", "konstnärlig forskning", "onderzoek", "research catalogue", "rc",
           "exposition", "project", "keywords"}
cand = [k for k, a in authors.items() if len(a) >= args.min_authors
        and not INSTITUTIONAL.search(k) and k not in GENERIC and len(k) > 1]
dropped = sorted(k for k, a in authors.items() if len(a) >= args.min_authors and k not in cand)
print(f"{len(cand)} candidate terms; dropped {len(dropped)}: {dropped}")

# --- embed the terms ---
url = os.environ["DHINFRA_BASE_URL"].rstrip("/") + "/embeddings"
E = []
for s in range(0, len(cand), 64):
    req = urllib.request.Request(url, json.dumps({"model": "qwen3-embedding-8b", "input": cand[s:s + 64]}).encode(),
                                 {"Authorization": f"Bearer {os.environ['DHINFRA_API_KEY']}", "Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=300))
    E += [x["embedding"] for x in sorted(d["data"], key=lambda x: x["index"])]
E = np.array(E, dtype=np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True)

# --- merge: most-used term first; each later term joins the first group it is close enough to ---
order = sorted(range(len(cand)), key=lambda i: (-len(authors[cand[i]]), cand[i]))
heads, groups = [], {}
for i in order:
    if heads:
        sims = E[heads] @ E[i]
        j = int(np.argmax(sims))
        if sims[j] >= args.merge:
            groups[heads[j]].append(i)
            continue
    heads.append(i)
    groups[i] = [i]

vocab = [{"term": cand[h], "variants": [cand[i] for i in groups[h][1:]],
          "authors": len(set().union(*(authors[cand[i]] for i in groups[h]))),
          "uses": sum(uses[cand[i]] for i in groups[h])} for h in heads]
vocab.sort(key=lambda v: -v["authors"])
Path(args.out).write_text(json.dumps({"min_authors": args.min_authors, "merge": args.merge,
                                      "dropped": dropped, "vocab": vocab}, ensure_ascii=False, indent=1))
print(f"{len(vocab)} terms after merging -> {args.out}")
for v in vocab:
    if v["variants"]:
        print(f"  {v['term']:32} <- {', '.join(v['variants'])}")
