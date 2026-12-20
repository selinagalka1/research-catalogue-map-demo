"""Better names for the map's themes -> updates the theme names in app/map/map-data.js.

map.py names each theme from the raw author keywords, which gave doubled names
("filmmaking · film-making"), course and institution tags ("idg2000 · ntnu"),
non-English catch-alls ("taiteellinen tutkimus") and journal names. This renames them
from cleaner material, without changing the map layout:
  - terms: the shared vocabulary (author keywords mapped to their vocabulary term,
    variants merged) plus the AI vocabulary keywords (data/summaries.jsonl);
  - only terms used by >= 4 expositions from >= 3 different authors in the theme;
  - ranked by how typical they are for the theme (share inside vs. overall);
  - catch-alls ("artistic research", "performance", "music"…) and institution names left out;
  - no near-doubles in one name (shared word stems), and every term used in one theme
    name only (larger themes choose first), so names stay distinct.
Names are counted from the data, not generated. The old name is kept as `keyword_name`.

Run after map.py and summarize.py:  .venv/bin/python scripts/name_themes.py
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

MAP = Path("app/map/map-data.js")
m = json.loads(MAP.read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";"))
P, T = m["points"], m["themes"]
rows = {r["id"]: r for r in map(json.loads, open("data/expositions.jsonl", encoding="utf-8"))}

vocab = json.load(open("data/vocab.json"))["vocab"]
term_of = {x: v["term"] for v in vocab for x in [v["term"], *v["variants"]]}
GENERIC = {"artistic reasearch", "arts-based research", "practice-led research", "practice-as-research", "creative practice",
           "methods", "research", "art", "artistic process", "collaboration", "interdisciplinarity", "performance", "music",
           "visual art", "aesthetics", "contemporary art", "experimental", "experimentation", "art practice", "process",
           "documentation", "reflection", "artistic collaboration", "collaborative processes", "creative process", "jazz voice"}
INSTITUTION = re.compile(r"codarts|conservator|academy|akademi|university|universit|hogeschool|school|kabk|ntnu|koncon|"
                         r"lectorate|lectoraat|portal|bachelor|master|phd|faculty|\d", re.I)
ai = {}
if Path("data/summaries.jsonl").exists():
    for line in open("data/summaries.jsonl", encoding="utf-8"):
        x = json.loads(line)
        ai[x["id"]] = x["keywords"]


def terms(e):
    t = {term_of[k] for k in rows[e]["keywords"] if k in term_of} | set(ai.get(e, []))
    return {x for x in t if x not in GENERIC and not INSTITUTION.search(x)}


stem = lambda w: re.sub(r"[^a-z]", "", w.lower())[:6]
author = lambda e: rows[e]["author_id"] or rows[e]["author"]


def candidates(members):
    docs = {p[0]: terms(p[0]) for p in members}
    inside, who = Counter(), {}
    for e, ts in docs.items():
        for x in ts:
            inside[x] += 1
            who.setdefault(x, set()).add(author(e))
    return {x: (v / len(members)) / (overall[x] / n_all) * np.log1p(v)
            for x, v in inside.items() if v >= 4 and len(who[x]) >= 3}


pub = [p for p in P if p[7] == "published"]
overall = Counter(t for p in pub for t in terms(p[0]))
n_all = len(pub)
used = set()
order = sorted(range(len(T)), key=lambda i: -sum(1 for p in pub if p[3] == i))
for ti in order:
    members = [p for p in pub if p[3] == ti]
    if len(members) < 10:  # mostly work in progress: name from all its expositions
        members = [p for p in P if p[3] == ti]
    scores = candidates(members)
    picked = []
    for x, _ in sorted(scores.items(), key=lambda kv: -kv[1]):
        if x in used or any(stem(w) in {stem(u) for y in picked for u in y.split()} for w in x.split()):
            continue
        picked.append(x)
        if len(picked) == 3:
            break
    t = T[ti]
    t.setdefault("keyword_name", t["name"])
    if picked:
        t["name"], t["from"] = " · ".join(picked), "vocabulary"
        used.update(picked)
    print(f"{len(members):4}  {t['keyword_name'][:44]:44} -> {t['name']}")

text = MAP.read_text(encoding="utf-8")
head = text.split("=", 1)[0]
MAP.write_text(f"{head}= {json.dumps(m, ensure_ascii=False, separators=(',', ':'))};\n", encoding="utf-8")
print(f"updated theme names in {MAP}")
