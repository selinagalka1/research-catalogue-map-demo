"""Descriptive statistics of data/expositions.jsonl -> data/stats.json (and printed).

Usage: .venv/bin/python scripts/stats.py [data/expositions.jsonl]
"""
import json
import statistics as st
import sys
from collections import Counter

from langdetect import DetectorFactory, detect

DetectorFactory.seed = 0  # deterministic language detection


def lang(text):
    try:
        return detect(text) if len(text) >= 40 else "too-short"
    except Exception:
        return "unknown"


path = sys.argv[1] if len(sys.argv) > 1 else "data/expositions.jsonl"
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
n = len(rows)
pct = lambda c: f"{c} ({100 * c / n:.1f}%)"

kw = Counter(k for r in rows for k in r["keywords"])
kw_per = [len(r["keywords"]) for r in rows]
words = [r["wordcount"] or 0 for r in rows]
langs_abs = Counter(lang(r["abstract"]) for r in rows)
langs_txt = Counter(lang(r["text"][:3000]) for r in rows)
tools = Counter()
for r in rows:
    for t, c in r["tools"].items():
        if c:
            tools[t] += 1  # number of expositions using this tool type

s = {
    "expositions": n,
    "status": Counter(r["status"] for r in rows).most_common(),
    "with_abstract": pct(sum(bool(r["abstract"]) for r in rows)),
    "with_keywords": pct(sum(bool(r["keywords"]) for r in rows)),
    "with_text_50+_words": pct(sum(w >= 50 for w in words)),
    "with_nothing_textual(no abstract, no keywords, <50 words)": pct(sum(
        not r["abstract"] and not r["keywords"] and (r["wordcount"] or 0) < 50 for r in rows)),
    "keywords_per_expo_median": st.median(kw_per),
    "distinct_keywords": len(kw),
    "keywords_used_once": sum(1 for c in kw.values() if c == 1),
    "top_keywords": kw.most_common(40),
    "wordcount_median": st.median(words),
    "wordcount_p90": sorted(words)[int(0.9 * n)],
    "abstract_language": langs_abs.most_common(15),
    "text_language": langs_txt.most_common(15),
    "expositions_using_tool_type": tools.most_common(),
    "with_links_to_other_expositions": pct(sum(bool(r["linked_expositions"]) for r in rows)),
    "years": sorted(Counter(r["year"] for r in rows if r["year"]).items()),
    "top_portals": Counter(p for r in rows for p in r["published_in"]).most_common(15),
    "licenses": Counter(r["license"] for r in rows).most_common(),
}
json.dump(s, open("data/stats.json", "w"), indent=1, ensure_ascii=False)
for k, v in s.items():
    print(f"{k}: {v}")
