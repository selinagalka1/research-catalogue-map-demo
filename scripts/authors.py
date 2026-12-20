"""Author names per map point -> app/map/author-data.js.

For each exposition on the map: the author plus co-authors (duplicates removed, order
kept). Lists show a short form: "A", "A and B", or "A et al." for three or more; the
exposition view shows all names ("full", only stored when there are co-authors).

Names are public on the Research Catalogue, but a page listing them all is a new
collection of personal data: keep this file out of any public version unless agreed.

Usage: .venv/bin/python scripts/authors.py
"""
import json
from pathlib import Path


def names(r):
    out = []
    for n in [r.get("author") or ""] + list(r.get("coauthors") or []):
        n = " ".join(str(n).split())
        if n and n.lower() not in (x.lower() for x in out):
            out.append(n)
    return out


def short(ns):
    if not ns:
        return ""
    if len(ns) == 1:
        return ns[0]
    if len(ns) == 2:
        return f"{ns[0]} and {ns[1]}"
    return f"{ns[0]} et al."


m = json.loads(Path("app/map/map-data.js").read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";"))
rows = {r["id"]: r for r in map(json.loads, open("data/expositions.jsonl", encoding="utf-8"))}
all_names = [names(rows[p[0]]) for p in m["points"]]
out = {"short": [short(ns) for ns in all_names],
       "full": {str(i): ns for i, ns in enumerate(all_names) if len(ns) > 1}}
Path("app/map/author-data.js").write_text("window.AUTHOR_DATA = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
print(f"{len(all_names)} points, {sum(1 for ns in all_names if not ns)} without author, "
      f"{len(out['full'])} with co-authors -> app/map/author-data.js")
