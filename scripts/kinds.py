"""Type of publication per map point -> app/map/kind-data.js (for the "Show" filter).

Published expositions are sorted into three kinds by where they are published
(`published_in` in data/expositions.jsonl, all entries, not only the first):
  0 journal : in one of the RC journals (JAR, RUUKKU, Journal of Sonic Studies, VIS,
              HUB, ArteActa, ARJAZZ, or any portal with "journal" in its name)
  1 portal  : in an institutional portal (art schools, universities; also the few
              conference portals)
  2 self    : published under "Research Catalogue" only, i.e. self-published
Work in progress is not a kind here: the map uses the status field for that.
A journal wins over a portal when an exposition is in both.

Usage: .venv/bin/python scripts/kinds.py
"""
import json
import re
from collections import Counter
from pathlib import Path

JOURNALS = {"Journal of Sonic Studies", "Journal for Artistic Research", "RUUKKU - Studies in Artistic Research",
            "VIS - Nordic Journal for Artistic Research", "HUB - Journal of Research in Art, Design and Society",
            "ArteActa – Journal for Performing Arts and Artistic Research", "ARJAZZ - Journal for Artistic Research in Jazz"}
SELF = "Research Catalogue"


def kind(published_in):
    pi = set(published_in or [])
    if pi & JOURNALS or any(re.search(r"journal", p, re.I) for p in pi):
        return 0
    if pi - {SELF}:
        return 1
    return 2


m = json.loads(Path("app/map/map-data.js").read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";"))
rows = {r["id"]: r for r in map(json.loads, open("data/expositions.jsonl", encoding="utf-8"))}
k = [kind(rows[p[0]]["published_in"]) for p in m["points"]]
out = {"kinds": ["journal", "portal", "self"], "k": k}
Path("app/map/kind-data.js").write_text("window.KIND_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
pub = [k[i] for i, p in enumerate(m["points"]) if rows[p[0]]["status"] == "published"]
c = Counter(pub)
print("published on the map:", {out["kinds"][x]: c[x] for x in range(3)}, "-> app/map/kind-data.js")
