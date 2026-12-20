"""Remove every exposition that is not published from the app data (app/map/*-data.js).

On the Research Catalogue, work in progress is not published: it is private by
default, its authors may share it and withdraw it again, and it can still change.
A link check on 20 Dec 2026 found 5 of 100 sampled in-progress expositions no
longer open without login. The public demo therefore keeps only the expositions
with status "published" (2,988 in the snapshot of 1 Nov 2026).

Nothing is recomputed. Map positions, scores and all lists of published
expositions stay exactly as they were, because the app hid work in progress by
default anyway. Only the positions of the remaining expositions are renumbered,
in every file at once, since the files refer to expositions by position.

Run it last, after the other scripts. Running it twice changes nothing.

Usage: python3 scripts/published_only.py [--dir app/map]
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="app/map")
args = ap.parse_args()
d = Path(args.dir)


def load(name):
    prefix, payload = (d / name).read_text(encoding="utf-8").split("=", 1)
    return prefix.strip(), json.loads(payload.strip().rstrip(";"))


def save(name, prefix, obj):
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    (d / name).write_text(f"{prefix} = {payload};\n", encoding="utf-8")


files = {f: load(f) for f in ["map-data.js", "rec-data.js", "concept-data.js",
                              "summary-data.js", "kind-data.js", "author-data.js"]}
m = files["map-data.js"][1]
F = {f: k for k, f in enumerate(m["fields"])}
keep = [i for i, p in enumerate(m["points"]) if p[F["status"]] == "published"]
new = {old: n for n, old in enumerate(keep)}  # old position -> new position (order kept)
remap = lambda xs: [new[x] for x in xs if x in new]
remap_keys = lambda dct: {str(new[int(k)]): v for k, v in dct.items() if int(k) in new}
print(f"{len(m['points'])} expositions, {len(keep)} published are kept")

# --- map-data.js: points, their top-5 lists, the "why" evidence per pair, theme sizes
points = []
for i in keep:
    p = list(m["points"][i])
    p[F["similar_pub"]] = remap(p[F["similar_pub"]])
    p[F["similar"]] = p[F["similar_pub"]]  # "among all" is now "among published"
    points.append(p)
m["points"] = points
m["why"] = {f"{new[int(a)]}-{new[int(b)]}": v for k, v in m["why"].items()
            for a, b in [k.split("-")] if int(a) in new and int(b) in new}
for t, th in enumerate(m["themes"]):
    th["n"] = sum(1 for p in points if p[F["theme"]] == t)

# --- rec-data.js: candidates with their rarities (K values per candidate), per-exposition fields
r = files["rec-data.js"][1]
K = len(r["signals"])
cand, rar = [], []
for i in keep:
    c_new, r_new = [], []
    for c, j in enumerate(r["cand"][i]):
        if j in new:
            c_new.append(new[j])
            r_new += r["rarity10"][i][c * K:(c + 1) * K]
    cand.append(c_new)
    rar.append(r_new)
r["cand"], r["rarity10"] = cand, rar
r["author"] = [r["author"][i] for i in keep]  # author group ids, not positions
r["kw"] = [r["kw"][i] for i in keep]
r["thumb"] = remap_keys(r["thumb"])

# --- concept-data.js: per concept [position, z, flag]; language per exposition
c = files["concept-data.js"][1]
for con in c["concepts"]:
    con["r"] = [[new[x[0]], *x[1:]] for x in con["r"] if x[0] in new]
c["lang"] = [c["lang"][i] for i in keep]

# --- summary-data.js, kind-data.js, author-data.js
s = files["summary-data.js"][1]
s["summary"], s["ai_keywords"] = remap_keys(s["summary"]), remap_keys(s["ai_keywords"])
k = files["kind-data.js"][1]
k["k"] = [k["k"][i] for i in keep]
a = files["author-data.js"][1]
a["short"] = [a["short"][i] for i in keep]
a["full"] = remap_keys(a["full"])

for name, (prefix, obj) in files.items():
    save(name, prefix, obj)
    print(f"wrote {d / name} ({(d / name).stat().st_size / 1e6:.1f} MB)")
