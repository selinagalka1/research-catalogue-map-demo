"""Slim the Research Catalogue dump (rc_dict.json, ~3 GB) into one JSON line per exposition.

The dump is a single JSON object {exposition_id: record}. It is streamed with ijson,
so the whole file is never loaded into memory.

Usage:
    .venv/bin/python scripts/prepare.py rc_dict.json data/expositions.jsonl
"""
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import ijson

VIEW_ID = re.compile(r"researchcatalogue\.net/view/(\d+)")


def norm_keyword(k: str) -> str:
    k = re.sub(r"\s+", " ", k.strip().lower())
    return k.strip(" .,;:#\"'")


def year_of(created, last_modified):
    """`created` comes as 'dd/mm/yyyy' or ISO 8601; fall back to the last-modified epoch."""
    if isinstance(created, str):
        m = re.search(r"(19|20)\d{2}", created)
        if m:
            return int(m.group(0))
    if isinstance(last_modified, (int, float)):
        return datetime.fromtimestamp(last_modified, tz=timezone.utc).year
    return None


def linked_expo_ids(rec, own_id):
    """IDs of other expositions this one links to (record-level and page-level links)."""
    urls = list((rec.get("hyperlinks") or {}).get("other_expositions") or [])
    for page in (rec.get("pages") or {}).values():
        urls += (page.get("hyperlinks") or {}).get("other_expositions") or []
    ids = {int(m.group(1)) for u in urls if isinstance(u, str) for m in [VIEW_ID.search(u)] if m}
    ids.discard(own_id)
    return sorted(ids)


def slim(rec):
    meta = rec.get("meta") or {}
    pages = rec.get("pages") or {}
    text = rec.get("text") or {}
    expo_id = int(rec.get("id") or meta.get("id"))

    tool_counts = Counter()
    for page in pages.values():
        for tool_type, tools in (page.get("tools") or {}).items():
            tool_counts[tool_type.removeprefix("tool-")] += len(tools or [])

    keywords_raw = [k for k in (meta.get("keywords") or []) if isinstance(k, str) and k.strip()]
    author = meta.get("author") or {}
    return {
        "id": expo_id,
        "title": (meta.get("title") or "").strip(),
        "abstract": (meta.get("abstract") or "").strip(),
        "keywords": sorted({norm_keyword(k) for k in keywords_raw if norm_keyword(k)}),
        "keywords_raw": keywords_raw,
        "author": author.get("name"),
        "author_id": author.get("id"),
        "coauthors": [c.get("name") for c in (meta.get("coauthors") or []) if isinstance(c, dict)],
        "status": meta.get("status"),
        "license": meta.get("license"),
        "created": meta.get("created"),
        "year": year_of(meta.get("created"), meta.get("last-modified")),
        "published_in": [p.get("name") for p in (meta.get("published_in") or []) if isinstance(p, dict)],
        "doi": (meta.get("doi") or {}).get("url"),
        "url": meta.get("default-page") or rec.get("url"),
        "n_pages": len(pages),
        "tools": dict(tool_counts),
        "linked_expositions": linked_expo_ids(rec, expo_id),
        "n_external_links": len((rec.get("hyperlinks") or {}).get("external") or []),
        "wordcount": text.get("wordcount"),
        "text": (text.get("content") or "").strip(),
    }


def main(src, dst):
    """Writes dst (.jsonl, one exposition per line) and dst with .json suffix
    ({"<id>": exposition, ...}, same shape as the original dump)."""
    dst = Path(dst)
    dst_json = dst.with_suffix(".json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    start, n, errors = time.time(), 0, 0
    with open(src, "rb") as f, open(dst, "w", encoding="utf-8") as out, \
            open(dst_json, "w", encoding="utf-8") as out_json:
        out_json.write("{\n")
        for key, rec in ijson.kvitems(f, "", use_float=True):
            try:
                row = slim(rec)
                line = json.dumps(row, ensure_ascii=False)
                out.write(line + "\n")
                out_json.write(("" if n == 0 else ",\n") + json.dumps(str(row["id"])) + ": " + line)
                n += 1
            except Exception as e:  # keep going; report at the end
                errors += 1
                print(f"skip {key}: {e!r}", file=sys.stderr)
            if n % 1000 == 0:
                print(f"{n} expositions, {time.time() - start:.0f}s", file=sys.stderr)
        out_json.write("\n}\n")
    print(f"done: {n} expositions, {errors} errors, {time.time() - start:.0f}s -> {dst}, {dst_json}",
          file=sys.stderr)


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) >= 3 else ("rc_dict.json", "data/expositions.jsonl")))
