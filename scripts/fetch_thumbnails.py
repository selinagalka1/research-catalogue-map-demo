"""Fetch fresh thumbnail links of the expositions from the live Research Catalogue.

The dump's `meta.thumb` links are expired and the exposition pages do not show the
cover image, but the search result cards do. Each exposition (those with a `meta.thumb`)
is looked up by title and its card is matched by exposition id.
The card's 2x image (about 200 px wide) is kept as `thumb_2x`, the 1x as `thumb`.

Writes data/thumbnails.jsonl (progress, resumable) and data/thumbnails.json
({"<expo id>": {"id", "title", "page", "thumb", "thumb_2x"}}). Signed links expire, so
use them soon after fetching.

Usage:
    python scripts/fetch_thumbnails.py [workers]
"""
import html
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ijson

DUMP = "rc_dict.json"
PROGRESS = Path("data/thumbnails.jsonl")
OUT = Path("data/thumbnails.json")
SEARCH = "https://www.researchcatalogue.net/search?fulltext={q}&resource=research"
SITE = "https://www.researchcatalogue.net"

CARD = re.compile(r'<li class="content-research[^"]*".*?</li>', re.S)
CARD_LINK = re.compile(r'href="/view/(\d+)/(\d+)')
CARD_IMG = re.compile(r'<img[^>]*?\ssrc="([^"]+)"(?:[^>]*?\ssrcset="([^"]+)")?')
lock = threading.Lock()


def exposition_ids_with_thumb():
    out = []
    with open(DUMP, "rb") as f:
        for key, rec in ijson.kvitems(f, ""):
            meta = rec.get("meta") or {}
            if meta.get("thumb"):
                out.append((key, (meta.get("title") or "").strip()))
    return out


def parse_cards(doc):
    """{expo_id: (page_id, 1x link, 2x link)} for the result cards on a search page."""
    out = {}
    for card in CARD.findall(doc):
        link, img = CARD_LINK.search(card), CARD_IMG.search(card)
        if not (link and img):
            continue
        src = urllib.parse.urljoin(SITE, html.unescape(img.group(1)))
        two_x = None
        for part in html.unescape(img.group(2) or "").split(","):
            url, _, density = part.strip().partition(" ")
            if density == "2x":
                two_x = urllib.parse.urljoin(SITE, url)
        out[link.group(1)] = (link.group(2), src, two_x)
    return out


def search(title, tries=8):
    url = SEARCH.format(q=urllib.parse.quote(title))
    for attempt in range(tries):
        wait = min(2 ** attempt, 60)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "crash-hackathon-rc-recommender/0.1"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read().decode("utf-8", "replace"), None
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
            retry_after = e.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = max(wait, min(int(retry_after), 120))
        except Exception as e:
            err = repr(e)
        time.sleep(wait)
    return None, err


def work(job, out_f):
    expo, title = job
    doc, err = search(title)
    row = {"id": expo, "title": title, "error": err}
    if doc is not None:
        hit = parse_cards(doc).get(expo)
        if hit:
            row.update(page=hit[0], thumb=hit[1], thumb_2x=hit[2])
        else:
            row["error"] = "not in search results"
    with lock:
        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        out_f.flush()


def main(workers):
    jobs = exposition_ids_with_thumb()
    done = set()
    if PROGRESS.exists():
        for line in PROGRESS.read_text(encoding="utf-8").split("\n"):
            if not line:
                continue
            r = json.loads(line)
            if not r["error"] or r["error"] == "not in search results":
                done.add(r["id"])
    todo = [j for j in jobs if j[0] not in done]
    print(f"{len(jobs)} expositions with thumb, {len(done)} done, {len(todo)} to fetch", file=sys.stderr)
    start = time.time()
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS, "a", encoding="utf-8") as out_f, ThreadPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(lambda j: work(j, out_f), todo), 1):
            if n % 250 == 0:
                print(f"{n}/{len(todo)} {time.time() - start:.0f}s", file=sys.stderr)

    rows = {}
    for line in PROGRESS.read_text(encoding="utf-8").split("\n"):
        if not line:
            continue
        r = json.loads(line)
        if r.get("thumb"):
            rows[r["id"]] = {k: r[k] for k in ("id", "title", "page", "thumb", "thumb_2x")}
    OUT.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} of {len(jobs)} thumbnails resolved -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
