"""Embed every picture with qwen3-vl-embedding-8b (DHinfra) without storing any image locally.

The API server fetches the image URL itself, so images never touch the disk.
Identical images (same cache hash in the URL) are embedded once. The display-size link
(`src`) is used, and at most MAX_PER_EXPOSITION distinct images per exposition are
embedded, spread evenly over its pictures. Rows embedded by earlier runs at full size
(`src_full`) are kept.

Reads  data/pictures_fresh.json          (python scripts/refresh_pictures.py merge)
Writes data/embeddings.f16               raw float16 matrix, 4096 values per row
       data/embeddings_hashes.txt        image hash of each row, same order
       data/picture_index.json           {"<expo>/<page>/<tool>": "<image hash>"}
       data/embeddings_errors.jsonl      images that could not be embedded

The key of a picture is "<exposition id>/<page id>/<tool id>"; its vector is the row
of its image hash. Interrupted runs resume. Fresh links expire (see `_expiration`).

Usage:
    DHINFRA_API_KEY=... python scripts/embed_pictures.py [workers] [--limit N]
"""
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

API = "https://api.dhinfra.uni-graz.at/v1/embeddings"
MODEL = "qwen3-vl-embedding-8b"
DIM = 4096
SRC = Path("data/pictures_fresh.json")
VECTORS = Path("data/embeddings.f16")
HASHES = Path("data/embeddings_hashes.txt")
INDEX = Path("data/picture_index.json")
ERRORS = Path("data/embeddings_errors.jsonl")

IMAGE_HASH = re.compile(r"/([0-9a-f]{32})(?:[_./?]|$)")
SITE = "https://www.researchcatalogue.net"
MAX_PER_EXPOSITION = 10
lock = threading.Lock()


def embed(url, tries=6):
    body = json.dumps({
        "model": MODEL, "input": "",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}],
    }).encode()
    headers = {"Authorization": "Bearer " + os.environ["DHINFRA_API_KEY"], "Content-Type": "application/json"}
    for attempt in range(tries):
        wait = min(2 ** attempt, 60)
        try:
            req = urllib.request.Request(API, body, headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                return np.asarray(json.load(r)["data"][0]["embedding"], dtype=np.float16), None
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:200].decode('utf-8', 'replace')}"
            if e.code in (400, 404, 422):
                return None, err
            retry_after = e.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = max(wait, min(int(retry_after), 120))
        except Exception as e:
            err = repr(e)
        time.sleep(wait)
    return None, err


def spread(items, n):
    """n items evenly spread over the list (all of them if there are at most n)."""
    if len(items) <= n:
        return items
    return [items[i * len(items) // n] for i in range(n)]


def collect():
    """({key: hash}, {hash: url to embed}) for a sample of at most MAX_PER_EXPOSITION
    distinct images per exposition, spread evenly over its pictures."""
    data = json.loads(SRC.read_text(encoding="utf-8"))
    index, urls = {}, {}
    for expo, rec in data.items():
        distinct = {}
        for pic in rec["pictures"]:
            url = pic.get("src") or pic.get("src_full")
            m = IMAGE_HASH.search(url or "")
            if not m or m.group(1) in distinct:
                continue
            distinct[m.group(1)] = (pic, SITE + url if url.startswith("/") else url)
        for h, (pic, url) in spread(list(distinct.items()), MAX_PER_EXPOSITION):
            index[f"{expo}/{pic['page_id']}/{pic['id']}"] = h
            urls.setdefault(h, url)
    return index, urls


def resume():
    """Done hashes; drops a trailing partial row left by an interrupted run."""
    done = HASHES.read_text(encoding="utf-8").split() if HASHES.exists() else []
    rows = VECTORS.stat().st_size // (DIM * 2) if VECTORS.exists() else 0
    done = done[:rows]
    if VECTORS.exists():
        with open(VECTORS, "r+b") as f:
            f.truncate(len(done) * DIM * 2)
    HASHES.write_text("".join(h + "\n" for h in done), encoding="utf-8")
    return set(done)


def main(workers, limit):
    index, urls = collect()
    INDEX.write_text(json.dumps(index), encoding="utf-8")
    done = resume()
    failed = set()
    if ERRORS.exists():
        failed = {json.loads(l)["hash"] for l in ERRORS.read_text(encoding="utf-8").splitlines()}
    todo = [h for h in urls if h not in done and h not in failed]
    if limit:
        todo = todo[:limit]
    print(f"{len(index)} pictures, {len(urls)} unique images, {len(done)} done, {len(todo)} to embed", file=sys.stderr)

    start = time.time()
    counter = [0]
    with open(VECTORS, "ab") as vec_f, open(HASHES, "a", encoding="utf-8") as hash_f, \
            open(ERRORS, "a", encoding="utf-8") as err_f:
        def work(h):
            vec, err = embed(urls[h])
            with lock:
                if vec is not None and vec.shape == (DIM,):
                    vec_f.write(vec.tobytes())
                    hash_f.write(h + "\n")
                    vec_f.flush()
                    hash_f.flush()
                else:
                    err_f.write(json.dumps({"hash": h, "error": err or f"bad shape {None if vec is None else vec.shape}"}) + "\n")
                    err_f.flush()
                counter[0] += 1
                if counter[0] % 500 == 0:
                    print(f"{counter[0]}/{len(todo)} {time.time() - start:.0f}s", file=sys.stderr)

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(work, todo))
    print(f"done in {time.time() - start:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    args = sys.argv[1:]
    limit = 0
    if "--limit" in args:
        i = args.index("--limit")
        limit = int(args[i + 1])
        del args[i:i + 2]
    main(int(args[0]) if args else 8, limit)
