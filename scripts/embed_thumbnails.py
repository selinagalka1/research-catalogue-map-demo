"""Embed the exposition thumbnails with qwen3-vl-embedding-8b (DHinfra), no image stored locally.

Reads  data/thumbnails.jsonl             (fetch_thumbnails.py, may still be growing)
Writes data/thumb_embeddings.f16         raw float16 matrix, 4096 values per row
       data/thumb_embeddings_ids.txt     exposition id of each row, same order
       data/thumb_embeddings_errors.jsonl

The server fetches the image URL itself (the 2x card image, about 200 px wide).
Interrupted runs resume; re-run to pick up thumbnails fetched since.

Usage:
    DHINFRA_API_KEY=... python scripts/embed_thumbnails.py [workers]
"""
import json
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from embed_pictures import DIM, embed

SITE = "https://www.researchcatalogue.net"
SRC = Path("data/thumbnails.jsonl")
VECTORS = Path("data/thumb_embeddings.f16")
IDS = Path("data/thumb_embeddings_ids.txt")
ERRORS = Path("data/thumb_embeddings_errors.jsonl")
lock = threading.Lock()


def resume():
    """Done ids; drops a trailing partial row left by an interrupted run."""
    ids = IDS.read_text(encoding="utf-8").split() if IDS.exists() else []
    rows = VECTORS.stat().st_size // (DIM * 2) if VECTORS.exists() else 0
    ids = ids[:rows]
    if VECTORS.exists():
        with open(VECTORS, "r+b") as f:
            f.truncate(len(ids) * DIM * 2)
    IDS.write_text("".join(i + "\n" for i in ids), encoding="utf-8")
    return set(ids)


def main(workers):
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").split("\n") if l]
    urls = {r["id"]: urllib.parse.urljoin(SITE, r.get("thumb_2x") or r["thumb"]) for r in rows if r.get("thumb")}
    done = resume()
    failed = {json.loads(l)["id"] for l in ERRORS.read_text(encoding="utf-8").split("\n") if l} if ERRORS.exists() else set()
    todo = [i for i in urls if i not in done and i not in failed]
    print(f"{len(urls)} thumbnails, {len(done)} done, {len(todo)} to embed", file=sys.stderr)

    start, count = time.time(), [0]
    with open(VECTORS, "ab") as vec_f, open(IDS, "a", encoding="utf-8") as ids_f, \
            open(ERRORS, "a", encoding="utf-8") as err_f:
        def work(i):
            vec, err = embed(urls[i])
            with lock:
                if vec is not None and vec.shape == (DIM,):
                    vec_f.write(vec.tobytes())
                    ids_f.write(i + "\n")
                    vec_f.flush()
                    ids_f.flush()
                else:
                    err_f.write(json.dumps({"id": i, "error": err or "bad shape"}) + "\n")
                    err_f.flush()
                count[0] += 1
                if count[0] % 250 == 0:
                    print(f"{count[0]}/{len(todo)} {time.time() - start:.0f}s", file=sys.stderr)

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(work, todo))
    print(f"done in {time.time() - start:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
