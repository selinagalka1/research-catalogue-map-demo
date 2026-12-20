"""Embeddings on DHinfra.

  topic    : one vector per exposition from title + abstract + keywords
             -> data/emb/topic.npy (float16, unit length) + topic_ids.json
  fulltext : the page text in chunks of ~400 words (max 5,000 words per exposition)
             -> data/emb/fulltext.npy + fulltext_chunks.jsonl ({expo, i, text}),
                the chunk texts are kept as evidence for "why is this similar"

Resumable: finished batches are saved as shards in data/emb/<signal>_shards/ and
skipped on the next run. Needs DHINFRA_API_KEY and DHINFRA_BASE_URL (see .env).

Usage: .venv/bin/python scripts/embed.py topic|fulltext [--model qwen3-embedding-8b] [--workers 4]
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

CHUNK_WORDS, MAX_WORDS, MIN_WORDS = 400, 5000, 50
MAX_CHARS = 12_000  # keep inputs well under the model's 8k-token context

ap = argparse.ArgumentParser()
ap.add_argument("signal", choices=["topic", "fulltext"])
ap.add_argument("--data", default="data/expositions.jsonl")
ap.add_argument("--out", default="data/emb")
ap.add_argument("--model", default="qwen3-embedding-8b")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--workers", type=int, default=4)
args = ap.parse_args()


def load_env(path=".env"):
    if Path(path).exists():
        for line in open(path):
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v)


load_env()
URL = os.environ["DHINFRA_BASE_URL"].rstrip("/") + "/embeddings"
KEY = os.environ["DHINFRA_API_KEY"]

rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
out = Path(args.out)
shards = out / f"{args.signal}_shards"
shards.mkdir(parents=True, exist_ok=True)

# --- build the inputs ----------------------------------------------------------
if args.signal == "topic":
    meta = [{"expo": r["id"]} for r in rows]
    texts = [f'{r["title"]}. {" ".join(r["abstract"].split())} Keywords: {", ".join(r["keywords"])}' for r in rows]
else:
    meta, texts = [], []
    for r in rows:
        words = r["text"].split()[:MAX_WORDS]
        if len(words) < MIN_WORDS:
            continue
        for i in range(0, len(words), CHUNK_WORDS):
            chunk = words[i:i + CHUNK_WORDS]
            if len(chunk) < MIN_WORDS and i > 0:  # fold a short tail into nothing
                continue
            meta.append({"expo": r["id"], "i": i // CHUNK_WORDS, "text": " ".join(chunk)})
            texts.append(f'{r["title"]}: {" ".join(chunk)}')
texts = [t[:MAX_CHARS] for t in texts]
batches = [(b, texts[s:s + args.batch]) for b, s in enumerate(range(0, len(texts), args.batch))]
todo = [(b, t) for b, t in batches if not (shards / f"{b:06d}.npy").exists()]
print(f"{args.signal}: {len(texts)} inputs, {len(batches)} batches, {len(todo)} to do, model {args.model}")


def post(inputs):
    req = urllib.request.Request(URL, json.dumps({"model": args.model, "input": inputs}).encode(),
                                 {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=120))
    return [x["embedding"] for x in sorted(d["data"], key=lambda x: x["index"])], d.get("usage", {}).get("prompt_tokens", 0)


def embed_one_by_one(batch_no, inputs):
    """Fallback for a batch the server keeps rejecting: some inputs are too long *in tokens*
    (e.g. exposition 3729293, whose text has long runs of Ethiopic numerals: 400 words, but
    far over the 8,192-token limit). Send each input alone and halve it until it is accepted."""
    vecs, tokens = [], 0
    for t in inputs:
        while True:
            try:
                v, n = post([t])
                vecs += v; tokens += n
                break
            except urllib.error.HTTPError:
                if len(t) < 200:
                    raise
                t = t[: len(t) // 2]
                print(f"  batch {batch_no}: an input was rejected, retrying it shortened to {len(t)} characters", flush=True)
    E = np.array(vecs, dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.save(shards / f"{batch_no:06d}.npy", E.astype(np.float16))
    return tokens


def embed(batch_no, inputs):
    body = json.dumps({"model": args.model, "input": inputs}).encode()
    for attempt in range(6):
        if attempt >= 2:  # rejected twice while the cluster answers: likely a too-long input
            try:
                return embed_one_by_one(batch_no, inputs)
            except (urllib.error.URLError, TimeoutError) as e:
                print(f"  batch {batch_no} one-by-one failed ({e})", flush=True)
        try:
            req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=120))
            E = np.array([x["embedding"] for x in sorted(d["data"], key=lambda x: x["index"])], dtype=np.float32)
            E /= np.linalg.norm(E, axis=1, keepdims=True)
            np.save(shards / f"{batch_no:06d}.npy", E.astype(np.float16))
            return d.get("usage", {}).get("prompt_tokens", 0)
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
            wait = 2 ** attempt * 5
            print(f"  batch {batch_no} failed ({e}), retry in {wait}s", flush=True)
            time.sleep(wait)
    print(f"  batch {batch_no} gave up after 6 attempts; rerun the script to retry it", flush=True)
    return None  # do not raise: the other batches keep going and progress stays visible


t0, tokens, done, failed = time.time(), 0, 0, 0
with ThreadPoolExecutor(args.workers) as pool:
    futs = [pool.submit(embed, b, t) for b, t in todo]
    for f in as_completed(futs):
        r = f.result()
        failed += r is None
        tokens += r or 0
        done += 1
        if done % 20 == 0 or done == len(todo):
            el = time.time() - t0
            print(f"  {done}/{len(todo)} batches ({failed} failed), {tokens:,} tokens, {el:.0f}s, "
                  f"ETA {el / done * (len(todo) - done) / 60:.1f} min", flush=True)
if failed:
    raise SystemExit(f"{failed} batches failed; rerun `embed.py {args.signal}` to retry them (finished ones are kept)")

# --- assemble --------------------------------------------------------------------
E = np.concatenate([np.load(shards / f"{b:06d}.npy") for b, _ in batches])
assert len(E) == len(meta), (len(E), len(meta))
np.save(out / f"{args.signal}.npy", E)
if args.signal == "topic":
    json.dump([m["expo"] for m in meta], open(out / "topic_ids.json", "w"))
else:
    with open(out / "fulltext_chunks.jsonl", "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
print(f"wrote {out}/{args.signal}.npy {E.shape} in {time.time() - t0:.0f}s, {tokens:,} tokens this run")
