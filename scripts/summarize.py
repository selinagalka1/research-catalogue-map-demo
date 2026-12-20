"""One-line summary + vocabulary keywords per exposition, from its WHOLE text (D8, D9).

For each exposition the LLM reads the full page text (not the abstract) and returns
  summary  : 1-2 sentences, at most 40 words, on what the exposition does and from
             which perspective or approach
  keywords : 3-8 terms chosen ONLY from the shared vocabulary (data/vocab.json)
Terms that are not in the vocabulary are dropped and counted, never kept.

Everything this writes is AI-generated and must be shown as such.

Resumable: results are appended to data/summaries.jsonl, and ids already there are
skipped. Needs DHINFRA_API_KEY and DHINFRA_BASE_URL (see .env).

Usage: .venv/bin/python scripts/summarize.py [--status published] [--limit N] [--workers 4]
"""
import argparse
import html
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--status", default="published", help="published | all")
ap.add_argument("--min-words", type=int, default=200)
ap.add_argument("--limit", type=int, default=0, help="only the first N (for a test)")
ap.add_argument("--model", default="deepseek-v4.1-flash")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--out", default="data/summaries.jsonl")
args = ap.parse_args()

for line in open(".env"):
    if "=" in line and not line.startswith("#"):
        k, v = line.strip().split("=", 1)
        os.environ.setdefault(k, v)
URL = os.environ["DHINFRA_BASE_URL"].rstrip("/") + "/chat/completions"
KEY = os.environ["DHINFRA_API_KEY"]

vocab_data = json.load(open("data/vocab.json"))["vocab"]
VOCAB = sorted(v["term"] for v in vocab_data)
VOCAB_SET = set(VOCAB)
# Variants map back to their term, so "soundart" from the model still counts as "sound art".
VARIANT = {x: v["term"] for v in vocab_data for x in v["variants"]}

# The vocabulary comes first and is identical in every request, so the server can cache it.
PROMPT_HEAD = f"""You describe artistic research expositions from the Research Catalogue.

VOCABULARY (choose keywords ONLY from this list, spelled exactly as here):
{"; ".join(VOCAB)}

Read the full text of the exposition below and answer with JSON only, no other text:
{{"summary": "<1-2 sentences, at most 40 words, plain English: what this exposition does and from which perspective or approach>",
 "keywords": ["<3 to 8 terms from the VOCABULARY that best describe it>"]}}
Use only the text. Do not use outside knowledge about the author. If the text is too thin to say, write "summary": "Too little text to summarise." and "keywords": [].
"""

rows = [json.loads(l) for l in open("data/expositions.jsonl", encoding="utf-8")]
todo = [r for r in rows if (args.status == "all" or r["status"] == args.status)
        and len(r["text"].split()) >= args.min_words]
done = set()
if Path(args.out).exists():
    done = {json.loads(l)["id"] for l in open(args.out, encoding="utf-8")}
todo = [r for r in todo if r["id"] not in done]
if args.limit:
    todo = todo[: args.limit]
print(f"{len(todo)} expositions to summarise ({len(done)} already done), model {args.model}", flush=True)

lock = threading.Lock()


def parse(content):
    m = re.search(r"\{.*\}", content, re.S)
    d = json.loads(m.group(0))
    kws, dropped = [], []
    for k in d.get("keywords", []):
        k = str(k).strip().lower()
        k = VARIANT.get(k, k)
        (kws if k in VOCAB_SET and k not in kws else dropped).append(k)
    return str(d.get("summary", "")).strip(), kws[:8], dropped


def run(r):
    text = r["text"]
    for attempt in range(5):
        body = {"model": args.model, "temperature": 0, "max_tokens": 4000,
                "messages": [{"role": "user", "content": f"{PROMPT_HEAD}\nTITLE: {html.unescape(r['title'])}\n\nTEXT:\n{text}"}]}
        t0 = time.time()
        try:
            req = urllib.request.Request(URL, json.dumps(body).encode(),
                                         {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=600))
            summary, kws, dropped = parse(d["choices"][0]["message"]["content"])
            u = d.get("usage", {})
            out = {"id": r["id"], "summary": summary, "keywords": kws, "dropped_terms": dropped,
                   "model": args.model, "words_read": len(text.split()), "seconds": round(time.time() - t0, 1),
                   "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")}
            with lock, open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            return out
        except urllib.error.HTTPError as e:
            if e.code in (400, 413) or (e.code >= 500 and attempt >= 2):
                text = " ".join(text.split()[: max(200, len(text.split()) // 2)])  # too long? halve it
            print(f"  {r['id']}: HTTP {e.code}, retry ({len(text.split())} words)", flush=True)
        except (urllib.error.URLError, TimeoutError, ValueError, AttributeError, KeyError) as e:
            print(f"  {r['id']}: {type(e).__name__} {e}, retry", flush=True)
        time.sleep(5 * 2 ** attempt)
    print(f"  {r['id']}: gave up; rerun to retry", flush=True)
    return None


t0, n, failed = time.time(), 0, 0
with ThreadPoolExecutor(args.workers) as pool:
    for f in as_completed([pool.submit(run, r) for r in todo]):
        n += 1
        failed += f.result() is None
        if n % 25 == 0 or n == len(todo):
            el = time.time() - t0
            print(f"  {n}/{len(todo)} done ({failed} failed), {el / 60:.1f} min, ETA {el / n * (len(todo) - n) / 60:.0f} min", flush=True)
print(f"finished in {(time.time() - t0) / 60:.1f} min; {failed} failed (rerun to retry)")
