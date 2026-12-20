"""Per-signal top-N neighbours from the embeddings -> data/neighbours.json.

Signals:
  topic_emb    : cosine of the title+abstract+keywords embeddings   (data/emb/topic.npy)
  fulltext_emb : mean of the 3 best passage matches between two expositions
                 (each of A's 3 best-matching 400-word chunks with its best chunk in B)
                 (data/emb/fulltext.npy); each neighbour also carries the two
                 chunk numbers, i.e. the passages that explain the match
  + the four baseline signals copied from data/neighbours_baseline.json
    (keywords, topic, fulltext, form; topic/fulltext there are TF-IDF)

The candidate filter (decision D2) is the one stored by baselines.py. If the
full-text embeddings are not there yet, that signal is skipped.

Output format, per exposition id and signal: [[neighbour_id, score], ...]
and for fulltext_emb: [[neighbour_id, score, query_chunk, neighbour_chunk], ...]
where a chunk is identified by its line number in data/emb/fulltext_chunks.jsonl.

Usage: .venv/bin/python scripts/neighbours.py [--top 50]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--emb", default="data/emb")
ap.add_argument("--baseline", default="data/neighbours_baseline.json")
ap.add_argument("--out", default="data/neighbours.json")
ap.add_argument("--top", type=int, default=50)
ap.add_argument("--block", type=int, default=256, help="rows per block (memory vs. speed)")
ap.add_argument("--fulltext-agg", type=int, default=3,
                help="full-text score = mean of the best match of the K best-matching query passages "
                     "(1 = single best pair, which rewards one shared bio paragraph)")
args = ap.parse_args()
emb, t0 = Path(args.emb), time.time()

base = json.load(open(args.baseline))
ids = json.load(open(emb / "topic_ids.json"))
pos = {e: i for i, e in enumerate(ids)}
n = len(ids)
eligible = np.zeros(n, bool)
eligible[[pos[e] for e in base["eligible"]]] = True


def top_k(S, k):
    """Indices and values of the k largest entries per row, sorted descending."""
    k = min(k, S.shape[1] - 1)
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    val = np.take_along_axis(S, idx, 1)
    order = np.argsort(-val, axis=1, kind="stable")
    return np.take_along_axis(idx, order, 1), np.take_along_axis(val, order, 1)


signals = {}

# --- topic_emb ------------------------------------------------------------------
E = np.load(emb / "topic.npy").astype(np.float32)
assert len(E) == n
res = []
for s in range(0, n, args.block):
    S = E[s:s + args.block] @ E.T
    S[:, ~eligible] = -1
    S[np.arange(len(S)), np.arange(s, s + len(S))] = -1  # not itself
    idx, val = top_k(S, args.top)
    res += [[[ids[j], round(float(v), 4)] for j, v in zip(ri, rv) if v > -1] for ri, rv in zip(idx, val)]
signals["topic_emb"] = res
print(f"topic_emb done ({time.time() - t0:.0f}s)")

# --- fulltext_emb: max over chunk pairs ------------------------------------------
if (emb / "fulltext.npy").exists():
    C = np.load(emb / "fulltext.npy").astype(np.float32)
    owner = np.array([pos[json.loads(l)["expo"]] for l in open(emb / "fulltext_chunks.jsonl")])
    assert len(C) == len(owner)
    order = np.argsort(owner, kind="stable")  # chunks are already grouped, but be safe
    C, owner, chunk_no = C[order], owner[order], order
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])  # first chunk of each exposition
    expo_of_group = owner[starts]
    cand = eligible[expo_of_group]
    res = [[] for _ in range(n)]
    # block over *expositions* so each query's chunks stay together
    for gs in range(0, len(starts), args.block // 4 or 1):
        ge = min(gs + (args.block // 4 or 1), len(starts))
        r0, r1 = starts[gs], (starts[ge] if ge < len(starts) else len(C))
        S = C[r0:r1] @ C.T  # query chunks x all chunks
        best = np.maximum.reduceat(S, starts, axis=1)  # query chunk x exposition: best chunk score
        arg = np.empty_like(best, dtype=np.int64)  # which neighbour chunk gave it
        for g, (a, b) in enumerate(zip(starts, np.r_[starts[1:], len(C)])):
            arg[:, g] = a + S[:, a:b].argmax(1)
        local = owner[r0:r1]
        for q in range(gs, ge):
            qi = expo_of_group[q]
            rows = np.flatnonzero(local == qi)
            B = best[rows]
            k_agg = min(args.fulltext_agg, len(rows))
            score = -np.sort(-B, axis=0)[:k_agg].mean(0)  # mean of the K best passage matches
            qbest = rows[B.argmax(0)]  # which query chunk
            score[~cand] = -1
            score[expo_of_group == qi] = -1
            k = min(args.top, len(score) - 1)
            top = np.argpartition(-score, k)[:k]
            top = top[np.argsort(-score[top], kind="stable")]
            res[qi] = [[ids[expo_of_group[g]], round(float(score[g]), 4),
                        int(chunk_no[r0 + qbest[g]]), int(chunk_no[arg[qbest[g], g]])]
                       for g in top if score[g] > -1]
        print(f"  fulltext_emb {ge}/{len(starts)} expositions ({time.time() - t0:.0f}s)", flush=True)
    signals["fulltext_emb"] = res
    print(f"fulltext_emb done ({time.time() - t0:.0f}s)")
else:
    print("fulltext_emb skipped: data/emb/fulltext.npy not there yet")

# --- merge with the baselines -------------------------------------------------------
names = list(signals) + base["signals"]
out = {
    "signals": names,
    "top": args.top,
    "eligible": base["eligible"],
    "neighbours": {str(e): {**{s: signals[s][i] for s in signals}, **base["neighbours"][str(e)]}
                   for i, e in enumerate(ids)},
}
json.dump(out, open(args.out, "w"), separators=(",", ":"))
print(f"wrote {args.out} with signals {names} in {time.time() - t0:.0f}s")
