"""AI summaries and AI keywords for the map page -> app/map/summary-data.js.

Reads data/summaries.jsonl (summarize.py) and the map's point order (app/map/map-data.js),
and writes, per map index, the AI summary and the AI vocabulary keywords. The page shows
them labelled as AI-generated, next to (never instead of) the author's own abstract and
keywords.

Usage: .venv/bin/python scripts/export_summaries.py
"""
import json
from pathlib import Path

m = json.loads(Path("app/map/map-data.js").read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";"))
pos = {p[0]: i for i, p in enumerate(m["points"])}
summ, kws, model = {}, {}, ""
for line in open("data/summaries.jsonl", encoding="utf-8"):
    x = json.loads(line)
    i = pos.get(x["id"])
    if i is None or not x["summary"] or x["summary"].startswith("Too little text"):
        continue
    summ[str(i)] = x["summary"]
    kws[str(i)] = x["keywords"]
    model = x.get("model", model)

payload = json.dumps({"model": model, "summary": summ, "ai_keywords": kws}, ensure_ascii=False, separators=(",", ":"))
out = Path("app/map/summary-data.js")
out.write_text(f"window.SUMMARY_DATA = {payload};\n", encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB): {len(summ)} summaries for {len(pos)} map expositions")
