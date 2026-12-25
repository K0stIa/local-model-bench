"""Live gbrain query A/B on the 48 gbrain benchmark queries, reranker on vs off.

Runs the installed CLI once per query in two passes:
  on   the live configuration, reranker as configured;
  off  the same queries with the reranker disabled.
The off pass must not change the live configuration. Point it at a copy of the database
whose only change is search.reranker.enabled=false, through GBRAIN_DATABASE_URL in the
environment of this process. The off pass refuses to record rows that carry a rerank score.
Writes one file per pass with ids, ranks and timings only, never result text.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time

QUERIES = Path(__file__).resolve().parents[1] / "data/gbrain/queries.tsv"
LIMIT = 50


def rank_of(pages, target):
    order = list(dict.fromkeys(pages))
    return order.index(target) + 1 if target in order else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--reranker", choices=("on", "off"), required=True)
    args = ap.parse_args()
    with QUERIES.open() as f:
        queries = list(csv.DictReader(f, delimiter="\t"))
    records = []
    for qi, q in enumerate(queries):
        target = int(q["page"])
        start = time.perf_counter()
        proc = subprocess.run(["gbrain", "query", q["query"], "--json", "--timings", "--limit", str(LIMIT),
                               "--detail", "high"], capture_output=True, text=True, timeout=300)
        wall = time.perf_counter() - start
        if proc.returncode != 0:
            raise RuntimeError(f"gbrain query failed on query {qi}: {proc.stderr[-500:]}")
        data = json.loads(proc.stdout)
        rows = data["results"]
        reranked_rows = sum(r.get("rerank_score") is not None for r in rows)
        if args.reranker == "off" and reranked_rows:
            raise RuntimeError(f"query {qi}: reranker still active in the off pass")
        if args.reranker == "on" and not reranked_rows:
            raise RuntimeError(f"query {qi}: reranker did not score any row in the on pass")
        pages = list(dict.fromkeys(r["page_id"] for r in rows))
        t = data.get("timings_ms", {})
        rec = {"i": qi, "page": target, "lang": q["lang"], "rows": len(rows), "reranked_rows": reranked_rows,
               "wall_s": round(wall, 3), "total_ms": t.get("total"),
               "rerank_ms": t.get("stages", {}).get("rerank"),
               "rerank_calls": data.get("cost", {}).get("rerank", {}).get("calls"),
               "rerank_tokens": data.get("cost", {}).get("rerank", {}).get("input_tokens"),
               "rank": rank_of(pages, target), "top10": pages[:10]}
        records.append(rec)
        print(qi, q["lang"], args.reranker, "rank", rec["rank"],
              f"rerank {rec['rerank_ms']} ms total {rec['total_ms']} ms rows {len(rows)}", flush=True)
    with args.output.open("x") as f:
        json.dump({"limit": LIMIT, "reranker": args.reranker, "queries": records}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
