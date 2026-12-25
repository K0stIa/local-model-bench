"""Live gbrain query sanity check on the 48 gbrain benchmark queries.

Runs the installed CLI once per query with the reranker as configured, and rebuilds the
pre-rerank order of the returned rows from reranker_delta (original index = position + delta).
Stores only ids, ranks and timings, never result text.
"""
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

QUERIES = Path(__file__).resolve().parents[1] / "data/gbrain/queries.tsv"
LIMIT = 50


def rank_of(pages, target):
    order = list(dict.fromkeys(pages))
    return order.index(target) + 1 if target in order else None


def main():
    output = Path(sys.argv[1])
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
        after = [r["page_id"] for r in rows]
        deltas = [r.get("reranker_delta") for r in rows]
        reranked = all(d is not None for d in deltas) and any(r.get("rerank_score") is not None for r in rows)
        before = None
        if reranked:
            pre = [None] * len(rows)
            ok = True
            for pos, d in enumerate(deltas):
                j = pos + d
                if 0 <= j < len(rows) and pre[j] is None:
                    pre[j] = rows[pos]["page_id"]
                else:
                    ok = False
            before = pre if ok and None not in pre else None
        t = data.get("timings_ms", {})
        stages = t.get("stages", {})
        rec = {"i": qi, "page": target, "lang": q["lang"], "rows": len(rows), "reranked": reranked,
               "reconstructed": before is not None, "wall_s": wall, "total_ms": t.get("total"),
               "rerank_ms": stages.get("rerank"), "embed_ms": stages.get("embed"),
               "rerank_calls": data.get("cost", {}).get("rerank", {}).get("calls"),
               "rerank_tokens": data.get("cost", {}).get("rerank", {}).get("input_tokens"),
               "rank_after": rank_of(after, target),
               "rank_before": rank_of(before, target) if before is not None else None,
               "after": list(dict.fromkeys(after))[:10]}
        records.append(rec)
        print(qi, q["lang"], "before", rec["rank_before"], "after", rec["rank_after"],
              f"rerank {rec['rerank_ms']} ms total {rec['total_ms']} ms rows {len(rows)}", flush=True)
    with output.open("x") as f:
        json.dump({"limit": LIMIT, "queries": records}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()

