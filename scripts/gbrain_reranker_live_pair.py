"""Join the reranker-off and reranker-on passes of gbrain_reranker_live.py into live.json."""
import argparse
import json
from pathlib import Path


def pair(off, on):
    if off["reranker"] != "off" or on["reranker"] != "on":
        raise ValueError("expected an off pass and an on pass")
    if [q["i"] for q in off["queries"]] != [q["i"] for q in on["queries"]]:
        raise ValueError("passes cover different queries")
    out = []
    for b, a in zip(off["queries"], on["queries"]):
        if (b["page"], b["lang"]) != (a["page"], a["lang"]):
            raise ValueError(f"query {b['i']} differs between passes")
        out.append({"i": a["i"], "page": a["page"], "lang": a["lang"],
                    "rank_before": b["rank"], "rank_after": a["rank"],
                    "rows_before": b["rows"], "rows_after": a["rows"],
                    "before_total_ms": b["total_ms"], "after_total_ms": a["total_ms"],
                    "after_rerank_ms": a["rerank_ms"], "after_wall_s": a["wall_s"],
                    "rerank_calls": a["rerank_calls"], "rerank_tokens": a["rerank_tokens"],
                    "before_top10": b["top10"], "after_top10": a["top10"]})
    return {"limit": on["limit"],
            "note": "before = gbrain query with the reranker off; after = gbrain query with the reranker as configured",
            "queries": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("off", type=Path)
    ap.add_argument("on", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    result = pair(json.loads(args.off.read_text()), json.loads(args.on.read_text()))
    with args.output.open("x") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
