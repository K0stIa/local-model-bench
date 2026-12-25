"""Recompute the gbrain reranker A/B tables from stored per-query ranks and timings."""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "data/gbrain/queries.tsv"


def ndcg(rank):
    return 1 / math.log2(rank + 1) if rank is not None and rank <= 10 else 0.0


def metrics(ranks):
    n = len(ranks)
    hit = lambda r, k: r is not None and r <= k
    return {
        "ndcg10": 100 * sum(ndcg(r) for r in ranks) / n,
        "recall1": 100 * sum(hit(r, 1) for r in ranks) / n,
        "recall5": 100 * sum(hit(r, 5) for r in ranks) / n,
        "recall10": 100 * sum(hit(r, 10) for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r is not None) / n,
    }


def latency(values):
    v = np.asarray(values, dtype=float)
    return {"median": float(np.median(v)), "mean": float(v.mean()), "p95": float(np.percentile(v, 95))}


def paired(before, after, seed=42):
    big = lambda r: math.inf if r is None else r
    delta = np.array([ndcg(a) - ndcg(b) for a, b in zip(after, before)])
    idx = np.random.default_rng(seed).integers(len(delta), size=(10000, len(delta)))
    lo, hi = np.percentile(100 * delta[idx].mean(axis=1), [2.5, 97.5])
    return {
        "ndcg_delta": 100 * float(delta.mean()),
        "ci95": [float(lo), float(hi)],
        "improved": sum(big(a) < big(b) for a, b in zip(after, before)),
        "unchanged": sum(big(a) == big(b) for a, b in zip(after, before)),
        "degraded": sum(big(a) > big(b) for a, b in zip(after, before)),
    }


def summary(directory):
    with QUERIES.open() as f:
        queries = list(csv.DictReader(f, delimiter="\t"))
    direct = json.loads((directory / "direct.json").read_text())
    live = json.loads((directory / "live.json").read_text())
    langs = [q["lang"] for q in queries]
    kinds = [q["kind"] for q in queries]
    if [q["lang"] for q in direct["queries"]] != langs or [q["lang"] for q in live["queries"]] != langs:
        raise ValueError("query order differs from queries.tsv")
    out = {"direct": {}, "live": {}, "slices": {}}
    arms = {"vector": [q["rank_vector"] for q in direct["queries"]]}
    for arm in direct["arms"]:
        arms[arm] = [q["arms"][arm]["rank"] for q in direct["queries"]]
    live_arms = {"before": [q["rank_before"] for q in live["queries"]],
                 "after": [q["rank_after"] for q in live["queries"]]}
    groups = {"all": list(range(len(langs))),
              "en": [i for i, l in enumerate(langs) if l == "en"],
              "uk": [i for i, l in enumerate(langs) if l == "uk"],
              "code": [i for i, k in enumerate(kinds) if k == "code"]}
    for group, sel in groups.items():
        out["slices"][group] = {
            **{f"direct/{k}": metrics([v[i] for i in sel]) for k, v in arms.items()},
            **{f"live/{k}": metrics([v[i] for i in sel]) for k, v in live_arms.items()},
        }
    for arm in direct["arms"]:
        out["direct"][arm] = {
            "vs_vector": paired(arms["vector"], arms[arm]),
            "target_in_pool": sum(q["arms"][arm]["target_in_pool"] for q in direct["queries"]),
            "rerank_s": latency([q["arms"][arm]["rerank_s"] for q in direct["queries"]]),
        }
    out["direct"]["embed_s"] = latency([q["embed_s"] + q["score_s"] for q in direct["queries"]])
    out["live"]["after_vs_before"] = paired(live_arms["before"], live_arms["after"])
    for lang in ("en", "uk"):
        sel = groups[lang]
        out["live"][f"after_vs_before_{lang}"] = paired([live_arms["before"][i] for i in sel],
                                                     [live_arms["after"][i] for i in sel])
    out["live"]["latency_ms"] = {
        "before_total": latency([q["before_total_ms"] for q in live["queries"]]),
        "after_total": latency([q["after_total_ms"] for q in live["queries"]]),
        "after_rerank_stage": latency([q["after_rerank_ms"] for q in live["queries"]]),
        "after_wall_s": latency([q["after_wall_s"] for q in live["queries"]]),
    }
    for lang in ("en", "uk"):
        out["live"]["latency_ms"][f"after_rerank_stage_{lang}"] = latency(
            [q["after_rerank_ms"] for q in live["queries"] if q["lang"] == lang])
    out["live"]["rerank_tokens_median"] = float(np.median([q["rerank_tokens"] for q in live["queries"]]))
    out["per_query"] = [
        {"i": i, "lang": langs[i], "kind": kinds[i], "page": int(queries[i]["page"]),
         "direct_vector": arms["vector"][i],
         **{f"direct_{a}": arms[a][i] for a in direct["arms"]},
         "live_before": live_arms["before"][i], "live_after": live_arms["after"][i]}
        for i in range(len(langs))]
    return out


def show(out):
    print("slice system nDCG@10 R@1 R@5 R@10 MRR")
    for group, rows in out["slices"].items():
        for name, m in rows.items():
            print(group, name, *(f"{m[k]:.2f}" if k != "mrr" else f"{m[k]:.3f}"
                                 for k in ("ndcg10", "recall1", "recall5", "recall10", "mrr")))
    print("direct arm vs vector: nDCG delta [95% CI] improved unchanged degraded, target in pool, rerank s median/mean/p95")
    for arm, r in out["direct"].items():
        if arm == "embed_s":
            continue
        p = r["vs_vector"]
        print(arm, f"{p['ndcg_delta']:+.2f}", np.round(p["ci95"], 2), p["improved"], p["unchanged"],
              p["degraded"], r["target_in_pool"], *(f"{r['rerank_s'][k]:.2f}" for k in ("median", "mean", "p95")))
    print("live after vs before:")
    for key in ("after_vs_before", "after_vs_before_en", "after_vs_before_uk"):
        p = out["live"][key]
        print(key, f"{p['ndcg_delta']:+.2f}", np.round(p["ci95"], 2), p["improved"], p["unchanged"], p["degraded"])
    for key, v in out["live"]["latency_ms"].items():
        print(key, *(f"{v[k]:.2f}" for k in ("median", "mean", "p95")))
    arms = [k for k in out["direct"] if k != "embed_s"]
    print("i lang kind page vec", *arms, "live_before live_after")
    for r in out["per_query"]:
        print(r["i"], r["lang"], r["kind"], r["page"], r["direct_vector"],
              *(r[f"direct_{a}"] for a in arms),
              r["live_before"], r["live_after"])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--json"]
    directory = Path(args[0]) if args else ROOT / "results/gbrain-reranker-20261225"
    result = summary(directory)
    if "--json" in sys.argv:
        json.dump(result, sys.stdout, indent=1)
        print()
    else:
        show(result)
