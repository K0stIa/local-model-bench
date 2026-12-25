"""Recompute retrieval and resource tables from public ranks and timings."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from bench.stats import holm, mcnemar, wilson_interval
from scripts.gbrain_embeddings import QUERIES, digest, metrics


def interval(values, indices):
    return np.percentile(values[indices].mean(axis=1), [2.5, 97.5])


def summary(directory):
    with QUERIES.open() as f:
        queries = list(csv.DictReader(f, delimiter="\t"))
    size = len(queries)
    indices = np.random.default_rng(42).integers(size, size=(10000, size))
    ids = ("q06", "gemma2", "gemma")
    runs = [json.loads((directory / f"{name}.json").read_text()) for name in ids]
    if len({(r["snapshot"], r["server"], r["chunks"], r["pages"]) for r in runs}) != 1:
        raise ValueError("inconsistent corpus or binary")
    base = metrics(runs[0]["ranks"]["raw/1024/vector"])
    pairs = []
    print("model prefix width storage nDCG@10 Recall@5 EN UK code (percent, slices show nDCG)")
    for name, run in zip(ids, runs):
        if name != run["model"] or run["questions"] != digest(QUERIES):
            raise ValueError("model or queries changed")
        batches = run["batches"]
        if sum(b["inputs"] for b in batches) != run["chunks"]:
            raise ValueError("missing documents")
        seconds = sum(b["seconds"] for b in batches)
        tokens = sum(b["tokens"] for b in batches)
        print(name, "documents", tokens, round(seconds, 2), round(tokens/seconds),
              "tok/s, max batch seconds", round(max(b["seconds"] for b in batches), 2))
        for key, rank in run["ranks"].items():
            if len(rank) != size or min(rank) < 1 or max(rank) > run["pages"]:
                raise ValueError("invalid ranks")
            n, r = metrics(rank)
            slices = [n[[q[field] == value for q in queries]] for field, value in
                      [("lang", "en"), ("lang", "uk"), ("kind", "code")]]
            print(name, *key.split("/"), *(f"{v.mean()*100:.2f}" for v in [n, r, *slices]))
            if key.endswith("/vector") and key.split("/")[1] == ("1024" if name == "q06" else "768"):
                print("  95% intervals", np.round(100*interval(n, indices), 2),
                      np.round(100*np.array(wilson_interval(int(r.sum()), size)), 2))
                if (name, key) != ("q06", "raw/1024/vector"):
                    wins, losses = int(sum(r > base[1])), int(sum(r < base[1]))
                    pairs.append((name, key, interval(n - base[0], indices)*100,
                                  wins, losses, mcnemar(wins, losses)))
    print("vs raw Qwen, paired nDCG delta 95% interval in points, R@5 wins losses p Holm")
    for pair, adjusted in zip(pairs, holm(p[-1] for p in pairs)):
        model, key, ci, w, l, p = pair
        print(model, key, np.round(ci, 2), w, l, round(p, 4), round(adjusted, 4))
    best = metrics(runs[1]["ranks"]["task/768/vector"])
    print("Gemma 2 task minus comparator, paired nDCG delta interval and R@5 wins/losses")
    for run, key in zip(runs, ("instruct/1024/vector", "raw/768/vector", "task/768/vector")):
        n, r = metrics(run["ranks"][key])
        print(run["model"], key, np.round(100 * interval(best[0] - n, indices), 2),
              int(sum(best[1] > r)), int(sum(best[1] < r)))
    print("model ctx tokens p50, min, max ms, tok/s, peak RSS/GTT/VRAM MiB, GPU time fraction")
    for name, quality in zip(ids, runs):
        profiles = sorted(directory.glob(f"{name}-ctx*.json"))
        if not profiles:
            raise ValueError(f"missing profiles for {name}")
        for path in profiles:
            profile = json.loads(path.read_text())
            if any(quality[k] != profile[k] for k in ("model", "gguf", "server")):
                raise ValueError(f"inconsistent model or binary in {path}")
            show_profile(profile)


def show_profile(run):
    for length in [32, run["context"]-8]:
        samples = [s for s in run["samples"] if s["tokens"] == length]
        if len(samples) != 5:
            raise ValueError("incomplete profile")
        t = np.array([s["seconds"] for s in samples])
        mem = [max(s[k] for s in samples) / 1024 for k in
               ("VmHWM", "drm-resident-gtt", "drm-resident-vram")]
        print(run["model"], run["context"], length,
              np.round(1000*np.array([np.median(t), t.min(), t.max()]), 1),
              round(length/np.median(t)), np.round(mem, 1),
              round(sum(s["gpu_ns"] for s in samples)/1e9/t.sum(), 2))


if __name__ == "__main__":
    summary(Path(sys.argv[1]))
