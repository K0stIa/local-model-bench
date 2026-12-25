"""A/B benchmark: EmbeddingGemma 2 vector retrieval vs the same candidates reranked by qwen3-reranker-0.6b.

Reads a read-only export of live gbrain chunks and their stored vectors (JSON lines of
[page_id, chunk_id, title, contextual_retrieval_mode, chunk_source, chunk_text, source_id, embedding]),
embeds the 48 queries through llama-swap, ranks chunks by cosine, and reranks the head of that
ranking the way gbrain's applyReranker does: chunk_text (or title) capped by capRerankDoc, raw query.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "data/gbrain/queries.tsv"
BASE = "http://127.0.0.1:8080"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PREFIX = "task: search result | query: "
RERANK_MAX_DOC_TOKENS = 1400
RERANK_MAX_DOC_CHARS = 6000


def post_url(url, body, timeout=300):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as response:
        return json.load(response)


def post(route, body, timeout=300):
    return post_url(BASE + route, body, timeout)


def backend(model):
    for m in json.load(HTTP.open(BASE + "/running", timeout=30))["running"]:
        if m["model"] == model:
            return m["proxy"]
    raise RuntimeError(f"{model} is not loaded in llama-swap")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def embed_query(text):
    start = time.perf_counter()
    data = post("/v1/embeddings", {"model": "embeddinggemma-2", "input": [PREFIX + text], "encoding_format": "float"})
    elapsed = time.perf_counter() - start
    v = np.asarray(data["data"][0]["embedding"], dtype=np.float32)
    return v / np.linalg.norm(v), elapsed


def rerank(query, documents, model):
    start = time.perf_counter()
    data = post("/v1/rerank", {"model": model, "query": query, "documents": documents})
    elapsed = time.perf_counter() - start
    scores = np.full(len(documents), -np.inf)
    for item in data["results"]:
        scores[item["index"]] = item["relevance_score"]
    if not np.isfinite(scores).all():
        raise ValueError("rerank response misses documents")
    return scores, elapsed, data.get("usage", {}).get("prompt_tokens")


def truncate_utf8(text, max_bytes):
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def cap_doc(text, count_tokens):
    # Mirrors gbrain capRerankDoc (RERANK_MAX_DOC_TOKENS=1400, RERANK_MAX_DOC_CHARS=6000).
    if len(text) <= RERANK_MAX_DOC_TOKENS:
        return text
    doc = truncate_utf8(text, RERANK_MAX_DOC_CHARS)
    for _ in range(4):
        tokens = count_tokens(doc)
        if tokens <= RERANK_MAX_DOC_TOKENS:
            break
        doc = truncate_utf8(doc, int(len(doc.encode("utf-8")) * (RERANK_MAX_DOC_TOKENS / tokens) * 0.95))
    return doc


def page_order(chunk_indices, pages):
    return list(dict.fromkeys(int(pages[i]) for i in chunk_indices))


def target_rank(order, target):
    return order.index(target) + 1 if target in order else len(order) + 1


def candidates(order, pages, k, per_page):
    if per_page is None:
        return list(order[:k])
    counts, out = {}, []
    for i in order:
        p = int(pages[i])
        if counts.get(p, 0) < per_page:
            counts[p] = counts.get(p, 0) + 1
            out.append(int(i))
            if len(out) == k:
                break
    return out


def reranked_pages(order, pages, head, scores):
    idx = np.argsort(-scores, kind="stable")
    new_head = [head[j] for j in idx]
    seen = set(head)
    tail = [int(i) for i in order if int(i) not in seen]
    return page_order(new_head + tail, pages)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--reranker", default="qwen3-reranker-0.6b")
    ap.add_argument("--arms", default="cap2-50,chunks-50,cap2-25,chunks-20")
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.snapshot.read_bytes().splitlines()]
    pages = np.array([r[0] for r in rows])
    docs = np.asarray([json.loads(r[7]) for r in rows], dtype=np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    texts = [r[5] or r[2] or "" for r in rows]
    with QUERIES.open() as f:
        queries = list(csv.DictReader(f, delimiter="\t"))

    tok_cache = {}
    def count_tokens(s):
        if s not in tok_cache:
            tok_cache[s] = len(post_url(tok_url, {"content": s})["tokens"])
        return tok_cache[s]
    capped = {}
    def doc_for(i):
        if i not in capped:
            capped[i] = cap_doc(texts[i], count_tokens)
        return capped[i]

    embed_query("warmup")
    rerank("warmup", ["warmup document"], args.reranker)
    tok_url = backend(args.reranker) + "/tokenize"
    arms = args.arms.split(",")
    out = {"snapshot": digest(args.snapshot), "questions": digest(QUERIES), "chunks": len(rows),
           "pages": len(set(pages.tolist())), "prefix": PREFIX, "reranker": args.reranker, "arms": arms,
           "queries": []}
    for qi, q in enumerate(queries):
        target = int(q["page"])
        vec, t_embed = embed_query(q["query"])
        start = time.perf_counter()
        sims = docs @ vec
        order = np.argsort(-sims, kind="stable")
        base_pages = page_order(order, pages)
        t_score = time.perf_counter() - start
        rec = {"i": qi, "page": target, "lang": q["lang"], "kind": q["kind"],
               "embed_s": t_embed, "score_s": t_score, "rank_vector": target_rank(base_pages, target), "arms": {}}
        for arm in arms:
            kind, k = arm.split("-")
            k = int(k)
            head = candidates(order, pages, k, 2 if kind == "cap2" else None)
            documents = [doc_for(i) for i in head]
            scores, t_rerank, ptoks = rerank(q["query"], documents, args.reranker)
            rp = reranked_pages(order, pages, head, scores)
            head_pages = page_order(head, pages)
            rec["arms"][arm] = {"rank": target_rank(rp, target), "rerank_s": t_rerank, "candidates": len(head),
                                "candidate_pages": len(head_pages), "prompt_tokens": ptoks,
                                "doc_chars": [len(d) for d in documents],
                                "target_in_pool": target in head_pages,
                                "pool_rank": target_rank(head_pages + [p for p in base_pages if p not in head_pages], target)}
        out["queries"].append(rec)
        print(qi, q["lang"], "vec", rec["rank_vector"],
              " ".join(f"{a}:{rec['arms'][a]['rank']}/{rec['arms'][a]['rerank_s']:.1f}s" for a in arms), flush=True)
    with args.output.open("x") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()

