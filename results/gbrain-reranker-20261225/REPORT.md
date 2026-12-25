# Does qwen3-reranker-0.6b improve gbrain retrieval on minis, 25 December 2026

**Disable the reranker in the live gbrain setup.** On the deployed `gbrain query` pipeline the reranker lowered nDCG@10 from 83.80 to 78.90 and Recall@1 from 77.08% to 70.83%. Ukrainian queries fell from 87.35 to 75.04 nDCG@10. It also added about 19 seconds per query: median end-to-end time went from 0.34 s to 19.5 s. The paired nDCG change is -4.91 points with a bootstrap 95% interval of -17.02 to +6.91, so the live loss is not statistically conclusive on 48 queries, but the live run shows no gain to pay 19 seconds for.

The reranker does help when it reranks a pure EmbeddingGemma 2 vector ranking. On the same 48 queries, reranking the top 50 vector candidates raised nDCG@10 from 78.92 to 86.73 (+7.81, 95% interval +1.02 to +15.33). That isolated gain does not carry over to live gbrain, whose hybrid ranking before reranking (83.80) is already better than the pure vector ranking and better than the live result after reranking (78.90).

No production service, config, schema or vector was changed for this benchmark. The live "before" run used a separate copy of the database.

## Live gbrain query

`gbrain query <q> --json --timings --limit 50 --detail high` ran once per query with the live configuration: search mode `tokenmax`, `search.reranker.enabled=true`, `llama-server-reranker:qwen3-reranker-0.6b`, federated sources. The pre-rerank order could not be rebuilt reliably from `reranker_delta`, because later stages move or add rows and strip rerank fields on many queries (only 6 of 48 rebuilt). Instead, the same 48 queries ran against a copy of the `gbrain` database (`pg_dump`/`pg_restore` into `gb86_copy`) with only `search.reranker.enabled=false` changed in the copy. None of those rows carried a rerank score. Where the delta rebuild did succeed, it matched the copy.

Ranks are page ranks of the known target page, counting distinct pages in result order. A target missing from the returned rows scores zero. All 48 queries count.

| Slice | System | nDCG@10 | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---:|---:|---:|---:|---:|
| All 48 | before, reranker off | **83.80** | **77.08** | 85.42 | **91.67** | **0.818** |
| | after, reranker on | 78.90 | 70.83 | **87.50** | 87.50 | 0.765 |
| English 24 | before, reranker off | 80.26 | 75.00 | 79.17 | 87.50 | 0.786 |
| | after, reranker on | **82.76** | **79.17** | **87.50** | 87.50 | **0.816** |
| Ukrainian 24 | before, reranker off | **87.35** | **79.17** | **91.67** | **95.83** | **0.850** |
| | after, reranker on | 75.04 | 62.50 | 87.50 | 87.50 | 0.713 |
| Code 12 | before, reranker off | **69.44** | 58.33 | 75.00 | **83.33** | **0.654** |
| | after, reranker on | 66.09 | 58.33 | 75.00 | 75.00 | 0.635 |

Target rank improved on 7 queries, stayed the same on 30 and got worse on 11. English split 4 / 16 / 4 (+2.50 nDCG points, interval -13.69 to +19.42). Ukrainian split 3 / 14 / 7 (-12.31 points, interval -29.23 to +4.27).

Live wins: query 8 (Ukrainian SLAM) moved from 11 to 2, query 30 (English ML) from 8 to 1, query 32 (English robotics) from 12 to 1, query 43 (English code) from missing to 1, query 44 (Ukrainian code) from 7 to 1.

Live losses: query 21 (English SLAM) fell from 2 to 20, query 31 (Ukrainian ML) from 1 to 32, query 33 (Ukrainian robotics) from 1 to 17, query 35 (Ukrainian robotics) from 1 to 5, query 2 and query 25 (Ukrainian) from 1 to 4. Queries 41 (English code, rank 1) and 42 (Ukrainian code, rank 3) lost the target from the returned rows entirely.

### Live latency

| Measurement | Median | Mean | p95 |
|---|---:|---:|---:|
| `gbrain query` total, reranker off | 344 ms | 337 ms | 368 ms |
| `gbrain query` total, reranker on | 19,516 ms | 19,887 ms | 26,447 ms |
| rerank stage, reranker on | 19,167 ms | 19,515 ms | 26,024 ms |
| rerank stage, English | 16,430 ms | 16,150 ms | 19,355 ms |
| rerank stage, Ukrainian | 22,784 ms | 22,880 ms | 26,392 ms |

The reranker reads a median of 59,270 input tokens per query.

## Isolated vector ranking

[direct.json](direct.json) ranks all 3,389 live chunks of the read-only export by exhaustive cosine against EmbeddingGemma 2 with the query prefix `task: search result | query: `, keeps the first chunk per page, and reranks the head of that chunk ranking with qwen3-reranker-0.6b through llama-swap `/v1/rerank`. Documents are chunk text capped the way gbrain caps them. Four heads were tested: the first 50 or 20 chunks, and 50 or 25 chunks with at most two chunks per page (`cap2`). The tail after the head keeps its vector order.

| Slice | Ranking | nDCG@10 | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---:|---:|---:|---:|---:|
| All 48 | vector only | 78.92 | 68.75 | 85.42 | 89.58 | 0.759 |
| | cap2, 50 chunks | **89.40** | 83.33 | **93.75** | **95.83** | **0.875** |
| | first 50 chunks | 86.73 | 83.33 | 89.58 | 89.58 | 0.862 |
| | cap2, 25 chunks | 85.61 | 81.25 | 87.50 | 89.58 | 0.848 |
| | first 20 chunks | 86.46 | **85.42** | 87.50 | 87.50 | 0.867 |
| English 24 | vector only | 76.57 | 70.83 | 79.17 | 83.33 | 0.752 |
| | first 50 chunks | 83.33 | 79.17 | 87.50 | 87.50 | 0.824 |
| Ukrainian 24 | vector only | 81.27 | 66.67 | 91.67 | 95.83 | 0.767 |
| | first 50 chunks | 90.13 | 87.50 | 91.67 | 91.67 | 0.900 |

| Arm | nDCG delta vs vector [95% CI] | Improved | Unchanged | Degraded | Target in pool | Rerank seconds median / mean / p95 |
|---|---|---:|---:|---:|---:|---|
| cap2, 50 | +10.48 [+1.74, +19.74] | 12 | 32 | 4 | 47 | 16.28 / 16.81 / 20.58 |
| first 50 | +7.81 [+1.02, +15.33] | 10 | 34 | 4 | 45 | 17.49 / 17.29 / 21.66 |
| cap2, 25 | +6.69 [-0.62, +14.53] | 10 | 34 | 4 | 45 | 8.37 / 8.54 / 10.57 |
| first 20 | +7.54 [+2.46, +13.16] | 9 | 38 | 1 | 43 | 6.71 / 6.69 / 8.52 |

Embedding and scoring one query takes a median of about 0.02 s. Isolated wins with the first 50 chunks: query 30 moved from 19 to 1, query 43 from 22 to 1 and query 44 from 5 to 1. Query 8 (Ukrainian SLAM) stayed at 29 with the first 50 chunks but moved from 29 to 2 with the cap2 pool of 50. Isolated losses with the first 50 chunks: query 41 from 18 to 28, query 31 from 1 to 10 and query 47 from 1 to 3.

The vector-only nDCG@10 of 78.92 matches the EmbeddingGemma 2 `task:` result in the [embedding report](../gbrain-20261225/REPORT.md).

## Limits

The [48 queries](../../data/gbrain/queries.tsv) are the synthetic set from the embedding benchmark: 24 English and 24 Ukrainian, each written for one target page. There is no user search log and no independent relevance judgment, and alternate relevant pages get no credit. Intervals are paired bootstrap intervals over queries. Language subsets have different topics. Live timings include CLI startup and were measured while the reranker and embedding models shared the Radeon 780M through llama-swap.

## Files

* [direct.json](direct.json): per-query vector and reranked ranks, candidate counts and rerank seconds for the isolated run.
* [live.json](live.json): per-query live ranks before and after reranking, row counts, stage timings and rerank token counts. It stores ids, ranks and timings only.
* [summary.txt](summary.txt) and [summary.json](summary.json): tables recomputed by `scripts/gbrain_reranker_summary.py`.

```bash
python3 scripts/gbrain_reranker.py --snapshot .cache/gbrain/live.jsonl --output /tmp/direct.json
python3 scripts/gbrain_reranker_live.py /tmp/live-on.json --reranker on
GBRAIN_DATABASE_URL=<url of a database copy with search.reranker.enabled=false> \
  python3 scripts/gbrain_reranker_live.py /tmp/live-off.json --reranker off
python3 scripts/gbrain_reranker_live_pair.py /tmp/live-off.json /tmp/live-on.json /tmp/live.json
python3 scripts/gbrain_reranker_summary.py results/gbrain-reranker-20261225
```

The snapshot contains private text and stays outside git. `gbrain_reranker_live.py --reranker on` runs the installed CLI with the reranker as configured and checks that rows carry rerank scores. `--reranker off` checks that no row carries a rerank score, so it fails if it reaches the live configuration instead of the copy. `gbrain_reranker_live_pair.py` joins both passes into the `live.json` schema that the summary reads. Rebuilding `live.json` from the saved off-pass outputs of this run reproduces the committed ranks and timings exactly. The committed `live.json` also keeps `reconstructed_before_from_delta`, the rank rebuilt from `reranker_delta` on the 6 queries where that rebuild succeeded.
