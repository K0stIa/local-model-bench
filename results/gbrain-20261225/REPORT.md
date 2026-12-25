# Local embeddings for gbrain on minis, 25 December 2026

**Choose EmbeddingGemma 2 Q8_0, text only, mean pooling, 4K context and native pgvector `vector(768)`.** Use the query prefix `task: search result | query: ` including the final space. This configuration recovered 41 of 48 target pages in the first five results. It embedded all live chunks in 472 seconds of server requests, compared with 912 seconds for Qwen3-Embedding-0.6B. It also fits the longest live chunk, 2,787 Gemma tokens. The quality lead over correctly instructed Qwen is uncertain. The time, memory, Ukrainian results and near-empty existing index favor Gemma 2.

**Approval required.** This choice changes the schema. If the priority is to restore the existing configuration without a width migration, use the [Qwen fallback](q06.patch) at 1024d and set its own `Instruct:` prefix. That recovered 37/48. No production service, config, schema or vector was changed. I made no requests to port 8080 or paid APIs.

## Proposed changes

The [exact llama-swap diff](llama-swap.patch) applies to `~/.config/llama-swap/config.yaml`. It adds only `embeddinggemma-2` and a [nonexclusive persistent group](https://github.com/mostlygeek/llama-swap/blob/v275/docs/config.example.yaml) so loading embeddings does not evict chat and chat swaps do not evict embeddings. It uses the measured b12973 binary, one slot and a 300-second TTL. This allows co-residency without guaranteeing headroom for every chat variant.

I applied each alternative patch separately to a temporary copy of the installed config. Both passed `llama-swap -validate` on v275 e0274d5. I then ran each new entry alone through a disposable llama-swap on port 18094. Both served two distinct, finite, unit-length vectors per request. **The proxy ignored reduced widths**. HTTP 200 for `dimensions: 512` and `128` still returned [768 for Gemma 2](proxy.json) and [1024 for Qwen](proxy-q06.json). Keeping the first 512 coordinates offline worked well, but deploying that would require explicit slicing and renormalization on both paths. The extra storage saved is about 3.31 MiB for Gemma. Keep native width.

The intended `~/.gbrain/config.json` change is below. Let gbrain's migration perform the transition. Editing just this file would leave `content_chunks.embedding vector(1024)` and the DB settings inconsistent.

```diff
-  "embedding_model": "llama-server:qwen3-embedding-0.6b",
-  "embedding_dimensions": 1024,
+  "embedding_model": "llama-server:embeddinggemma-2",
+  "embedding_dimensions": 768,
```

The DB config should match those two settings, plus `embedding_query_prefix` changing from absent to the exact string below. The prefix belongs to engine config. It is independent of the JSON model pins.

After approval, back up the DB and configs, apply only the Gemma patch in a maintenance window, and verify the new alias returns 768 floats through port 8080. Use the installed CLI's brain-wide migration plan. Review the schema impact, cap and target before authorizing it. These are proposed commands only.

```bash
target=llama-server:embeddinggemma-2
gbrain migrate embeddings --to "$target" --dim 768 --reranker keep --dry-run
# Only after accepting the plan and confirming the local provider has zero cost
gbrain migrate embeddings --to "$target" --dim 768 --reranker keep --pace gentle --pace-max-concurrency 1 --max-cost-usd 0 --yes
gbrain config set embedding_query_prefix 'task: search result | query: '
gbrain migrate embeddings --status --json
```

Check live coverage, width and a Ukrainian vector query before resuming normal use. Do not mix vectors from different models. Rolling back a width migration requires restoring the matching DB and config or migrating back. The Qwen-only alternative leaves both JSON pins unchanged. Its DB setting is `gbrain config set embedding_query_prefix $'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:'` in Bash. It would still need an approved backfill and verification of the six existing live vectors.

## Retrieval results

Each cell shows nDCG@10 / Recall@5 in percent with float32 cosine. All 48 queries count in every cell. [Per-query ranks](gemma2.json), [Qwen ranks](q06.json), [older Gemma ranks](gemma.json) and the [full breakdown](summary.txt) include the failed lookups as well as hits.

| Model | Query | Native | 512 | 128 |
|---|---|---:|---:|---:|
| Qwen 0.6B, 1024 | raw | 67.49 / 72.92 | 64.04 / 70.83 | 46.19 / 52.08 |
| | Instruct | 72.91 / 77.08 | 72.33 / 75.00 | 57.13 / 64.58 |
| | task | 47.47 / 52.08 | 44.19 / 50.00 | 32.05 / 41.67 |
| Gemma 2, 768 | raw | 78.03 / 83.33 | 78.88 / 83.33 | 60.98 / 62.50 |
| | Instruct | 42.26 / 54.17 | 43.53 / 52.08 | 25.74 / 27.08 |
| | task | **78.92 / 85.42** | 79.19 / 85.42 | 55.43 / 66.67 |
| Gemma 300M, 768 | raw | 66.35 / 70.83 | 65.55 / 70.83 | 52.48 / 60.42 |
| | Instruct | 56.22 / 58.33 | 47.28 / 54.17 | 37.67 / 47.92 |
| | task | 74.48 / 79.17 | 72.71 / 79.17 | 63.35 / 72.92 |

* The supplied Regolo.AI numbers did not transfer. For [Qwen](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) with the suggested instruction, 512d lost 0.58 nDCG points and one top-five hit. At 128d it lost 15.78 points and six hits. Dropping the instruction lost two hits, 4.17 points versus the reported 2.78. Different queries, labels, weights and serving stacks preclude a direct replication. The reported advantage over OpenAI text-embedding-3-small and large is untested here.
* For Gemma 2, `task:` gained one net hit over raw. Use it for consistency with the model's search task. The data do not establish that it is necessary. Applying the other family's prefix hurt both models. At native width Gemma 2 with `task:` scored 76.57 / 81.27 / 60.36 nDCG on English, Ukrainian and identifier slices respectively. Instructed Qwen scored 78.06 / 67.76 / 58.33.
* At native width with family-specific prompts the two simulated lower precisions matched float32 on both aggregate metrics for all three models. At 512d Gemma 2 int8 moved one more page into the top five, 79.28 / 87.50. Treat that as a rank-boundary change. No native pgvector int8 path was tested.

### Uncertainty

I favored the existing pin unless a deployable alternative improved nDCG with a positive paired 95% interval against raw Qwen and at least matched recall. Gemma 2 with `task:` passed that screen, +11.43 points with a 95% interval of +0.70 to +22.50. Against **instructed** Qwen it won five and lost one top-five lookup. Its paired nDCG advantage was 6.01 points with a 95% interval of −3.85 to +16.15. Against raw Gemma 2 the prefix delta interval was −4.00 to +5.83. These are exploratory comparisons on the same hand-written queries used to select the setup.

Native Gemma 2 with `task:` has a 95% nDCG interval of 68.77–88.08 and Wilson recall interval of 72.83–92.75. Instructed Qwen has 61.23–83.88 and 63.46–86.69. The summary uses 10,000 paired query bootstrap samples with seed 42 for nDCG and the repo's exact McNemar test with Holm correction over eight native model/prefix alternatives versus raw Qwen for recall. Gemma 2's adjusted recall p is 0.6562. No positive recall difference clears 0.05. Bootstrap intervals are unadjusted. Each query changes recall by 2.08 points. The intervals omit corpus selection, incomplete labels and model execution variance.

### Real document requests

| Model | Context | Tokens | Clipped | Seconds | tok/s | Median / slowest batch s |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 300M | 2048 | 2,811,263 | 27 | 297.73 | 9,442 | 2.61 / 5.33 |
| Gemma 2 | 4096 | 2,817,703 | 0 | 471.88 | 5,971 | 4.09 / 8.86 |
| Qwen 0.6B | 4096 | 2,903,310 | 0 | 912.09 | 3,183 | 7.54 / 19.63 |

One full pass per model, 106 batches each. The old Gemma run clips long text at the token boundary with room for special tokens. The script checks total token usage against independent tokenization, item indices, output width, finiteness and nonzero norms. All recorded runs completed with zero failed embedding requests. Timings exclude input preparation, token-count probes, ranking and writes. They are not migration durations.
## Latency and memory on minis

Each row is one fresh Vulkan process. One slot, four threads, `-ngl 99`, batch and microbatch equal to context, mean pooling for Gemma and last-token pooling for Qwen. After one warmup, I alternated five 32-token and five long inputs, varying the repeated word and checking server usage. Long requests leave eight tokens of headroom. Times include local HTTP and JSON decoding. The table gives medians and observed ranges. The first long call can include kernel setup. No cold model load, proxy startup, DB latency or concurrent chat is included.

| Model | Context | Long tokens | Long ms, range | tok/s | 32-token ms, range | RSS / GTT / VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 300M | 512 | 504 | 57 (52–99) | 8,836 | 10 (9–17) | 163 / 225 / 326 |
| Gemma 300M | 2048 | 2040 | 227 (226–300) | 8,978 | 11 (11–19) | 174 / 278 / 374 |
| Gemma 2 270M | 512 | 504 | 83 (82–301) | 6,077 | 14 (14–136) | 735 / 157 / 232 |
| Gemma 2 270M | 2048 | 2040 | 368 (365–689) | 5,547 | 14 (13–26) | 291 / 205 / 492 |
| Gemma 2 270M | 4096 | 4088 | 936 (916–954) | 4,370 | 14 (14–27) | 266 / 284 / 869 |
| Gemma 2 270M | 8192 | 8184 | 2,378 (2,361–2,431) | 3,442 | 14 (14–26) | 284 / 521 / 1,383 |
| Qwen 0.6B | 512 | 504 | 147 (147–353) | 3,425 | 18 (17–84) | 217 / 181 / 688 |
| Qwen 0.6B | 2048 | 2040 | 660 (656–736) | 3,089 | 18 (17–37) | 177 / 237 / 940 |
| Qwen 0.6B | 4096 | 4088 | 1,566 (1,560–1,615) | 2,611 | 18 (18–36) | 182 / 304 / 1,291 |
| Qwen 0.6B | 8192 | 8184 | 4,117 (4,058–4,213) | 1,988 | 23 (18–35) | 192 / 480 / 2,041 |
| Qwen 0.6B | 32768 | 32760 | 38,442 (38,243–38,697) | 852 | 27 (23–36) | 251 / 2,881 / 8,138 |

RSS is Linux `VmHWM`, including startup. GTT and VRAM are maximum post-request resident KiB divided by 1024, from the server's AMD DRM fdinfo, deduplicated by client ID. GTT uses system RAM. VRAM comes from the APU's reserved pool. Do not add process RSS to GPU counters. They may overlap and sampling misses transient buffers. The 735 MiB RSS at Gemma 2's first startup did not recur at larger contexts. Treat it as a high-water mark for that run. Qwen at 32K reached about **10.76 GiB** across GTT and VRAM, versus **1.56 GiB** at 4K. Gemma 2 reached 697 MiB at 2K and 1,904 MiB at 8K. The supplied 5.8 GB and 542 MB are poor deployment estimates for these specific server settings.

The DRM compute engine was active for 94–98% of Qwen's long-request time at 2K and above, and 86–92% for Gemma 2 at those lengths. GPU work dominates. The counters cannot separate arithmetic from memory stalls. Model runs were sequential on a shared Ryzen 9 7940HS, 16 logical CPUs, Radeon 780M, 46 GiB host RAM. Initial load averages were 3.24, 2.73, 2.35. Background load changed, and downloads overlapped the Gemma runs. The short-query ranges overlap. These measurements compare served configurations, with no claim of optimal thread settings or a consistent short-query speed advantage.

### Larger models

I screened out [4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF) and [8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF) for dependable co-residency. Their Q4_K_M files alone are 2,496,703,776 and 4,676,804,928 bytes. The configured Qwen4 35B main weights total 32,036,540,704 bytes. At launch only about 12 GiB host RAM was available and the GPU reported a 16 GiB VRAM pool. Even granting the whole pool in addition to host headroom gives 28 GiB versus 29.84 GiB for fully resident main weights before KV, workspace and embeddings. The smaller configured Qwen3.8 35B weights alone take 20.22 GiB. Loading a larger embedder alongside that variant would leave about 5.45 or 3.42 GiB before the main 256K cache, embedder workspace and load fluctuations. Neither has a demonstrated safe budget under launch conditions. Later idle headroom was much larger. This is a conservative screen for production, not a standalone OOM result. I did not download, time or rank those models, or load a main LLM to force a contention test. Their native widths of 2560 and 4096 also exceed the current column.

## Storage

Analytical data sizes for the live 3,389 rows, in MiB. [pgvector](https://github.com/pgvector/pgvector#reference) uses `4d+8` bytes for vector and `2d+8` for halfvec. The simulated int8 column assumes `d+4` for one scale. It needs a separate codec and search implementation. These numbers exclude heap, TOAST, indexes and any other columns. No database storage or speed test was run.

| d | vector | halfvec | int8 |
|---:|---:|---:|---:|
| 1024 | 13.26 | 6.64 | 3.32 |
| 768 | 9.95 | 4.99 | 2.50 |
| 512 | 6.64 | 3.34 | 1.67 |
| 128 | 1.68 | 0.85 | 0.43 |

At 10 million rows, payload-only float32 and int8 reproduce the supplied **GiB** figures by division by 2³⁰. The 1024d pair is 40.96 and 10.24 in decimal GB. At today's size saving 6.62 MiB does little for the GiB-scale inference buffers. Changing storage would also require adapting the current `idx_chunks_embedding` HNSW `vector_cosine_ops` index and verifying gbrain migrations and queries.
## What gbrain will send

I inspected the installed gbrain 0.60.886.0 Bun bundle, `gbrain embed --help`, `gbrain config --help`, the allowlisted config values and read-only SQL. Both file and DB pin `llama-server:qwen3-embedding-0.6b` at 1024. The 24 llama-swap entries are Qwen3.8 27B and 35B, Gemma 4 26B and Qwen4 35B variants. None serves embeddings. The QMD cache contains the older Gemma model and a Qwen **reranker**, which cannot substitute for the embedding model.

* `resolveEmbeddingProvider` splits off the provider. `init_llama_server` uses OpenAI-compatible HTTP at `http://localhost:8080/v1` by default, with `LLAMA_SERVER_BASE_URL` override. The wire model ID omits `llama-server:`. The SDK posts to `/v1/embeddings`. This records installed defaults. A service-specific environment override can change the route.
* `embedBatch` uses groups of 100. `embed2` caps text at 8,000 JS characters and `planEmbedRequests` caps this provider at 32 items, potentially fewer under `GBRAIN_EMBED_MAX_BATCH_TOKENS` or a tighter caller limit. The default AI embedding timeout is 60 s. All live inputs fit the character cap. The benchmark sends up to 32 strings per HTTP request to one slot.
* `loadEmbeddingQueryPrefix` reads the engine config key `embedding_query_prefix`. It was absent. `embedQueryWithPrefix` passes it to `embedQuery`, which concatenates it literally before the text. `suggestedQueryPrefix` is a hint. No automatic family prefix, trimming or separator was evident in that path. Callers bypassing this helper can supply different inputs.
* `plainEmbeddingTier`, `buildContextualPrefix` and `wrapChunkForEmbedding` explain the document inputs. The snapshot has 3,235 title-wrapped chunks with `<context>TITLE\n</context>\n` before the text, 121 raw fenced code chunks and 33 raw chunks with null mode. I held that formatting fixed, including for Gemma. Google's [paired document format](https://huggingface.co/google/embeddinggemma-2) would be a separate experiment.
* `dimsProviderOptions` omits dimensions at Qwen's known native width and requests a reduced width otherwise. `embedSubBatch` checks the returned width. A local MRL result alone cannot establish wire support.

## Retrieval protocol

The private snapshot came from PostgreSQL 16.16, pgvector 0.8.7 in `gbrain-postgres`. The read-only export joins `content_chunks` to `pages`, excludes deleted pages and retired chunks, and sorts by chunk ID. Of 3,909 physical chunks, 520 belong to 11 deleted pages. Of 20 stored embeddings, only six are on live pages. The retrieval pool contains **all 3,389 live chunks on 885 pages**. Research contributes 2,373 chunks across 659 pages, conversations 980 across 219 and messenger 36 across seven. No production vector was used in the benchmark.

Before scoring I wrote [48 queries](../../data/gbrain/queries.tsv) against 48 distinct page IDs. I paraphrased paper titles and used co-occurring identifiers to identify conversation and digest pages. There are 24 English and 24 Ukrainian queries, 12 tagged code including model and API identifiers. Forty targets are research pages, seven are conversations and one is a digest. Questions are synthetic, with no user search log or independently adjudicated relevance. Page IDs refer only to this installation. A page can match through any of its chunks. Long conversations get more chances, alternate relevant pages receive no credit, and title cues can inflate scores. Language subsets contain different topics.

Rank chunks by exhaustive cosine, break ties by chunk ID and keep the first hit per page. With one known page, nDCG@10 is `1/log2(rank+1)` through rank 10 and zero later. Recall@5 is the fraction with rank at most five. These are page retrieval metrics. They exclude HNSW approximation, keyword fusion, reranking and the rest of gbrain's search pipeline. The repository's chat pass@1 has no role here.

Each model embeds documents once. For each query the three treatments are raw, the literal gbrain Qwen suggestion ending in `\nQuery:` without a trailing space, and `task: search result | query: ` with a trailing space. See `INSTRUCT` in the script for the full text. Every treatment uses exactly the same page labels. For MRL, keep the first d coordinates of both outputs, simulate storage on both sides and L2-normalize before multiplying in float32. Half precision rounds through binary16. Int8 uses symmetric per-vector scaling to ±127 and nearest integer. The scale cancels in cosine. Quantizing GGUF weights is a separate decision.

## Reproduction

Use Linux on minis, Python 3.12 plus NumPy 1.26.4, llama.cpp b12973 commit 59b716523 with RADV Vulkan on the Radeon 780M and the existing local Podman container. The following is the command sequence for a fresh output directory. Run from the repo root. The snapshot contains private text. Keep it under the ignored `.cache` with owner-only access. A new export after ingestion changes the corpus hash. Use the frozen snapshot to replay these numbers.

```bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1
P=$HOME/.venvs/verify/bin/python
D=$HOME/.local-model-bench-qwen4-20261204/runtime/llama-b12973
M=$HOME/.cache/gbrain-embeddings-astra
R=$(mktemp -d)
mkdir -p "$M"
# Skip downloads when the verified GGUFs are already present.
cd "$M"
curl -qfLO https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/6ea3e3a309d12a4779cfda98b8c19800d2d5da71/embeddinggemma-2-Q8_0.gguf
curl -qfLO https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/370f27d7550e0def9b39c1f16d3fbaa13aa67728/Qwen3-Embedding-0.6B-Q8_0.gguf
sha256sum --check <<'HASHES'
2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135  embeddinggemma-2-Q8_0.gguf
06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439  Qwen3-Embedding-0.6B-Q8_0.gguf
HASHES
cd -
test -f .cache/gbrain.jsonl || "$P" scripts/gbrain_embeddings.py export
run_model() {
    model=$1
    folder=$2
    shift 2
    for ctx in "$@"; do
        "$P" scripts/gbrain_embeddings.py profile --server "$D/llama-server" \
            --models "$folder" --model "$model" --context "$ctx" --output "$R/$model-ctx$ctx.json"
    done
    "$P" scripts/gbrain_embeddings.py quality --server "$D/llama-server" \
        --models "$folder" --model "$model" --output "$R/$model.json"
}
run_model gemma "$HOME/.cache/qmd/models" 512 2048
run_model gemma2 "$M" 512 2048 4096 8192
run_model q06 "$M" 512 2048 4096 8192 32768
"$P" -m scripts.gbrain_summary "$R"
"$P" -m scripts.gbrain_summary results/gbrain-20261225
"$P" -m unittest discover -s tests -p test_gbrain_embeddings.py
```

I used resumable byte ranges for the two pinned downloads. The older Gemma file was already present, 333,590,944 bytes. The two new files use 309,855,456 and 639,150,592 bytes. Each result records the whole GGUF hash and executable hash. Quality files contain rank arrays in TSV order and batch timings. Profile files contain the individual requests' token counts and timings. They omit text and vectors. The cached Gemma quality run preceded its profiles. I added the Gemma 2 4K profile after the comparison. The runner starts its own low-priority llama-server on loopback port 18096, verifies socket ownership and stops it on exit. It refuses new batches below 5 GiB available RAM or during 23:50 to 00:45 local time. Starting a context above 8K requires 16 GiB available. Check for other GPU work before repeating.

### Recheck the isolated proxy

Each patch contains the new group and entry around the existing `models:` line. This probe extracts just that section, without copying live settings. Use free ports and run separately from the timing sweep. The response lengths below reproduce the main check in the proxy JSON files.

```bash
python3 - <<'PY'
from pathlib import Path
import json, subprocess, tempfile, time, urllib.request

http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
base = "http://127.0.0.1:18094/v1/"
for name, alias in [("llama-swap", "embeddinggemma-2"), ("q06", "qwen3-embedding-0.6b")]:
    diff = Path(f"results/gbrain-20261225/{name}.patch").read_text().splitlines(True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as cfg:
        cfg.write("".join(line[1:] for line in diff[3:-1]))
        cfg.flush()
        proc = subprocess.Popen(["llama-swap", "-config", cfg.name, "-listen", "127.0.0.1:18094"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            time.sleep(1)
            assert proc.poll() is None
            assert [m["id"] for m in json.load(http.open(base+"models"))["data"]] == [alias]
            for width in [None, 512, 128]:
                body = dict(model=alias, input=["wheel odometry", "планування маршруту"],
                            encoding_format="float")
                if width:
                    body["dimensions"] = width
                req = urllib.request.Request(base+"embeddings", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
                rows = json.load(http.open(req, timeout=45))["data"]
                print(alias, width, [len(row["embedding"]) for row in rows])
        finally:
            proc.terminate()
            proc.wait(timeout=30)
PY
```
