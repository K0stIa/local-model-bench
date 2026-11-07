# Public and synthetic benchmarks: 4 completed models

Measured on November 7, 2026, sequentially on the same local system. This is a local adapted-protocol comparison, not an official leaderboard, a repository-engineering evaluation, or proof of agent safety.

Qwen27 and Gemma12 are queued after this audited four-model batch. They have no scores in this report yet.

## Quality

Functional correctness and strict formatting are separate. HumanEval+ includes all 164 tasks and all 124,253 available base/plus inputs; each failing candidate stops at its first failed assertion, so this does not mean every failing candidate executed every input. Assist-mini v2 contains 32 synthetic cases.

| Model | HumanEval+ functional /164 | HumanEval+ strict /164 | Assist functional /32 | Assist strict /32 |
|---|---:|---:|---:|---:|
| qwen35 | 142 | 124 | 32 | 32 |
| gemma26 | 152 | 152 | 32 | 9 |
| laguna | 145 | 35 | 32 | 32 |
| gptoss20 | 145 | 145 | 32 | 31 |

GPT-OSS is a separate native-low reasoning track with a 4096-token ceiling. All other models use the practical 2048-token profile with enable_thinking=false. Do not describe this as equal-compute reasoning versus nonthinking.

## BFCL: native tool-call compatibility

The frozen sample has 20 cases in each category. Calls are scored as data and never executed. This uses an adapted exact-alternative grader, not the official BFCL AST evaluator.

| Model | Simple /20 | Multiple-choice tools /20 | Irrelevance /20 | Parallel /20 | Parallel-multiple /20 | Common zero/one-call cases /60 | Full native-stack result /100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen35 | 20 | 17 | 17 | 14 | 19 | 54 | 87 |
| gemma26 | 20 | 15 | 15 | 16 | 17 | 50 | 83 |
| laguna | 18 | 14 | 15 | 0 | 0 | 47 | 47 |
| gptoss20 | 19 | 15 | 17 | Unsupported | Unsupported | 51 | 51 (compatibility only) |

GPT-OSS native template reports no parallel-call support, and the pinned specialized parser permits only one call. Setting parallel_tool_calls=true would not enable repetition in that parser. Its 40 parallel cases are unsupported by the tested stack, not demonstrated reasoning failures. Compare every model on the identical common 60 cases separately; never mix a 60-case percentage with a 100-case percentage. [Pinned parser](https://github.com/ggml-org/llama.cpp/blob/970b51ce7/common/parsers/gpt-oss.cpp#L91-L125).

Laguna reports parallel support enabled, and its grammar allows repeated calls. It nevertheless returned only the first call in many multi-call requests. This is observed single-turn behavior of the model plus native runtime, not proof that a multi-turn agent could never finish those requests. [Default capability handling](https://github.com/ggml-org/llama.cpp/blob/970b51ce7/tools/server/server-common.cpp#L1338-L1346).

## Measured timing

Elapsed totals include grading and runner overhead but exclude model hashing/loading. Medians below are response wall times, not time to first token. Prompt-cache reuse, tokenizer differences, output length and reasoning affect latency; these are not repeated fixed-workload hardware trials.

| Model | H+ total | BFCL total | Assist total | Median response seconds: H+ / BFCL / Assist |
|---|---:|---:|---:|---:|
| qwen35 | 23m 37s | 11m 14s | 0m 57s | 6.96 / 5.03 / 1.47 |
| gemma26 | 29m 18s | 5m 51s | 0m 59s | 8.19 / 2.64 / 1.45 |
| laguna | 21m 43s | 6m 25s | 0m 49s | 6.62 / 3.66 / 1.29 |
| gptoss20 | 22m 55s | 5m 19s | 1m 16s | 7.15 / 2.89 / 1.96 |

## Failures and validation caveats

- No transport/runner errors occurred in the completed full runs. Incorrect outputs, syntax/runtime failures, resource-limit failures and truncation remain counted as failures.
- Qwen35 truncated HumanEval/76; Gemma26 truncated HumanEval/130. These reached the 2048-token generation ceiling.
- Gemma26 and Laguna each returned code 137 after about 60 seconds on HumanEval/163 under the 60-second CPU cap. No sandbox wall-time timeout occurred.
- The upstream canonical HumanEval/32 Newton reference violates the official polynomial residual tolerance on 7 of 888 inputs. The correct residual oracle and all inputs are retained. Canonical validation is 163/164, not 164/164. See the protocol document for details.
- An initial assist-mini v1 smoke prompt had multiple missing fields but expected only one. That smoke result is excluded as invalid fixture evidence. All full runs use the corrected v2; Qwen repeated the corrected smoke IDs as the first three full cases.
- An interrupted startup before any inference is preserved locally and excluded from model scores. Raw outputs, logs and tool transcripts are not published.

## Reproducibility and isolation

All primary runs use llama.cpp build11827, commit970b51ce7, the same Vulkan build, context8192, one slot, requested99 GPU layers, flash attention on, native Jinja templates, f16 KV defaults, MTP off, temperature0 and seed42. Exact model hashes, binary hash, flags, profiles, protocols and per-run source hashes are in SUMMARY.json. GGUF size is a disk measurement, not a RAM-peak measurement.

| Model | GGUF | Size GiB | SHA256 |
|---|---|---:|---|
| qwen35 | Qwen3.8-35B-A3B-Q4_K_M.gguf | 20.222 | 196103269085bc54c9b8f49ed21e9f53e1b56b465e8b796c6d8e31e06f63cfa5 |
| gemma26 | gemma-4-26b-a4b-it-qat-q4_0.gguf | 13.448 | 4c856523d61d77922dbc0b26753a6bf6208e5d69d80db0c04dcd776832d054c5 |
| laguna | Laguna-XS-2.1-Q4_K_M.gguf | 18.882 | 1ac7079101fca5a6df8c5a7523a3c30ea7d1c0e4b1258090e7d6d4039287f6cb |
| gptoss20 | gpt-oss-20b-mxfp4.gguf | 11.278 | be37a636aca0fc1aae0d32325f82f6b4d21495f06823b5fbc1898ae0303e9935 |

Generated coding solutions run in fail-closed bubblewrap: no home or credentials mounted, no network, read-only system files, bounded temporary storage, process/output/file limits. HumanEval+ uses 60 seconds CPU, 90 seconds wall and 1 GiB address space shared by reference generation and candidate evaluation. This is defense in depth, not a VM or tamper-proof Python grading. Tool-call/HA scenarios never execute proposed calls and never contact a real home. Production configurations were unchanged; the controller stops only its own benchmark processes if production inference becomes resident.

The first Qwen H+ run uses commit0611877; subsequent full primary runs use4d8cf05. The only intervening benchmark change was assist-mini v2, applied before every full assist run. H+ and BFCL acceptance rules were unchanged. After the primary batch, launcher-status and NumPy-preflight hardening does not change task scoring rules.

## Practical reading

Gemma26 leads coding correctness among these primary four. Qwen35 combines stronger full-sample native tool calling with strict synthetic-assistant formatting. Laguna is fast but its single-turn parallel-call results are weak. GPT-OSS is useful to examine on supported single-call cases, separately from its unsupported parallel categories and native reasoning track. Small, public, synthetic or potentially training-contaminated sets do not establish broad production superiority. Do not change production models automatically from these numbers.

See [protocol details](../../docs/PUBLIC_BENCHMARKS.md), [BFCL provenance](../../data/bfcl/PROVENANCE.json), [HumanEval+ provenance](../../data/humanevalplus/PROVENANCE.json), and [aggregate JSON](SUMMARY.json).
