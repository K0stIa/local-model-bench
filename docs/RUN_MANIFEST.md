# Record run provenance

Use `--require-full-manifest` to opt into full-manifest validation. The flag
applies at any case count, including smoke runs and explicit task subsets.
`--limit` and `--task` control coverage independently. Opt-in validation
preserves existing unattended commands even when they select an entire suite.

## Build the runtime manifest

Create a sanitized `runtime-settings.json` with the settings of the server you
will use. The following values illustrate the format.

```json
{
  "revision": "pinned-model-revision",
  "quantization": "Q4_K_M",
  "runtime_version": "llama.cpp build identifier",
  "llama_cpp_commit": "0123456789abcdef0123456789abcdef01234567",
  "backend": "Vulkan",
  "build_flags": {"GGML_VULKAN": true},
  "mesa_radv_version": "Mesa/RADV version",
  "flags": {
    "ctx_size": 4096,
    "slots": 1,
    "flash_attention": true,
    "batch_size": 512,
    "ubatch_size": 128,
    "n_gpu_layers": 999
  },
  "kv": {"k": "q8_0", "v": "q8_0"},
  "mtp": {"mode": "none", "draft_min": 0, "draft_max": 0},
  "sampling_defaults": {
    "samplers": ["penalties", "top_k", "top_p", "min_p", "temperature"],
    "top_k": 40,
    "top_p": 0.95,
    "min_p": 0.05,
    "repeat_last_n": 64,
    "repeat_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0
  },
  "reasoning_mode": "native",
  "chat_template": "resolved template identity"
}
```

Record the resolved values, including settings supplied by server defaults.
Use the full llama.cpp commit hash. If Mesa/RADV is inapplicable, record
`"n/a"` and identify the active backend and driver where applicable. Include
other relevant CMake and server settings, such as GPU offload, in
`build_flags` and `flags`. List the server's sampler order and defaults in
`sampling_defaults`, including any extra settings used by those samplers.
Record the speculative decoding mode and draft token limits in `mtp`. Use
`"none"` and zero draft limits when disabled. For `chat_template`, provide a pinned
built-in name, the template text, or the SHA256 of the effective template.
Record the server's reasoning mode in `reasoning_mode` and any per-request
overrides in the run profile.

Use only settings safe to embed in the JSONL output. Omit credentials and
local paths from the settings JSON. Run the builder on the machine that has
the GGUF and server binary.

```sh
python3 -B -m bench.manifest build --gguf model.gguf \
  --server-bin llama-server --config runtime-settings.json > runtime-manifest.json
```

The builder reads both files locally and prints validated JSON. It adds the
GGUF base name, GGUF SHA256 and byte count, and llama-server binary SHA256.
The settings in the manifest are operator declarations about the server.

## Run with validation

```sh
python3 -B -m bench run --endpoint http://127.0.0.1:18081/v1 --model MODEL_ALIAS \
  --suite humanevalplus --limit 164 --seed 42 \
  --profile profiles/twil-nonthinking-2048.json \
  --runtime-manifest runtime-manifest.json --require-full-manifest \
  --timeout 180 --budget 14400 --output results/MODEL-humanevalplus.jsonl
```

With `--require-full-manifest`, missing or invalid fields cause an error before
any endpoint request. With `--dry-run`, strict mode validates the runtime file
and lists the selected tasks without probing the sandbox or contacting the
server. By default, incomplete manifests produce a warning on stderr and the
run can proceed. A supplied runtime file must be readable JSON in either mode.

## Read the manifest row

The first JSONL row has `type: manifest`. Version 1 adds the following fields
to the existing run metadata. [Complete manifest JSON Schema](../bench/manifest_schema.json)

- `runtime_manifest` embeds the exact JSON object supplied by the operator.
  `runtime_manifest_sha256` hashes the input file bytes, including whitespace.
- `generation` contains the generation settings sent to the endpoint,
  including harness defaults for temperature, sampling seed, and
  `max_tokens`. Settings omitted from the request use server defaults.
  With a single sampling seed, `generation.seed` is that seed. With several
  (`--sampling-seeds 1,2,3`), it is `null` and `attempts[].seed` is
  authoritative. `selection_seed` and `sampling_seeds` record the WOR-299 seed
  plan; `seed` equals `selection_seed`.
- `attempts` lists planned attempts in execution order. Each entry identifies
  the task, zero-based repeat, and sampling seed. The top-level `seed`
  controls task selection. Result rows identify attempts actually submitted.
- `dataset_sha256` hashes the vendored HumanEval, HumanEval+, and BFCL files.
  The assist-mini digest hashes the complete generated fixture list as UTF-8
  JSON with sorted object keys and compact separators. Custom fixtures are
  covered by `source_sha256`, which hashes the harness, profiles, and data.
- `python` is the runner's Python version. `sandbox_python` is the Python
  version reported by the coding preflight. `numpy` is the version reported
  by the HumanEval+ preflight. These last two fields are null when inapplicable.
- `git_commit` and `git_dirty` describe the harness worktree. For a
  reproducibility check, put output outside the worktree or in a Git-ignored
  location so the first run's new file cannot change the second run's dirty
  flag.
