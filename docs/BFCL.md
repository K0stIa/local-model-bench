# Fixed BFCL sample

This local comparison uses 100 single-turn Python cases and the Python AST
scoring rules from BFCL v4 at
[Gorilla commit 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard).
The upstream Apache-2.0 license is preserved in `data/bfcl/LICENSE`.

**This is not an official BFCL leaderboard score.** The benchmark decodes
native tool calls and scores a 100-case subset. Results make no claim about
semantic correctness, safety, or coverage of the full BFCL suite.

## Frozen selection

The sample contains 20 cases from each of `simple_python`, `multiple`,
`parallel`, `parallel_multiple`, and `irrelevance`. Within each category,
all upstream cases were sorted by the hexadecimal SHA256 of the UTF-8 string
`42:` followed by the upstream task ID; the first 20 were selected. No cases
were removed based on content or model performance. Source category sizes
were 400, 200, 200, 200, and 240 respectively.

`data/bfcl/PROVENANCE.json` records all selected IDs, upstream question and
answer URLs, pinned revision, source byte sizes and SHA256 digests. It also
records the grading protocol and the pinned upstream AST checker's path,
revision, and SHA256.

The frozen `subset.jsonl` combines each original question record, its category,
and its original possible-answer record (an empty answer list for irrelevance).
Its SHA256 is `df5a3df5b38a20b42ba28a313c30894fbfa5153abc13953b41ab7c67c675d14c`.
The loader verifies that digest before using it. No network is needed at run time.

## Adaptations and scoring

- Original single-turn user messages are unchanged. A synthetic-benchmark system
  message replaces the harness's general read-only policy, so hypothetical write
  functions are not incorrectly prohibited. No tool is actually executed.
- Function names are made OpenAI-compatible by replacing characters outside
  ASCII letters, digits, underscore and hyphen with underscores. The reversible
  mapping is stored on each task, and collisions fail closed.
- Python schema types `dict`, `float`, `list`, and `tuple` are converted to JSON
  Schema `object`, `number`, `array`, and `array`, respectively.
- Responses must use native `tool_calls` with JSON object argument strings.
  The grader parses arguments as data, rejects duplicate JSON keys and malformed
  calls, and restores the original function names before checking.
- The port in `bench/bfcl_ast.py` uses the original Python schemas. It checks
  required arguments, allows integers for float parameters as upstream does,
  and applies BFCL's string normalization and value checks. Optional arguments
  in the reference can be omitted when their alternatives include `""`.
- Parallel calls must match the expected count. BFCL greedily takes the first
  unmatched call for each expected answer. Distinct calls can arrive in any
  order. With overlapping alternatives, the order can affect the verdict.
  Irrelevance requires zero calls regardless of explanation.
- The adapted checker continues to score the same decoded calls. It uses exact
  JSON structural equality with numeric integer/float equivalence and a
  one-to-one bipartite match for parallel calls.

**The official AST verdict drives `functional_pass`** under protocol
`bfcl-native-tool-calls-ast-v3`. The score stores both raw verdicts as
`official_ast_pass` and `adapted_pass`, and `official_ast_error` gives the
failure type and details. `strict_pass` also requires an assistant-role message
with string or null content and either valid calls or nonempty response text.
An empty response can satisfy functional irrelevance. The pinned upstream
relevance runner counts a nonempty decoded list as a call only when every
argument string decodes to an object. `"{}"` is a call; `"null"`, scalars and
arrays make the entire list count as no call and record
`official_ast_note: "non_object_arguments_counted_as_no_call"`. A decode failure takes
precedence when both occur. A decode failure (including empty
or malformed JSON, excessive nesting, or Python's integer digit limit) also
passes irrelevance and records `official_ast_note: "undecodable_arguments_counted_as_no_call"`.
Objects with duplicate keys or nested `NaN` still count as calls for irrelevance.
Relevant categories retain strict JSON argument validation, including rejection
of duplicate keys and nonfinite JSON constants.

The harness validates the native envelope before applying this rule. It returns
`format_error` for a non-null legacy `function_call`, non-list `tool_calls`,
malformed call entries (including missing or wrong `type`, missing or malformed
`function`, and missing or non-string names or arguments), more than 100 calls,
or argument strings longer than 1,048,576 characters. The upstream oracle starts
at the projected name/argument pairs: it does not enforce these envelope and
size checks, and projection or decode errors count as no call. The expanded
summary keeps AST v3, historical AST v2, and exact-alternatives v1 results
separate; `scripts/summarize_expanded.py` requires one BFCL protocol per summary. A non-null
legacy `function_call` fails both checks. If the legacy adapted grader raises,
`adapted_pass` is `false` and `adapted_error` names the exception. An
unsupported type in the AST checker's Python schema produces `status: "unknown"`
with a `checker_exception` diagnostic. It clears the AST, functional, and
strict passes and preserves the independent adapted verdict. On a normal
length-limited attempt the runner records `status: "truncated"` and
`truncated: true`, and sets `functional_pass` and `strict_pass` to `false`.
The raw verdicts still describe the received message: even an AST pass can
appear on a truncated row. A grader infrastructure error keeps its status and
stops the run.

The entire shipped dataset and the harness's seed-42 selection of 100 cases
both cover 175 function descriptions with `items.type` on every top-level `array`
or `tuple` parameter. The checker accesses `items.type` when it checks a supplied
parameter of either type, matching the upstream Python checker. If that field is
missing at that access, the grader emits `infra_error` with `status_reason`
`missing_array_items` and type `task_data_error:missing_array_items`. This schema
defect stops an unattended `bench run` so it can be investigated. The shipped
100-task subset has no affected tasks.
Unadvertised names remain unmatchable; the `multiple` checker reports
`multiple_function_checker:wrong_count` first when the count differs. In parallel categories, the checker
reports `parallel_function_checker_no_order:cannot_find_match` for an unmatched
call at the expected count, and `parallel_function_checker_no_order:wrong_count`
when the count differs.

Report each category separately alongside the 100-case micro-average. The
sample gives each category equal weight. Public cases may be present in training data.

## Re-grade saved responses

Pass one or more raw benchmark JSONL files to the re-grade command. It reads
`response.choices[0].message` and compares a fresh AST verdict with the adapted
verdict. The command uses the recorded `adapted_pass` when available. For
legacy exact-alternatives traces, it falls back to `functional_pass`. When an
AST v2 or v3 trace lacks `adapted_pass`, the command recomputes it from the
message. Disagreement rows include any no-call note from the fresh grade.

The report counts truncated attempts, unusable responses, duplicate attempts,
and checker exceptions separately from compared attempts. A retry can supply
a response missing from an earlier trace. When more than one usable response
shares a model, task, repeat, and sampling seed, the first one wins. A row
without a sampling seed uses its manifest's `profile.seed` (42 when absent); the
manifest `seed` only selects tasks. Only the
fresh grade decides whether an attempt is a checker exception, so a recorded
exception does not block re-grading after a port fix. Truncated attempts are
counted as truncated only. A missing or null top-level `finish_reason` falls
back to the first choice's finish reason. `Official AST drift` counts compared
v2 rows whose recorded boolean `official_ast_pass` differs from the fresh AST
verdict. It is independent of the adapted-versus-fresh-AST disagreement counts.

`scripts/summarize_expanded.py` refuses to combine BFCL results graded under
different protocols, within one model or across models.

```sh
python3 -B -m bench.bfcl_regrade TRACE.jsonl MORE-TRACES.jsonl > bfcl-disagreements.md
```

Use the disagreement rows to locate each task and repeat in the source traces.
The published six-model report still contains the historical adapted scores.
WOR-294's six-model re-grade and manual review of disagreements remain open.
Run the six models' local raw traces through `bench.bfcl_regrade` before
reviewing their disagreements.

## Model-free checks

`python3 -B -m unittest discover -s tests -p test_bfcl.py -v` checks all 100
reference answers, corrupt calls, the two score fields in runner JSONL, and the
re-grade command with synthetic traces.

To repeat the independent comparison on eight seeded relevant cases and
additional argument type and value changes, set `BFCL_UPSTREAM_CHECKER` to the
pinned `ast_checker.py` in a local Gorilla checkout and run the same test
command. The comparison checks the source hash before running the upstream
Python checker on decoded calls. It also compares the error labels for parallel
calls to unadvertised tools. `python3 -B -m unittest tests.test_bfcl_relevance`
compares native-message verdicts against the pinned relevance runner, format
helpers, and OpenAI function-calling decoder vendored in
`tests/upstream_bfcl_relevance.py`. Snippet hashes are checked offline. When the
original files are explicitly supplied via `BFCL_UPSTREAM_CHECKER` or the
flat `BFCL_UPSTREAM_EXTRA_DIR`, the tests verify each full source hash before
checking exact source substrings.

The 100 native reference messages produced two differences from the adapted
grader. In `multiple_119`, the AST checker accepts scalar fields inside the
`conditions` dictionaries. In `parallel_multiple_65`, it accepts scalar values
inside `budget`. In both cases the pinned answers encode allowed dictionary
values as lists, which the adapted checker compared directly with the response.
