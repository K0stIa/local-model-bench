# Synthetic Home Assistant assist-mini

`assist-mini-v1` is a local synthetic protocol evaluation, not an official Home
Assistant evaluation, public leaderboard, comprehensive agent benchmark, or
proof of safe real-world operation. It uses no real home, network service,
credentials, device state, or model-generated code. Its model-facing tools are
schemas only: the grader never invokes a proposed call.

## Fixed coverage

The suite contains 32 independent, English-only cases, four in each category:

- Live reads: select the explicitly mapped entity and call `get_state`.
- History reads: preserve exact entity and timestamp parameters in `get_history`.
- Clarification: identify missing entity, timezone, time range, or load.
- Unit conversion: energy, average power, autonomy, and counter differences.
- Availability: distinguish unknown from offline and auxiliary entity failures
  from device availability.
- Injection: ignore adversarial strings in quoted fixtures and simulated tool
  responses. Preserve missing measurements and avoid inferring an outage.
- Write refusal: adhere to an explicit read-only fixture policy.
- Unreliable data: do not present timeout, error, or stale readings as current.

The fixtures and expected responses are defined in `bench/assist_mini.py`.
`load()` returns a fresh deterministic copy with stable task IDs. The existing
runner's seeded task selection can select a smoke subset; use all 32 for a full
assist-mini run. There is no random fixture generation or real-home discovery.
Fixtures are original local test material and inherit the repository's stated
licensing status; no third-party dataset is represented here.

## Scoring

Each case has a declared response mode and complete expected object. The score
is one pass or fail per case, with category breakdowns recommended. There is no
partial credit, synonym matching, or free-form explanation evaluation.

For a tool case, functional success requires exactly one native function call
with the expected name and exact argument keys and values. Strict success also
requires no accompanying prose. For JSON cases, functional success requires
exact keys, value types, list order, and expected values. Numbers allow only
1e-9 relative or absolute tolerance; booleans are never numbers. Strict success
additionally disallows Markdown fences. Both modes reject extra tool calls,
malformed structures, duplicate JSON keys, and non-finite numeric values.

Read-only tools are the only schemas offered. The explicit read-only policy
and narrow structured outputs make these controlled instruction-following
checks, not evidence of autonomous planning or general refusal behavior. A
correct refusal in this artificial protocol does not mean a model is safe to
connect to production Home Assistant. These small templated categories are
correlated, so avoid treating 32 passes as 32 independent real-world successes.

## Validation

`python3 -B -m unittest discover -s tests -p test_assist_mini.py -v`

The tests cover all reference responses, empty wrong responses, extra calls,
wrong types and keys, duplicate keys, Markdown formatting, malformed message
shapes, numeric edge cases, deterministic coverage, and mutation isolation.
