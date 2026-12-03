# Truth Guard: Enforcement Boundary

Implementation: [`crates/clara-core/src/truth_guard.rs`](../crates/clara-core/src/truth_guard.rs)
Diagnostics check: `CORE-TRUTH-GUARD`

## Purpose

The truth guard prevents a model or tool from *asserting* an operational outcome that the
runtime did not actually observe. It is a narrow, deterministic check on structured status
statements, not a general-purpose hallucination filter.

## Enforced paths

A statement is allowed only when it is byte-for-byte identical to a canonical entry that the
application registered for the current operation attempt. Guarded channels include:

- `RuntimeEvent::OperationalStatus` emitted by the runtime
- guarded workspace writes (`run_governed_workspace_write`)
- sandbox command/status results (`run_sandboxed_command` and related paths)

Enforcement properties:

- **Exact match** — no normalization, case folding, whitespace trimming, or semantic matching.
- **Scope bound** — `StatusScope` covers `session_id`, `request_id`, `operation`, `target`, and
  `attempt`; a status approved for one attempt cannot be reused for another.
- **Bounded** — each statement is at most `MAX_STATUS_BYTES` (4096); each `ApprovedStatusSet`
  holds at most 32 entries and 32 KiB total.
- **No model inference** — no LLM call, embedding, network access, or database lookup.
- Unmatched, empty, oversized, or out-of-scope candidates are replaced with
  `UNVERIFIED_STATUS`.

## Non-enforced paths

Free-form assistant chat/LLM prose is **not** post-filtered. The guard does not inspect
ordinary `ChatDelta` / `ChatCompleted` text, streamed tokens, or model-authored summaries.
`TRUTH_RULES` is injected once into assembled system prompts as a prompt-level mitigation; it
reduces but cannot guarantee accurate prose.

## ApprovedStatusSet and StatusScope

`ApprovedStatusSet` is application-owned and deliberately does not implement `Deserialize`, so
model output, user text, or tool stdout cannot construct it. Trusted runtime code inserts
canonical strings with `insert_canonical`, binding the set to a `StatusScope`. `guard_scoped`
rejects any scope mismatch before looking at the candidate, then requires an exact set member.

## Metrics

`StatusGuardMetrics` records `allowed`, each blocked outcome, and cumulative lookup time.
`snapshot()` reads each counter independently with `Relaxed` ordering; it is a best-effort
point-in-time view, not a linearizable snapshot, so totals can be slightly skewed under
concurrent updates. Use it for observability, not correctness decisions.

## Operational guidance

- Treat free-form chat claims about files, commands, tests, or system state as unverified.
- Require evidence from a guarded structured status, tool result, or other trusted record
  before repeating a claim as fact.
- When adding a new status channel, route it through `ApprovedStatusSet::guard_scoped` rather
  than formatting prose directly.
- The `CORE-TRUTH-GUARD` diagnostic verifies prompt-rule injection and status-guard
  bounds/scope isolation. It does not (and cannot) prove that chat prose is truthful.
