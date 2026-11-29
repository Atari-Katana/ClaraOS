# ClaraOS Diagnostics, Acceptance Testing, Maintenance, and Repair

ClaraOS provides a unified Rust diagnostics, acceptance-testing, and bounded-repair engine in [`crates/clara-diagnostics`](../crates/clara-diagnostics/Cargo.toml), exposed through:

1. **`clara-doctor` CLI** — stable-toolchain command-line runner for installed-system checks, source validation, repairs, and report export.
2. **Maintenance & Repair page** in `clara-gpui` — wired directly to the same `clara-diagnostics` check registry, outcome rules, repair engine, and durable history store.

---

## 1. Profiles and Scope

| Profile | Purpose | Requirements & Limits |
| :--- | :--- | :--- |
| `quick` (**Quick Check**) | Installed-system health: config validation, paths, SQLite integrity (`quick_check`), runtime lock/sock inspection, local backend `/health`, library status, diagnostics store | Works **without** a source checkout or Rust toolchain; no build, repair, or model load |
| `offline` (**Offline Tests**) | Deterministic Rust unit, integration, storage, protocol-fixture, failure-injection, and GUI-controller tests | Requires resolved source root and Rust toolchains (`stable` + `nightly` for `clara-gpui`); no live model or internet required |
| `full` (**Run Full Test**) | Installed checks + all offline source checks + `conversation_bench` + live model checks (`INF-LIVE`, `BUR-LIVE`, `COG-LIVE`) + `GUI-HEADLESS` + `GUI-DISPLAY` | Missing source, toolchain, `CLARA_TEST_MODEL`, or Wayland/X11 display marks the affected checks `BLOCKED` and the run aggregate `Incomplete` (never `Passed`) |
| `performance` (**Performance**) | `conversation_bench` and matched throughput/latency checks | Deterministic fixture metrics are labelled `Deterministic`; live-model throughput is labelled `Live` |
| `endurance` (**Endurance**) | Bounded repeated workload runs (`--duration <secs>`) | Explicitly user-selected; never launched silently from `full` |
| `selected` / `rerun` | Run a declared subset of check IDs or rerun failed/blocked/incomplete checks from a prior run | Preserves original run records; creates a new linked run |

---

## 2. Outcomes, Aggregate Rules, and CLI Exit Codes

### Check Outcomes
- `PASS`: Check executed, all assertions succeeded, and required evidence was captured.
- `FAIL`: An observed product or assertion check failed.
- `WARNING`: Non-fatal advisory condition.
- `BLOCKED`: Required dependency, source checkout, toolchain, `CLARA_TEST_MODEL`, display, or prerequisite failed/absent.
- `NOT_APPLICABLE`: Explicitly disabled optional capability with a recorded reason.
- `NOT_RUN`: Planned check did not execute.
- `CANCELLED`: Cancelled by user or shutdown; never converted to `PASS`.
- `TIMED_OUT`: Exceeded check timeout; child process tree terminated.
- `ERROR`: Harness execution or report-persistence failure.

### Run Aggregate & `clara-doctor` Exit Codes
| Aggregate | Meaning | `clara-doctor` Exit Code |
| :--- | :--- | :---: |
| `Passed` | All planned checks `PASS` (or explicitly `NOT_APPLICABLE`) | `0` |
| `PassedWithWarnings` | All required checks `PASS`, with one or more `WARNING`s | `0` |
| `Failed` | One or more `FAIL` or `ERROR` outcomes | `1` |
| `Incomplete` | One or more `BLOCKED` or `NOT_RUN` checks (or empty selection / missing prerequisite) | `2` |
| `Cancelled` | Run cancelled or `TIMED_OUT` | `3` |

---

## 3. CLI Commands (`clara-doctor`)

```bash
# List checks in a profile or print the full 20-subsystem coverage manifest
clara-doctor list --profile full
clara-doctor list --manifest

# Installed-system diagnostics (no source checkout required)
clara-doctor run --profile quick

# Offline deterministic source validation
clara-doctor run --profile offline --source-root /path/to/ClaraOS

# Full test suite (marks missing live prerequisites BLOCKED -> exit 2)
clara-doctor run --profile full --source-root /path/to/ClaraOS

# Rerun failed checks from a previous run
clara-doctor rerun --run-id <run-id> --failed

# Repairs
clara-doctor repair list
clara-doctor repair preview create-backup
clara-doctor repair apply <plan-id>

# Export reports (redacted)
clara-doctor export <run-id> --format markdown
clara-doctor export <run-id> --format json
clara-doctor export <run-id> --format junit
```

---

## 4. Storage, Backups, and Privacy

- **Report & History Location**: `<CLARA_STATE_HOME>/clara-os/diagnostics/` (`diagnostics.sqlite3`, append-only `events.jsonl`, and atomic `reports/<run_id>.json`). Kept outside `~/claraos/library` so diagnostic artifacts never pollute `LibraryAutoChecker`.
- **SQLite Backups (`repair.backup.create_verify`)**: Uses `rusqlite::backup::Backup` (WAL-consistent), writes a SHA-256 manifest, and verifies the backup by opening and running `PRAGMA integrity_check` in an isolated restore directory.
- **Redaction**: Tokens, credentials, and sensitive environment variables are redacted before persisting or exporting reports.

---

## 5. Implemented Maintenance & Repair Actions

1. `validate-config` — Validates `clara.toml` before applying; preserves malformed originals and rolls back on failure.
2. `create-backup` — Creates WAL-consistent SQLite/config snapshots + SHA-256 manifest and verifies isolated restore.
3. `rebuild-memory-index` — Rebuilds derived `USearch` vector index from authoritative `memory_records` and verifies counts.
4. `rescan-library` — Runs `LibraryAutoChecker::scan_and_ingest` and reports added/updated/skipped/error counts without duplicating memories.
5. `diagnose-locks` — Non-destructively inspects `runtime.lock` and `runtime.sock` ownership/liveness without breaking locks or deleting WAL/SHM files.
6. `restore-backup` — Restores a verified version/backup with target-hash conflict detection and current-content preservation.
7. `prepare-code-repair` — Produces an inspectable `Pending` repair-task handoff artifact with failing evidence and affected source paths.

---

## 6. Adding a New Check

1. Add a `CheckDefinition` entry in [`crates/clara-diagnostics/src/registry.rs`](../crates/clara-diagnostics/src/registry.rs) under the appropriate `SubsystemPrefix` (`CORE`..`MAINT`), declaring `profiles`, `depends_on`, `timeout_secs`, `expected_assertions`, and `evidence_requirements`.
2. Implement its execution arm in [`crates/clara-diagnostics/src/runner.rs`](../crates/clara-diagnostics/src/runner.rs) returning a `CheckResult` with explicit `CheckOutcome`, `EvidenceKind`, observed/expected strings, and redacted output.
3. Both `clara-doctor` and the `clara-gpui` **Maintenance & Repair** page pick it up automatically from `coverage_manifest()`.
