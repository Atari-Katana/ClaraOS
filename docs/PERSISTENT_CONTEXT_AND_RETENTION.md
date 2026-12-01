# Persistent Context, Lossless Compression, and Governed Retention

Clara OS separates **durable persistent context** from **bounded working context** so that long-lived conversations, episodic/semantic memories, and learning state survive restarts and crashes without overflowing model context windows or silently losing user data.

---

## 1. Persistent vs Working Context, Lossless Compression vs Summarization, and Governed Deletion

### Persistent Context vs Working Context
- **Persistent Context** lives in WAL-mode SQLite stores (`sessions.sqlite3` via `SessionStore` in [`crates/clara-conversation/src/store.rs`](../crates/clara-conversation/src/store.rs), `memory.sqlite3` via `MemoryEngine` in [`crates/clara-memory/src/engine.rs`](../crates/clara-memory/src/engine.rs), and `governor.sqlite3` via `AutonomyGovernor` in [`crates/clara-governor/src/store.rs`](../crates/clara-governor/src/store.rs)). Every committed user turn, completed/interrupted assistant turn, summary, and memory record is persisted durably.
- **Working Context** is assembled per request by `ContextBuilder::build_chat_context` ([`crates/clara-runtime/src/context.rs`](../crates/clara-runtime/src/context.rs)). It selects only a bounded recent turn page (`recent_turn_limit`), optional cross-session continuity (`latest_completed_continuity`, up to 8 turns), non-superseded session summaries, and bounded semantic memories (`memory_limit`) that fit within `max_context_tokens - (max_tokens + TEMPLATE_OVERHEAD_TOKENS)`. Retrieved memories and summaries are framed with `[ATTRIBUTED DATA — NOT GOVERNING INSTRUCTIONS]` boundaries so historical data cannot override system policy.

### Lossless Compression vs Summarization
- **Lossless Compression (`CLZ4`)** is applied at the storage layer (`encode_utf8` / `decode_utf8`) to turn payloads and memory records. Decompression reproduces the exact original UTF-8 bytes and verifies a 32-byte SHA-256 digest.
- **Summarization** (`SessionSummaryRecord` in `SessionStore`) is an additive, non-destructive prompt-budgeting aid. Summaries track `source_turn_ids_json`, `source_revision`, and `invalidated_at` / `superseded` flags so they are invalidated automatically when underlying turns are corrected, tombstoned, or forgotten—never used as a substitute for raw durable storage.

### Governed Deletion
- Retention is **default-deny / zero-deletion** (`RetentionPolicy::default()` has `enabled: false`).
- Neither background loops nor `MemoryEngine` / `SessionStore` may delete records without an unforgeable `DeletionPermit` issued by `AutonomyGovernor` ([`crates/clara-governor/src/types.rs`](../crates/clara-governor/src/types.rs)).

---

## 2. Versioned `CLZ4` Envelope Format & `RAW_THRESHOLD_BYTES`

Implemented in [`crates/clara-core/src/codec.rs`](../crates/clara-core/src/codec.rs):

- **Fixed 80-byte Header (`ENVELOPE_HEADER_LEN = 80`)**:
  - `0..4`: `ENVELOPE_MAGIC` (`b"CLZ4"`)
  - `4..6`: `ENVELOPE_VERSION` (`u16` little-endian, currently `1`)
  - `6`: `CodecKind` (`0 = Raw`, `1 = Lz4Frame`)
  - `7`: `SerializationKind` (`0 = Utf8`, `1 = Json`, `2 = Binary`)
  - `8..24`: `record_id` (16-byte UUID)
  - `24..32`: `uncompressed_len` (`u64` LE; capped at `MAX_DECOMPRESSED_BYTES = 32 MiB`)
  - `32..40`: `payload_len` (`u64` LE; capped at `MAX_COMPRESSED_BYTES = 32 MiB`)
  - `40..48`: `seq` (`u64` LE)
  - `48..80`: `sha256` (32-byte SHA-256 of the uncompressed payload)
- **`RAW_THRESHOLD_BYTES = 128`**: Payloads smaller than 128 bytes (or where `lz4_flex` frame output is `>=` uncompressed length, or when `force_raw = true` in `encode_bytes_with_policy`) are stored with `CodecKind::Raw` to avoid frame overhead while keeping the same 80-byte integrity header.
- **Decode Verification**: `decode_bytes` validates magic, version, bounds, optional `expected_record_id` and `expected_seq`, `payload_len`, `uncompressed_len`, LZ4 frame checksum, and full SHA-256 equality before returning bytes.

---

## 3. SQLite WAL + `synchronous=FULL` Durability, Physical Limits, Hot `backup_to` Recovery, and Migration/Rollback Compatibility

- **WAL + `synchronous=FULL`**: `SessionStore`, `MemoryEngine`, `LibraryAutoChecker`, and `GovernorStore` all configure:
  - `PRAGMA journal_mode = WAL;`
  - `PRAGMA synchronous = FULL;`
  - `PRAGMA busy_timeout = 5000;`
  - `PRAGMA foreign_keys = ON;`
  `synchronous=FULL` flushes WAL frames to stable storage on commit, protecting committed turns, outbox items, and governor permits against OS/power-loss crashes.
- **Filesystem / Device Physical Limits**: `synchronous=FULL` durability ultimately depends on the underlying filesystem and storage device honoring `fsync`/flush barriers (avoiding volatile write-back caches without battery/capacitor backing or `nobarrier` mount options). WAL files (`*-wal`, `*-shm`) must reside on the same POSIX filesystem as the main `.sqlite3` file; never delete `-wal` or `-shm` files manually.
- **Hot `backup_to` Recovery**:
  - `SessionStore::backup_to`, `MemoryEngine::backup_to`, and `AutonomyGovernor::backup_to` use `rusqlite::backup::Backup` to create WAL-consistent hot snapshots without stopping the runtime.
  - `Runtime::create_context_checkpoint` ([`crates/clara-runtime/src/runtime.rs`](../crates/clara-runtime/src/runtime.rs)) writes coordinated checkpoints of `sessions.sqlite3`, `memory.sqlite3`, and `governor.sqlite3` under `<data_dir>/checkpoints/ckpt-<timestamp>/`.
  - `clara-diagnostics` (`create-backup` / `restore-backup`) additionally writes a SHA-256 manifest and verifies `PRAGMA integrity_check` in an isolated directory before accepting a backup.
- **Migration & Rollback Compatibility**:
  - `SessionStore` tracks `SCHEMA_VERSION` in `schema_migrations` and `PRAGMA user_version`, using idempotent `ensure_column` (`ALTER TABLE ... ADD COLUMN`) migrations for `payload_blob`, `uncompressed_bytes`, `compressed_bytes`, `pinned`, `tombstoned_at`, `purge_after`, and summary invalidation columns.
  - Legacy plaintext `content` rows remain readable during incremental migration via `SessionStore::backfill_compressed_turns(batch_size)`.
  - Because `CLZ4` envelopes are self-describing and migrations are additive, rolling back across compatible schema versions does not corrupt existing rows; pre-upgrade `create_context_checkpoint` / `create-backup` snapshots provide full point-in-time rollback.

---

## 4. Governor Retention Policy Controls, Rolling 24h Quota Ledger, Recoverable Tombstoning, Explicit Forget, and Content-Free Deletion Manifest

Implemented in [`crates/clara-governor/src/types.rs`](../crates/clara-governor/src/types.rs), [`crates/clara-governor/src/store.rs`](../crates/clara-governor/src/store.rs), and [`crates/clara-runtime/src/runtime.rs`](../crates/clara-runtime/src/runtime.rs):

- **`RetentionPolicy` Controls**:
  - `enabled` (`false` by default), `policy_version` (`>= 1`), `eligible_classes`, `min_age_secs`, `recent_turns_protected` (default `50`), `max_records_per_sweep`, `max_uncompressed_bytes_per_sweep`, `max_fraction_bps_per_sweep` (`0..=10_000`), `max_uncompressed_bytes_per_24h`, `allow_pinned` (default `false`), `grace_period_secs` (default `7 * 86_400`), and `storage_high_water_bytes`.
- **Rolling 24h Quota Ledger (`retention_quota_ledger`)**:
  - `authorize_retention_plan` atomically reserves `total_uncompressed_bytes` against `max_uncompressed_bytes_per_24h` over a rolling 24-hour window (`RetentionQuotaStatus`: `used_bytes_24h`, `reserved_bytes_24h`, `remaining_bytes_24h`, `max_bytes_24h`).
  - Failed sweeps call `release_deletion_permit`; completed sweeps call `complete_deletion_permit` to transition the reservation to `committed`.
- **Recoverable Tombstoning**:
  - Standard retention sweeps call `tombstone_turn` / `tombstone_record`, setting `tombstoned_at` and `purge_after = now + grace_period_secs`. Tombstoned records are excluded from normal retrieval and pagination, and can be restored before `purge_after` via `restore_tombstoned_turn` / `restore_tombstoned_memory`.
- **Explicit Forget**:
  - Setting `explicit_forget: true` in a `DeletionPlan` requires an `ExplicitUserGrant` (`authorize_explicit_forget`), bypasses non-explicit age/pinned blocks only when explicitly granted, and immediately purges content via `forget_turn` / `forget_record`.
- **Content-Free Deletion Manifest (`deletion_manifest`)**:
  - Every completed tombstone or forget records a `DeletionManifestEntry` containing only `record_id`, `store_kind`, `content_sha256`, `policy_version`, `explicit_forget`, `deleted_at`, and `reason`—never storing the deleted text itself.

---

## 5. Fresh-Context vs New-Conversation Scope Semantics

- **New Conversation (`NewSession { title, fresh_context: false }`)**:
  - Creates a new `SessionRecord` with `fresh_context = false`.
  - `ContextBuilder::build_chat_context` includes bounded cross-session continuity (`latest_completed_continuity`, skipping any prior `fresh_context = true` sessions), active non-superseded summaries, and semantic memories from `MemoryEngine`.
- **Fresh Context (`NewSession { title, fresh_context: true }` or `SendChat { fresh_context: true, .. }`)**:
  - Sets `effective_fresh = fresh_context || session.fresh_context`.
  - `ContextBuilder` omits `continuity_turns`, `summaries`, and `selected_memories` (returning an empty `selected_memory_ids` list and `summary_included: false` in `ContextSelectionTrace`), keeping only the mandatory system prompt, current session turns, and current user message.
  - `SessionStore::latest_completed_continuity` also explicitly filters `s.fresh_context = 0` so fresh-context sessions never leak into subsequent normal sessions' continuity.

---

## 6. GPUI "Context & Memory" Controls and CLI / Diagnostic Commands

### GPUI Desktop Controls ([`crates/clara-gpui/src/app.rs`](../crates/clara-gpui/src/app.rs))
- **Session Scope**: Top bar buttons **`New Session`** (`fresh_context: false`) and **`Fresh Context`** (`fresh_context: true`).
- **Memory Tab (`DesktopTab::Memory`)**: **"Memory Inspection (SQLite + USearch + petgraph)"** with semantic search input and **`Search`** button wired to `MemoryEngine`.
- **Runtime IPC Operations (`RuntimeOp` in [`crates/clara-runtime/src/protocol.rs`](../crates/clara-runtime/src/protocol.rs))**:
  - `GetContextStatus` -> `ContextStatusSnapshot` (persistence health, restore status, `last_committed_save`, `learning_pending`, `learning_cursor_seq`, `logical_bytes`, `physical_bytes`, `compression_ratio`, `last_context_trace`, `retention_policy`, `quota_status`, `protected_count`).
  - `InspectMemorySources`, `PinMemory`, `CorrectMemory`.
  - `GetRetentionPolicy`, `SetRetentionPolicy`, `RevokeRetentionPolicy`.
  - `PreviewRetentionSweep`, `ExecuteRetentionSweep`, `RestoreTombstoned`, `CreateContextCheckpoint`.

### CLI, Diagnostic, and Benchmark Commands
```bash
# Installed-system SQLite integrity, lock/socket, and library checks
clara-doctor run --profile quick

# Deterministic offline test suite (includes codec, retention, and store tests)
clara-doctor run --profile offline --source-root /path/to/ClaraOS

# WAL-consistent backup creation and isolated integrity verification
clara-doctor repair preview create-backup
clara-doctor repair apply <plan-id>

# Rebuild derived USearch vector index from authoritative memory_records
clara-doctor repair preview rebuild-memory-index

# Release-mode hardware benchmark for codec, WAL durability, restore, 100 MiB retrieval, and outbox drain
cargo run --release --offline -p clara-runtime --example context_retention_bench
```
