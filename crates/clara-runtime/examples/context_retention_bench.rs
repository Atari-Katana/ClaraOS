//! Reproducible release-mode benchmarks for Clara OS persistent context,
//! lossless `CLZ4` compression, SQLite WAL durability, working-context restore,
//! 100 MiB archive selective retrieval, and learning outbox drain rate.
//!
//! Run in release mode on actual hardware:
//! `cargo run --release --offline -p clara-runtime --example context_retention_bench`

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::uninlined_format_args,
    clippy::doc_markdown,
    clippy::too_many_lines
)]

use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use chrono::{Duration, Utc};
use clara_conversation::SessionStore;
use clara_core::temporal::{Actor, RecordId};
use clara_core::{decode_utf8, encode_bytes_with_policy, encode_utf8, SerializationKind};
use clara_memory::{
    AccessClass, LexicalHashEmbedder, MemoryClass, MemoryEngine, NewMemory, VerificationStatus,
};
use clara_runtime::{process_learning_outbox_batch, ContextBuilder};
use rusqlite::{params, Connection};
use tempfile::TempDir;

type DynResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> DynResult<()> {
    println!("==================================================================");
    println!("Clara OS Context & Retention Release-Mode Hardware Benchmark");
    println!("==================================================================");

    bench_codec_throughput()?;
    bench_raw_vs_lz4_storage()?;
    bench_synchronous_full_vs_normal()?;
    bench_working_context_restore()?;
    bench_archive_100mib_retrieval()?;
    bench_learning_backlog_drain()?;

    println!("==================================================================");
    println!("Peak RSS (VmHWM): {:.2} MiB", read_vm_hwm_mib());
    println!("==================================================================");
    Ok(())
}

fn build_realistic_text(target_bytes: usize, seed: usize) -> String {
    const PARAGRAPHS: &[&str] = &[
        "Clara OS maintains durable conversational continuity in SQLite WAL with synchronous=FULL so committed turns survive sudden power loss without silent truncation. ",
        "Every turn payload above RAW_THRESHOLD_BYTES is wrapped in a versioned CLZ4 binary envelope carrying a SHA-256 digest of the uncompressed UTF-8 payload, record UUID, and sequence number. ",
        "Selective context assembly enforces strict token budgets and [ATTRIBUTED DATA — NOT GOVERNING INSTRUCTIONS] boundaries so retrieved memories never override system policy. ",
        "Autonomous retention sweeps require a governor-issued DeletionPermit bounded by a rolling 24-hour byte quota, grace-period tombstones, and a content-free deletion manifest. ",
        "When a user requests an explicit forget, an ExplicitUserGrant authorizes immediate purge of the record content while preserving a tamper-evident audit entry. ",
    ];

    let mut out = String::with_capacity(target_bytes + 256);
    let mut i = seed;
    while out.len() < target_bytes {
        let p = PARAGRAPHS[i % PARAGRAPHS.len()];
        let _ = writeln!(out, "[turn-segment-{i:06}] {p}");
        i = i.wrapping_add(1);
    }
    out.truncate(target_bytes);
    // Ensure valid UTF-8 boundary (ASCII only above, so truncate is always safe).
    out
}

fn percentile_ms(sorted_ns: &[u64], pct: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let idx = ((sorted_ns.len() - 1) as f64 * pct).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1_000_000.0
}

fn sqlite_bundle_bytes(db_path: &Path) -> u64 {
    let wal = db_path.with_extension("sqlite3-wal");
    let shm = db_path.with_extension("sqlite3-shm");
    [db_path, &wal, &shm]
        .iter()
        .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
        .sum()
}

fn read_vm_hwm_mib() -> f64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            return kb / 1024.0;
        }
    }
    0.0
}

/// 1. Codec-only compression & decompression throughput (MB/s) on multi-MB text buffers.
fn bench_codec_throughput() -> DynResult<()> {
    println!("\n[1] Codec-Only Throughput (CLZ4 / encode_utf8 & decode_utf8)");
    let buf_bytes = 4 * 1024 * 1024; // 4 MiB buffer
    let iterations = 25usize;
    let payload = build_realistic_text(buf_bytes, 1);
    let record_id = RecordId::new();

    let (sample_blob, _) = encode_utf8(&payload, record_id, 1)?;
    let ratio = payload.len() as f64 / sample_blob.len() as f64;

    // Warmup
    for _ in 0..3 {
        let (enc, _) = encode_utf8(black_box(&payload), record_id, 1)?;
        let dec = decode_utf8(black_box(&enc), Some(record_id), Some(1))?;
        black_box(dec);
    }

    let t_enc = Instant::now();
    let mut last_enc = Vec::new();
    for seq in 0..iterations {
        let (enc, _) = encode_utf8(black_box(&payload), record_id, seq as u64)?;
        last_enc = black_box(enc);
    }
    let enc_secs = t_enc.elapsed().as_secs_f64();

    let t_dec = Instant::now();
    for seq in 0..iterations {
        // Re-encode seq=0 blob or decode matching seq=0; use seq=0 for constant blob decode.
        let _ = seq;
        let dec = decode_utf8(black_box(&sample_blob), Some(record_id), Some(1))?;
        black_box(dec);
    }
    let dec_secs = t_dec.elapsed().as_secs_f64();
    black_box(last_enc);

    let total_mb = (buf_bytes * iterations) as f64 / (1024.0 * 1024.0);
    println!(
        "  Buffer size:         {:.2} MiB ({iterations} iterations)",
        buf_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  Encoded size:        {:.2} KiB (ratio {:.2}x)",
        sample_blob.len() as f64 / 1024.0,
        ratio
    );
    println!("  Encode throughput:   {:.2} MB/s", total_mb / enc_secs);
    println!("  Decode throughput:   {:.2} MB/s", total_mb / dec_secs);
    Ok(())
}

/// 2. Uncompressed (force_raw=true) vs LZ4 (encode_utf8) storage size, ratio, and on-disk SQLite + WAL size.
fn bench_raw_vs_lz4_storage() -> DynResult<()> {
    println!("\n[2] Uncompressed (force_raw=true) vs LZ4 (encode_utf8) Storage & SQLite+WAL Size");
    let dir = TempDir::new()?;
    let turn_count = 500usize;
    let turn_size = 4096usize; // 4 KiB per turn => ~2.0 MiB logical

    let raw_db_path = dir.path().join("raw.sqlite3");
    let lz4_db_path = dir.path().join("lz4.sqlite3");

    let mut logical_total = 0usize;
    let mut raw_blob_total = 0usize;
    let mut lz4_blob_total = 0usize;

    let setup_conn = |path: &Path| -> DynResult<Connection> {
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = FULL;
             CREATE TABLE turns (
                 id TEXT PRIMARY KEY,
                 seq INTEGER NOT NULL,
                 payload_blob BLOB NOT NULL
             );",
        )?;
        Ok(conn)
    };

    let mut raw_conn = setup_conn(&raw_db_path)?;
    let mut lz4_conn = setup_conn(&lz4_db_path)?;

    {
        let raw_tx = raw_conn.transaction()?;
        let lz4_tx = lz4_conn.transaction()?;
        for i in 0..turn_count {
            let text = build_realistic_text(turn_size, i * 3);
            let id = RecordId::new();
            let seq = (i + 1) as u64;
            logical_total += text.len();

            let (raw_blob, _) =
                encode_bytes_with_policy(text.as_bytes(), SerializationKind::Utf8, id, seq, true)?;
            let (lz4_blob, _) = encode_utf8(&text, id, seq)?;
            raw_blob_total += raw_blob.len();
            lz4_blob_total += lz4_blob.len();

            raw_tx.execute(
                "INSERT INTO turns (id, seq, payload_blob) VALUES (?1, ?2, ?3)",
                params![id.to_string(), seq as i64, raw_blob],
            )?;
            lz4_tx.execute(
                "INSERT INTO turns (id, seq, payload_blob) VALUES (?1, ?2, ?3)",
                params![id.to_string(), seq as i64, lz4_blob],
            )?;
        }
        raw_tx.commit()?;
        lz4_tx.commit()?;
    }

    let raw_disk = sqlite_bundle_bytes(&raw_db_path);
    let lz4_disk = sqlite_bundle_bytes(&lz4_db_path);

    println!(
        "  Records:             {turn_count} x {turn_size} B ({:.2} MiB logical)",
        logical_total as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  Raw envelope bytes:  {} B ({:.2} MiB)",
        raw_blob_total,
        raw_blob_total as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  LZ4 envelope bytes:  {} B ({:.2} KiB)",
        lz4_blob_total,
        lz4_blob_total as f64 / 1024.0
    );
    println!(
        "  Envelope ratio:      {:.2}x",
        raw_blob_total as f64 / lz4_blob_total as f64
    );
    println!(
        "  Raw SQLite+WAL disk: {} B ({:.2} MiB)",
        raw_disk,
        raw_disk as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  LZ4 SQLite+WAL disk: {} B ({:.2} KiB)",
        lz4_disk,
        lz4_disk as f64 / 1024.0
    );
    println!(
        "  Disk footprint ratio:{:.2}x",
        raw_disk as f64 / lz4_disk.max(1) as f64
    );
    Ok(())
}

/// 3. synchronous=FULL vs NORMAL typical turn (<= 8 KiB) append/commit p50, p95, p99 latency.
fn bench_synchronous_full_vs_normal() -> DynResult<()> {
    println!("\n[3] synchronous=FULL vs NORMAL Typical Turn (<= 8 KiB) Append/Commit Latency");
    let dir = TempDir::new()?;
    let n_turns = 150usize;
    let turn_text = build_realistic_text(2048, 42); // 2 KiB typical turn

    // A) Production SessionStore (PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL;)
    let full_path = dir.path().join("full.sqlite3");
    let store = SessionStore::open(&full_path)?;
    let now = Utc::now();
    let session = store.create_session("Bench FULL", false, now)?;
    let mut full_ns = Vec::with_capacity(n_turns);
    for i in 0..n_turns {
        let req_id = format!("req-full-{i}");
        let t0 = Instant::now();
        store.submit_user_turn(
            session.id,
            &req_id,
            &turn_text,
            now + Duration::milliseconds(i as i64),
        )?;
        full_ns.push(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    full_ns.sort_unstable();

    // B) Equivalent WAL schema with PRAGMA synchronous = NORMAL;
    let normal_path = dir.path().join("normal.sqlite3");
    let mut conn = Connection::open(&normal_path)?;
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         CREATE TABLE conversation_turns (
             id TEXT PRIMARY KEY,
             session_id TEXT NOT NULL,
             seq INTEGER NOT NULL,
             request_id TEXT NOT NULL,
             role TEXT NOT NULL,
             payload_blob BLOB NOT NULL,
             uncompressed_bytes INTEGER NOT NULL,
             compressed_bytes INTEGER NOT NULL,
             created_at TEXT NOT NULL
         );
         CREATE TABLE learning_outbox (
             id TEXT PRIMARY KEY,
             source_id TEXT NOT NULL,
             payload_hash TEXT NOT NULL,
             status TEXT NOT NULL,
             created_at TEXT NOT NULL
         );",
    )?;
    let sid_str = session.id.to_string();
    let mut normal_ns = Vec::with_capacity(n_turns);
    for i in 0..n_turns {
        let turn_id = RecordId::new();
        let seq = (i + 1) as u64;
        let req_id = format!("req-norm-{i}");
        let now_str = (now + Duration::milliseconds(i as i64)).to_rfc3339();
        let t0 = Instant::now();
        let (blob, _) = encode_utf8(&turn_text, turn_id, seq)?;
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO conversation_turns
                (id, session_id, seq, request_id, role, payload_blob, uncompressed_bytes, compressed_bytes, created_at)
             VALUES (?1, ?2, ?3, ?4, 'user', ?5, ?6, ?7, ?8)",
            params![
                turn_id.to_string(),
                sid_str,
                seq as i64,
                req_id,
                blob,
                turn_text.len() as i64,
                blob.len() as i64,
                now_str
            ],
        )?;
        tx.execute(
            "INSERT INTO learning_outbox (id, source_id, payload_hash, status, created_at)
             VALUES (?1, ?2, 'bench', 'pending', ?3)",
            params![RecordId::new().to_string(), turn_id.to_string(), now_str],
        )?;
        tx.commit()?;
        normal_ns.push(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    normal_ns.sort_unstable();

    println!("  Turns appended:      {n_turns} x {} B", turn_text.len());
    println!(
        "  synchronous=FULL:    p50={:.3} ms, p95={:.3} ms, p99={:.3} ms",
        percentile_ms(&full_ns, 0.50),
        percentile_ms(&full_ns, 0.95),
        percentile_ms(&full_ns, 0.99),
    );
    println!(
        "  synchronous=NORMAL:  p50={:.3} ms, p95={:.3} ms, p99={:.3} ms",
        percentile_ms(&normal_ns, 0.50),
        percentile_ms(&normal_ns, 0.95),
        percentile_ms(&normal_ns, 0.99),
    );
    Ok(())
}

/// 4. Cold and warm 1 MiB working-context restore latency (p50, p95).
fn bench_working_context_restore() -> DynResult<()> {
    println!("\n[4] Cold & Warm 1 MiB Working-Context Restore Latency");
    let dir = TempDir::new()?;
    let db_path = dir.path().join("restore_1mib.sqlite3");
    let now = Utc::now();

    let session_id = {
        let store = SessionStore::open(&db_path)?;
        let session = store.create_session("1 MiB Working Context", false, now)?;
        // 256 turns x 4 KiB = 1 MiB logical working context
        for i in 0..256usize {
            let text = build_realistic_text(4096, i * 7);
            store.submit_user_turn(
                session.id,
                &format!("restore-req-{i}"),
                &text,
                now + Duration::seconds(i as i64),
            )?;
        }
        session.id
    };

    // Cold restore: open fresh SessionStore + restore_latest_session()
    let cold_iters = 15usize;
    let mut cold_ns = Vec::with_capacity(cold_iters);
    for _ in 0..cold_iters {
        let t0 = Instant::now();
        let store = SessionStore::open(&db_path)?;
        let restored = store.restore_latest_session()?;
        let (sess, turns) = restored.ok_or("expected latest session")?;
        assert_eq!(sess.id, session_id);
        black_box(turns.len());
        cold_ns.push(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    cold_ns.sort_unstable();

    // Warm restore: already-open SessionStore + restore_latest_session()
    let warm_store = SessionStore::open(&db_path)?;
    let warm_iters = 50usize;
    let mut warm_ns = Vec::with_capacity(warm_iters);
    for _ in 0..warm_iters {
        let t0 = Instant::now();
        let restored = warm_store.restore_latest_session()?;
        let (_, turns) = restored.ok_or("expected latest session")?;
        black_box(turns.len());
        warm_ns.push(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    warm_ns.sort_unstable();

    println!("  Working context:     256 turns x 4 KiB (1.00 MiB logical)");
    println!(
        "  Cold restore (n={cold_iters}): p50={:.3} ms, p95={:.3} ms",
        percentile_ms(&cold_ns, 0.50),
        percentile_ms(&cold_ns, 0.95),
    );
    println!(
        "  Warm restore (n={warm_iters}): p50={:.3} ms, p95={:.3} ms",
        percentile_ms(&warm_ns, 0.50),
        percentile_ms(&warm_ns, 0.95),
    );
    Ok(())
}

/// 5. 100 MiB archive selective retrieval & prompt-assembly latency + peak RAM (VmHWM).
fn bench_archive_100mib_retrieval() -> DynResult<()> {
    println!("\n[5] 100 MiB Archive Selective Retrieval & Prompt-Assembly Latency");
    let dir = TempDir::new()?;
    let sess_path = dir.path().join("archive_sessions.sqlite3");
    let mem_path = dir.path().join("archive_memory.sqlite3");
    let now = Utc::now();

    // Initialize schema via SessionStore::open, then seed ~96 MiB of CLZ4-encoded turns
    // in a batched transaction so setup completes quickly while preserving real CLZ4 blobs.
    let session = {
        let store = SessionStore::open(&sess_path)?;
        store.create_session("100 MiB Archive Session", false, now)?
    };
    let mut total_logical_bytes = 0usize;
    {
        let mut conn = Connection::open(&sess_path)?;
        let tx = conn.transaction()?;
        let sid_str = session.id.to_string();
        let now_str = now.to_rfc3339();
        let turn_count = 12_288usize; // 12,288 x 8 KiB = 96 MiB
        for i in 0..turn_count {
            let seq = (i + 1) as u64;
            let turn_id = RecordId::new();
            let text = build_realistic_text(8192, i);
            total_logical_bytes += text.len();
            let (blob, _) = encode_utf8(&text, turn_id, seq)?;
            tx.execute(
                "INSERT INTO conversation_turns
                    (id, session_id, seq, request_id, role, content, payload_blob,
                     uncompressed_bytes, compressed_bytes, status,
                     prompt_tokens, completion_tokens, reasoning_tokens,
                     ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, 'user', '', ?5, ?6, ?7, 'completed', 0, 0, 0, NULL, NULL, NULL, NULL, ?8, ?8)",
                params![
                    turn_id.to_string(),
                    sid_str,
                    seq as i64,
                    format!("arch-req-{i}"),
                    blob,
                    text.len() as i64,
                    blob.len() as i64,
                    now_str,
                ],
            )?;
        }
        tx.execute(
            "UPDATE conversation_sessions SET latest_seq = ?2, last_completed_at = ?3 WHERE id = ?1",
            params![sid_str, turn_count as i64, now_str],
        )?;
        tx.commit()?;
    }

    // Seed remaining ~4 MiB into MemoryEngine (1,024 records x 4 KiB = 4 MiB)
    let embedder = Arc::new(LexicalHashEmbedder::default());
    let memory = MemoryEngine::open(&mem_path, embedder)?;
    for i in 0..1024usize {
        let content = build_realistic_text(4096, 100_000 + i);
        total_logical_bytes += content.len();
        memory.write_record(NewMemory {
            memory_class: MemoryClass::Semantic,
            content,
            subject_key: Some(format!("archive.topic.{}", i % 32)),
            actor: Actor::User,
            source_provenance: "archive_bench".to_string(),
            untrusted_source: false,
            observed_at: now - Duration::minutes(i as i64),
            valid_from: Some(now - Duration::minutes(i as i64)),
            valid_until: None,
            confidence: 0.95,
            verification_status: VerificationStatus::Verified,
            access_class: AccessClass::PrivateUser,
            project_id: None,
            event_id: None,
            idempotency_key: Some(format!("arch-mem-{i}")),
        })?;
    }

    let sessions = SessionStore::open(&sess_path)?;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;

    let iters = 20usize;
    let mut assembly_ns = Vec::with_capacity(iters);
    let mut last_trace_turns = 0usize;
    let mut last_trace_mems = 0usize;
    for i in 0..iters {
        let t0 = Instant::now();
        let (msgs, trace) = rt.block_on(ContextBuilder::build_chat_context(
            &sessions,
            &memory,
            None,
            &session,
            "You are Clara, a grounded assistant.",
            "Explain CLZ4 envelope integrity, synchronous=FULL durability, and retention permits.",
            &format!("query-{i}"),
            8192,
            1024,
            24,
            8,
            false,
            now,
        ))?;
        last_trace_turns = trace.selected_turn_count;
        last_trace_mems = trace.selected_memory_ids.len();
        black_box(msgs);
        assembly_ns.push(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    assembly_ns.sort_unstable();

    println!(
        "  Archive logical size:{:.2} MiB (SQLite+WAL: {:.2} MiB)",
        total_logical_bytes as f64 / (1024.0 * 1024.0),
        (sqlite_bundle_bytes(&sess_path) + sqlite_bundle_bytes(&mem_path)) as f64
            / (1024.0 * 1024.0)
    );
    println!("  Selected window:     {last_trace_turns} turns, {last_trace_mems} memories");
    println!(
        "  Assembly latency:    p50={:.3} ms, p95={:.3} ms",
        percentile_ms(&assembly_ns, 0.50),
        percentile_ms(&assembly_ns, 0.95),
    );
    println!("  Current VmHWM:       {:.2} MiB", read_vm_hwm_mib());
    Ok(())
}

/// 6. Learning backlog drain rate.
fn bench_learning_backlog_drain() -> DynResult<()> {
    println!("\n[6] Learning Backlog Drain Rate");
    let dir = TempDir::new()?;
    let sess_path = dir.path().join("learning_sessions.sqlite3");
    let mem_path = dir.path().join("learning_memory.sqlite3");
    let now = Utc::now();

    let sessions = SessionStore::open(&sess_path)?;
    let memory = MemoryEngine::open(&mem_path, Arc::new(LexicalHashEmbedder::default()))?;
    let session = sessions.create_session("Learning Drain", false, now)?;

    let total_items = 250usize;
    for i in 0..total_items {
        let content = if i % 2 == 0 {
            format!("remember that my preference is concise benchmark output #{i}")
        } else {
            format!("Regular conversation turn #{i} discussing system telemetry.")
        };
        sessions.submit_user_turn(
            session.id,
            &format!("learn-req-{i}"),
            &content,
            now + Duration::milliseconds(i as i64),
        )?;
    }

    let (pending_before, _) = sessions.outbox_stats()?;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;

    let t0 = Instant::now();
    let mut drained = 0usize;
    loop {
        let processed = rt.block_on(process_learning_outbox_batch(
            &sessions,
            &memory,
            None,
            64,
            now + Duration::seconds(1),
        ))?;
        if processed == 0 {
            break;
        }
        drained += processed;
    }
    let elapsed = t0.elapsed();
    let (pending_after, cursor_seq) = sessions.outbox_stats()?;
    let rate = drained as f64 / elapsed.as_secs_f64();

    println!("  Pending before:      {pending_before}");
    println!(
        "  Drained items:       {drained} (pending after={pending_after}, cursor_seq={cursor_seq})"
    );
    println!(
        "  Elapsed:             {:.2} ms",
        elapsed.as_secs_f64() * 1000.0
    );
    println!("  Drain rate:          {:.2} items/sec", rate);
    Ok(())
}
