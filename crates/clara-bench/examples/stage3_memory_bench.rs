//! Stage 3 Memory Engine Benchmark Suite (Amendment 002 Section E).
//!
//! Benchmarks write throughput, p50/p95/p99 retrieval latency, precision/recall@5
//! on a labeled corpus, reindexing speed, consolidation, and storage growth at
//! 1,000 and 10,000 records.

use std::sync::Arc;
use std::time::Instant;

use chrono::Utc;
use clara_core::temporal::Actor;
use clara_memory::{
    AccessClass, EmbeddingProvider, LexicalHashEmbedder, MemoryClass, MemoryEngine, NewMemory,
    VerificationStatus,
};
use tempfile::TempDir;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[allow(clippy::too_many_lines)]
fn bench_scale(scale: usize) {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join(format!("mem_{scale}.sqlite3"));
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(LexicalHashEmbedder::default());
    let engine = MemoryEngine::open(&db_path, embedder).unwrap();
    let now = Utc::now();

    // Labeled topics for precision/recall@5 evaluation
    let topics = [
        (
            "rust_memory",
            "Rust ownership borrowing lifetime memory safety",
        ),
        (
            "dreadnought_cuda",
            "Dreadnought CUDA PTX kernel speculative decoding",
        ),
        (
            "temporal_uto",
            "Unified Temporal Orchestrator calendar routine recurrence",
        ),
        (
            "sandbox_bwrap",
            "Bubblewrap seccomp cgroups Linux namespace isolation",
        ),
        (
            "observatory_audit",
            "Emergence Observatory append-only attribution tamper",
        ),
    ];

    let write_start = Instant::now();
    for i in 0..scale {
        let (subj, base) = topics[i % topics.len()];
        let class = if i % 10 == 0 {
            MemoryClass::Working
        } else {
            MemoryClass::Semantic
        };
        engine
            .write_record(NewMemory {
                memory_class: class,
                content: format!("{base} record_index={i} domain_tag={subj}"),
                subject_key: Some(format!("{subj}_{i}")),
                actor: Actor::Clara,
                source_provenance: "stage3_bench".to_string(),
                untrusted_source: false,
                observed_at: now,
                valid_from: None,
                valid_until: None,
                confidence: 0.9,
                verification_status: VerificationStatus::Verified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: None,
            })
            .unwrap();
    }
    let write_secs = write_start.elapsed().as_secs_f64();
    #[allow(clippy::cast_precision_loss)]
    let write_rps = scale as f64 / write_secs;

    // Retrieval latency + precision@5 on 50 queries
    let mut search_ms = Vec::with_capacity(50);
    let mut precision_sum = 0.0f64;
    for q in 0..50 {
        let (expected_subj, query_text) = topics[q % topics.len()];
        let t0 = Instant::now();
        let hits = engine
            .search_semantic(query_text, 5, AccessClass::Internal, false, None)
            .unwrap();
        search_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let relevant = hits
            .iter()
            .filter(|h| {
                h.record
                    .subject_key
                    .as_deref()
                    .is_some_and(|s| s.starts_with(expected_subj))
            })
            .count();
        #[allow(clippy::cast_precision_loss)]
        {
            precision_sum += relevant as f64 / 5.0;
        }
    }
    search_ms.sort_by(f64::total_cmp);
    let precision_at_5 = precision_sum / 50.0;

    // Consolidation timing (up to 100 working items)
    let cons_t0 = Instant::now();
    let _ = engine.consolidate_working_memories(100, None).unwrap();
    let cons_ms = cons_t0.elapsed().as_secs_f64() * 1000.0;

    // Reindex timing
    let reidx_t0 = Instant::now();
    let reindexed = engine.reindex_vectors().unwrap();
    let reidx_ms = reidx_t0.elapsed().as_secs_f64() * 1000.0;

    let db_bytes = std::fs::metadata(&db_path).map_or(0, |m| m.len());

    println!("=== Scale: {scale} records ===");
    println!("  write_throughput: {write_rps:.1} rec/s ({write_secs:.2}s total)");
    println!(
        "  search_latency_ms: p50={:.3}, p95={:.3}, p99={:.3}",
        percentile(&search_ms, 0.50),
        percentile(&search_ms, 0.95),
        percentile(&search_ms, 0.99)
    );
    println!("  precision_at_5 (labeled 5-topic corpus): {precision_at_5:.3}");
    println!("  consolidation_100_ms: {cons_ms:.2}");
    println!("  reindex_ms ({reindexed} vectors): {reidx_ms:.2}");
    println!("  sqlite_db_bytes: {db_bytes}");
}

fn main() {
    bench_scale(1_000);
    bench_scale(10_000);
}
