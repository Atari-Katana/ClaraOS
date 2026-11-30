use std::sync::Arc;

use chrono::Utc;
use clara_core::temporal::Actor;
use clara_memory::{
    AccessClass, LexicalHashEmbedder, MemoryClass, MemoryEngine, NewMemory, VerificationStatus,
};
use criterion::{criterion_group, criterion_main, Criterion};

fn bench_engram_lookup(c: &mut Criterion) {
    let embedder = Arc::new(LexicalHashEmbedder::default());
    let engine = MemoryEngine::open_in_memory(embedder).expect("open_in_memory");

    let mut first_id = None;
    for i in 0..64 {
        let rec = engine
            .write_record(NewMemory {
                memory_class: MemoryClass::Semantic,
                content: format!("Clara OS memory record {i} about Rust inference and scheduling"),
                subject_key: Some(format!("topic-{i}")),
                actor: Actor::Clara,
                source_provenance: "bench".to_string(),
                untrusted_source: false,
                observed_at: Utc::now(),
                valid_from: None,
                valid_until: None,
                confidence: 0.95,
                verification_status: VerificationStatus::Verified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: None,
            })
            .expect("insert_memory");
        if first_id.is_none() {
            first_id = Some(rec.id);
        }
    }
    let lookup_id = first_id.expect("first_id");

    c.bench_function("memory_hot_record_lookup", |b| {
        b.iter(|| {
            let rec = engine.get_record(lookup_id).expect("get_record");
            std::hint::black_box(rec);
        });
    });

    c.bench_function("memory_semantic_vector_retrieval", |b| {
        b.iter(|| {
            let hits = engine
                .search_semantic("Rust inference scheduling", 5, AccessClass::Internal, false, None)
                .expect("search_semantic");
            std::hint::black_box(hits);
        });
    });
}

criterion_group!(benches, bench_engram_lookup);
criterion_main!(benches);
