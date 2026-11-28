//! Stage 1 benchmarks: supervisor dispatch latency/throughput, checkpoint writes,
//! and restart recovery.

use std::sync::Arc;

use chrono::Utc;
use clara_core::temporal::RecordId;
use clara_supervisor::{
    EnqueueOutcome, EventPriority, EventStatus, ResourceQuota, Supervisor, SupervisorStore,
};
use criterion::{black_box, criterion_group, criterion_main, Criterion};
use tempfile::TempDir;

fn bench_supervisor_dispatch_and_checkpoints(c: &mut Criterion) {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("bench_supervisor.sqlite3");
    let store = Arc::new(SupervisorStore::open(&db_path).unwrap());
    let (sup, _) = Supervisor::start(store.clone(), ResourceQuota::default()).unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let now = Utc::now();

    c.bench_function("stage1_enqueue_claim_complete", |b| {
        b.iter(|| {
            rt.block_on(async {
                let EnqueueOutcome::Enqueued(id) = sup
                    .submit_event("bench_ev", EventPriority::Normal, None, "{}", now)
                    .await
                    .unwrap()
                else {
                    unreachable!();
                };
                let (ev, permit) = sup.try_claim_next(now).await.unwrap().unwrap();
                debug_assert_eq!(ev.id, id);
                sup.complete_event(ev.id, permit).await.unwrap();
            });
        });
    });

    let work_id = RecordId::new();
    c.bench_function("stage1_checkpoint_write", |b| {
        let mut step = 0u32;
        b.iter(|| {
            step = step.wrapping_add(1);
            store
                .save_checkpoint(work_id, step, r#"{"step":"active"}"#, now)
                .unwrap();
        });
    });

    // Benchmark restart recovery with 100 in-flight events + 100 checkpoints.
    c.bench_function("stage1_restart_recovery_100_inflight", |b| {
        let rec_tmp = TempDir::new().unwrap();
        let rec_db = rec_tmp.path().join("recovery.sqlite3");
        {
            let s = SupervisorStore::open(&rec_db).unwrap();
            for i in 0..100 {
                let EnqueueOutcome::Enqueued(id) = s
                    .enqueue_event(
                        "rec",
                        EventPriority::Normal,
                        Some(&format!("rec-{i}")),
                        "{}",
                        now,
                        now,
                    )
                    .unwrap()
                else {
                    unreachable!();
                };
                let _ = s.claim_next_event(now).unwrap();
                s.save_checkpoint(id, 1, "{}", now).unwrap();
            }
        }

        b.iter(|| {
            let s = Arc::new(SupervisorStore::open(&rec_db).unwrap());
            let (_sup, summary) = Supervisor::start(s.clone(), ResourceQuota::default()).unwrap();
            // Reset back to in_flight for next iteration measurement
            while let Some(ev) = s.claim_next_event(now).unwrap() {
                black_box(ev);
            }
            let _ = EventStatus::InFlight;
            black_box(summary);
        });
    });
}

criterion_group!(benches, bench_supervisor_dispatch_and_checkpoints);
criterion_main!(benches);
