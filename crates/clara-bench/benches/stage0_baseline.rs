//! Stage 0 baseline microbenchmarks for Clara OS core primitives.

use std::collections::BTreeMap;

use chrono::Utc;
use clara_core::temporal::{Actor, Ownership, RecordMeta, Task};
use clara_core::{ClaraConfig, ClaraPaths};
use criterion::{black_box, criterion_group, criterion_main, Criterion};

fn bench_config_and_paths(c: &mut Criterion) {
    let mut env = BTreeMap::new();
    env.insert("CLARA_CONFIG_HOME".into(), "/tmp/clara-bench/cfg".into());
    env.insert("CLARA_DATA_HOME".into(), "/tmp/clara-bench/data".into());
    env.insert("CLARA_STATE_HOME".into(), "/tmp/clara-bench/state".into());
    env.insert("CLARA_CACHE_HOME".into(), "/tmp/clara-bench/cache".into());

    c.bench_function("stage0_paths_resolve", |b| {
        b.iter(|| ClaraPaths::resolve_with_env(black_box(&env)).unwrap());
    });

    let cfg = ClaraConfig::default();
    c.bench_function("stage0_config_validate", |b| {
        b.iter(|| black_box(&cfg).validate().unwrap());
    });
}

fn bench_temporal_primitives(c: &mut Criterion) {
    let now = Utc::now();

    c.bench_function("stage0_task_create_validate", |b| {
        b.iter(|| {
            let task = Task {
                meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
                title: "Benchmark temporal primitive".to_string(),
                description: None,
                priority: 1,
                due_at: None,
                estimated_minutes: Some(15),
                tags: vec!["bench".to_string()],
                linked_event_id: None,
            };
            task.validate().unwrap();
            black_box(task)
        });
    });

    let sample_task = Task {
        meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
        title: "Serialize temporal primitive".to_string(),
        description: Some("Baseline JSON serialization".to_string()),
        priority: 2,
        due_at: None,
        estimated_minutes: Some(30),
        tags: vec!["uto".to_string()],
        linked_event_id: None,
    };

    c.bench_function("stage0_task_json_roundtrip", |b| {
        b.iter(|| {
            let s = serde_json::to_string(black_box(&sample_task)).unwrap();
            let decoded: Task = serde_json::from_str(&s).unwrap();
            black_box(decoded)
        });
    });
}

criterion_group!(benches, bench_config_and_paths, bench_temporal_primitives);
criterion_main!(benches);
