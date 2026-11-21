//! Stage 6 Unified Temporal Orchestrator (UTO) Benchmarks:
//! 1k & 10k tasks, 10k calendar events, 1k recurrence definitions, p50/p95 latencies.

use std::collections::HashSet;
use std::time::Instant;

use chrono::{Duration, NaiveTime, Utc};
use clara_core::temporal::{Actor, CalendarEvent, Ownership, RecordMeta, Task};
use clara_uto::{expand_occurrences, RecurrencePattern, TemporalStore};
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

fn main() {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("uto_bench.sqlite3");
    let store = TemporalStore::open(&db).unwrap();
    let now = Utc::now();

    // 1. 10,000 tasks create p50/p95
    let mut task_lat_us = Vec::with_capacity(10_000);
    for i in 0..10_000 {
        let t = Task {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: format!("UTO task {i}"),
            description: None,
            priority: 1,
            due_at: Some(now + Duration::hours(i64::from(i % 72))),
            estimated_minutes: Some(30),
            tags: vec!["bench".into()],
            linked_event_id: None,
        };
        let t0 = Instant::now();
        store.create_task(&t).unwrap();
        #[allow(clippy::cast_precision_loss)]
        task_lat_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    task_lat_us.sort_by(f64::total_cmp);

    // 2. 10,000 calendar events + range query latency
    let ev_t0 = Instant::now();
    for i in 0..10_000 {
        let start = now + Duration::minutes(i64::from(i) * 30);
        let ev = CalendarEvent {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: format!("Event {i}"),
            starts_at: start,
            ends_at: start + Duration::minutes(25),
            all_day: false,
            timezone: "America/Chicago".into(),
            location: None,
            recurrence_rule: None,
            linked_task_id: None,
        };
        store.create_event(&ev).unwrap();
    }
    let ev_create_s = ev_t0.elapsed().as_secs_f64();

    let q_t0 = Instant::now();
    let range_events = store
        .query_events_in_range(now, now + Duration::days(7))
        .unwrap();
    let q_ms = q_t0.elapsed().as_secs_f64() * 1000.0;

    // 3. 1,000 recurrence definitions expanded over 30 days
    let rec_t0 = Instant::now();
    let mut total_occ = 0usize;
    let ex = HashSet::new();
    let lt = NaiveTime::from_hms_opt(9, 0, 0).unwrap();
    for _ in 0..1_000 {
        let occs = expand_occurrences(
            &RecurrencePattern::Daily,
            "America/Chicago",
            lt,
            30,
            now,
            now + Duration::days(30),
            &ex,
        )
        .unwrap();
        total_occ += occs.len();
    }
    let rec_s = rec_t0.elapsed().as_secs_f64();
    #[allow(clippy::cast_precision_loss)]
    let occ_per_sec = total_occ as f64 / rec_s;

    let db_bytes = std::fs::metadata(&db).map_or(0, |m| m.len());

    println!("=== Stage 6 UTO Benchmarks ===");
    println!(
        "10k tasks create_us: p50={:.1}, p95={:.1}",
        percentile(&task_lat_us, 0.50),
        percentile(&task_lat_us, 0.95)
    );
    println!("10k events create: {ev_create_s:.2}s");
    println!(
        "7-day event query ({} hits): {q_ms:.2} ms",
        range_events.len()
    );
    println!("1k recurrence defs x 30d ({total_occ} occurrences): {occ_per_sec:.1} occ/s");
    println!("sqlite_db_bytes: {db_bytes}");
}
