//! Release-mode microbenchmark for [`ApprovedStatusSet::guard_scoped`].
//!
//! Measures per-call validation latency (p50, p95, p99 in ns and us)
//! separated from `ApprovedStatusSet` construction.

use std::hint::black_box;
use std::process::Command;
use std::time::Instant;

use clara_core::{
    ApprovedStatusSet, StatusGuardOutcome, StatusScope, MAX_STATUS_BYTES, UNVERIFIED_STATUS,
};

const WARMUP_ITERS: usize = 10_000;
const SAMPLE_COUNT: usize = 100_000;

struct BenchStats {
    name: &'static str,
    candidate_bytes: usize,
    expected_outcome: StatusGuardOutcome,
    p50_ns: u64,
    p95_ns: u64,
    p99_ns: u64,
    min_ns: u64,
    max_ns: u64,
    mean_ns: f64,
}

fn rustc_version() -> String {
    Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map_or_else(|| "unknown".to_string(), |s| s.trim().to_string())
}

fn percentile_sorted(sorted: &[u64], pct: usize) -> u64 {
    let idx = (sorted.len().saturating_sub(1) * pct) / 100;
    sorted[idx]
}

#[allow(clippy::cast_precision_loss)]
fn bench_guard_scoped(
    name: &'static str,
    set: &ApprovedStatusSet,
    candidate: &str,
    expected_scope: &StatusScope,
    expected_outcome: StatusGuardOutcome,
    expected_allowed: bool,
) -> BenchStats {
    for _ in 0..WARMUP_ITERS {
        let decision = set.guard_scoped(black_box(candidate), black_box(expected_scope), None);
        assert_eq!(decision.allowed, expected_allowed);
        assert_eq!(decision.outcome, expected_outcome);
        black_box(decision.text.len());
    }

    let mut samples = Vec::with_capacity(SAMPLE_COUNT);
    for _ in 0..SAMPLE_COUNT {
        let t0 = Instant::now();
        let decision = set.guard_scoped(black_box(candidate), black_box(expected_scope), None);
        let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        assert_eq!(decision.allowed, expected_allowed);
        assert_eq!(decision.outcome, expected_outcome);
        if !expected_allowed {
            assert_eq!(decision.text, UNVERIFIED_STATUS);
        }
        black_box(decision.text.len());
        samples.push(elapsed_ns);
    }

    samples.sort_unstable();
    let sum: u128 = samples.iter().map(|&v| u128::from(v)).sum();
    let mean_ns = sum as f64 / samples.len() as f64;

    BenchStats {
        name,
        candidate_bytes: candidate.len(),
        expected_outcome,
        p50_ns: percentile_sorted(&samples, 50),
        p95_ns: percentile_sorted(&samples, 95),
        p99_ns: percentile_sorted(&samples, 99),
        min_ns: samples[0],
        max_ns: samples[samples.len() - 1],
        mean_ns,
    }
}

fn make_utf8_status(target_bytes: usize) -> String {
    let prefix = "Status verified [✓]: ";
    assert!(target_bytes >= prefix.len());
    let mut out = String::with_capacity(target_bytes);
    out.push_str(prefix);
    while out.len() < target_bytes {
        out.push('a');
    }
    assert_eq!(out.len(), target_bytes);
    out
}

#[allow(clippy::cast_precision_loss)]
fn print_stats(stats: &BenchStats) {
    println!(
        "{:<36} | {:>6} B | {:<27} | p50: {:>5} ns ({:>6.3} us) | p95: {:>5} ns ({:>6.3} us) | p99: {:>5} ns ({:>6.3} us) | mean: {:>7.1} ns | min/max: {}/{} ns",
        stats.name,
        stats.candidate_bytes,
        format!("{:?}", stats.expected_outcome),
        stats.p50_ns,
        stats.p50_ns as f64 / 1000.0,
        stats.p95_ns,
        stats.p95_ns as f64 / 1000.0,
        stats.p99_ns,
        stats.p99_ns as f64 / 1000.0,
        stats.mean_ns,
        stats.min_ns,
        stats.max_ns,
    );
}

fn main() {
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    println!("=== clara-core truth_guard_bench ===");
    println!(
        "Hardware   : os={}, arch={}, logical_cpus={cpus}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("Toolchain  : {}", rustc_version());
    println!(
        "Package    : {} v{}",
        env!("CARGO_PKG_NAME"),
        env!("CARGO_PKG_VERSION")
    );
    println!("Profile    : {profile}");
    println!("Warmup     : {WARMUP_ITERS} calls/case");
    println!("Samples    : {SAMPLE_COUNT} individual calls/case (construction excluded)");
    println!();

    let scope = StatusScope {
        session_id: Some("bench-session-01".to_string()),
        request_id: "req-bench-0001".to_string(),
        operation: "file:write".to_string(),
        target: "/workspace/artifacts/report.md".to_string(),
        attempt: 1,
    };
    let stale_scope = StatusScope {
        attempt: 2,
        ..scope.clone()
    };

    // ~80 B typical canonical status (constructed outside timed loops).
    let typical_status =
        "File written to /workspace/artifacts/report.md (80 bytes, sha256 verified ok).";
    let unmatched_status =
        "File written to /workspace/artifacts/report.md (81 bytes, sha256 verified ok).";
    let mut typical_set = ApprovedStatusSet::new(scope.clone());
    typical_set
        .insert_canonical(typical_status)
        .expect("typical canonical status fits within limits");

    // Maximum-length 4096-byte UTF-8 status and 4097-byte oversized candidate.
    let max_4096_status = make_utf8_status(MAX_STATUS_BYTES);
    let oversized_4097_status = make_utf8_status(MAX_STATUS_BYTES + 1);
    let mut max_set = ApprovedStatusSet::new(scope.clone());
    max_set
        .insert_canonical(max_4096_status.clone())
        .expect("4096-byte canonical status fits within limits");

    let results = [
        bench_guard_scoped(
            "exact_match_hit_typical",
            &typical_set,
            typical_status,
            &scope,
            StatusGuardOutcome::Allowed,
            true,
        ),
        bench_guard_scoped(
            "unmatched_miss_typical",
            &typical_set,
            unmatched_status,
            &scope,
            StatusGuardOutcome::BlockedUnmatchedCandidate,
            false,
        ),
        bench_guard_scoped(
            "stale_scope_cross_attempt",
            &typical_set,
            typical_status,
            &stale_scope,
            StatusGuardOutcome::BlockedScopeMismatch,
            false,
        ),
        bench_guard_scoped(
            "max_len_4096b_utf8_hit",
            &max_set,
            &max_4096_status,
            &scope,
            StatusGuardOutcome::Allowed,
            true,
        ),
        bench_guard_scoped(
            "oversized_4097b_rejection",
            &max_set,
            &oversized_4097_status,
            &scope,
            StatusGuardOutcome::BlockedEmptyOrOversized,
            false,
        ),
    ];

    for stats in &results {
        print_stats(stats);
    }
}
