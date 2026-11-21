//! Real Dreadnought Stage 2 benchmark runner (pure Rust).
//!
//! Run with:
//! `DREADNOUGHT_BIN=/path/to/dreadnought CLARA_TEST_MODEL=/path/to/model.gguf cargo run --release --offline -p clara-bench --example stage2_dreadnought_bench`

use std::path::PathBuf;
use std::time::Duration;

use clara_inference::{ChatMessage, DreadnoughtBackend, DreadnoughtConfig, GenerateRequest};
use tempfile::TempDir;
use tokio::sync::watch;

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

#[tokio::main]
#[allow(clippy::too_many_lines)]
async fn main() {
    let bin = std::env::var("DREADNOUGHT_BIN").expect("set DREADNOUGHT_BIN");
    let model = std::env::var("CLARA_TEST_MODEL").expect("set CLARA_TEST_MODEL");

    let tmp = TempDir::new().unwrap();
    let mut cfg =
        DreadnoughtConfig::isolated(tmp.path(), Some(PathBuf::from(&model)), 2048).unwrap();
    cfg.binary_path = PathBuf::from(bin);
    if let Ok(draft) = std::env::var("CLARA_DRAFT_MODEL") {
        if !draft.trim().is_empty() {
            cfg.draft_model = Some(PathBuf::from(draft));
            cfg.spec_enabled = true;
            cfg.spec_depth = std::env::var("CLARA_SPEC_DEPTH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2);
        }
    }

    let backend = DreadnoughtBackend::new(cfg);
    let mem_before = backend.memory_telemetry().await;
    let cold_load_ms = backend.start().await.unwrap();
    let mem_loaded = backend.memory_telemetry().await;

    let (_tx, rx) = watch::channel(false);
    let warmup_req = GenerateRequest {
        model: "qwen3.5-0.8b".to_string(),
        messages: vec![ChatMessage::user("Say hello.")],
        max_tokens: 16,
        temperature: 0.0,
        ..Default::default()
    };
    let _ = backend
        .generate_stream(&warmup_req, rx.clone(), |_| {})
        .await
        .unwrap();

    let mut ttfts = Vec::with_capacity(10);
    let mut totals = Vec::with_capacity(10);
    let mut tps_list = Vec::with_capacity(10);

    for i in 0..10 {
        let req = GenerateRequest {
            model: "qwen3.5-0.8b".to_string(),
            messages: vec![ChatMessage::user(format!(
                "List three concise facts about systems programming (run {i})."
            ))],
            max_tokens: 48,
            temperature: 0.0,
            timeout: Duration::from_secs(30),
            ..Default::default()
        };
        let resp = backend
            .generate_stream(&req, rx.clone(), |_| {})
            .await
            .unwrap();
        ttfts.push(resp.ttft_ms);
        totals.push(resp.total_ms);
        tps_list.push(resp.decode_tps);
    }

    ttfts.sort_by(f64::total_cmp);
    totals.sort_by(f64::total_cmp);
    tps_list.sort_by(f64::total_cmp);

    // Long-context prompt (~600+ tokens)
    let long_prompt = "Rust ensures memory safety without garbage collection. ".repeat(64);
    let long_req = GenerateRequest {
        model: "qwen3.5-0.8b".to_string(),
        messages: vec![ChatMessage::user(format!(
            "{long_prompt}\nSummarize the above sentence in 5 words."
        ))],
        max_tokens: 32,
        temperature: 0.0,
        timeout: Duration::from_secs(30),
        ..Default::default()
    };
    let long_resp = backend
        .generate_stream(&long_req, rx.clone(), |_| {})
        .await
        .unwrap();

    let telemetry = backend.telemetry().await.unwrap();
    backend.unload().await.unwrap();
    tokio::time::sleep(Duration::from_millis(250)).await;
    let mem_after = backend.memory_telemetry().await;

    println!("=== Stage 2 Dreadnought Real Benchmark ===");
    println!("cold_load_ms: {cold_load_ms:.1}");
    println!(
        "ttft_ms: p50={:.2}, p95={:.2}",
        percentile(&ttfts, 0.50),
        percentile(&ttfts, 0.95)
    );
    println!(
        "total_ms (48 tok): p50={:.2}, p95={:.2}",
        percentile(&totals, 0.50),
        percentile(&totals, 0.95)
    );
    println!(
        "decode_tps: p50={:.2}, p95={:.2}",
        percentile(&tps_list, 0.50),
        percentile(&tps_list, 0.95)
    );
    println!(
        "long_ctx (~600 tok prompt): ttft_ms={:.2}, total_ms={:.2}, decode_tps={:.2}",
        long_resp.ttft_ms, long_resp.total_ms, long_resp.decode_tps
    );
    println!(
        "memory_before_vram_mib={:?}, memory_loaded_rss_kib={:?}, memory_loaded_vram_mib={:?}, memory_after_vram_mib={:?}",
        mem_before.gpu_vram_used_mib,
        mem_loaded.process_rss_kib,
        mem_loaded.gpu_vram_used_mib,
        mem_after.gpu_vram_used_mib
    );
    println!(
        "telemetry: kv_free_pages={}, radix_cached_pages={}, radix_hit_rate={:.3}",
        telemetry.kv_free_pages, telemetry.radix_cached_pages, telemetry.radix_hit_rate
    );
}
