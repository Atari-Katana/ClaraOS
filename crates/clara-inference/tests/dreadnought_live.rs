//! Live Dreadnought integration test (runs when `DREADNOUGHT_BIN` and
//! `CLARA_TEST_MODEL` are set; skipped cleanly otherwise).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clara_inference::{
    ChatMessage, DreadnoughtBackend, DreadnoughtConfig, GenerateRequest, InferenceError,
    InferencePriority, InferenceScheduler,
};
use tempfile::TempDir;
use tokio::sync::watch;

#[tokio::test]
async fn live_dreadnought_load_stream_cancel_long_ctx_and_unload() {
    let Ok(bin) = std::env::var("DREADNOUGHT_BIN") else {
        eprintln!("skipping live_dreadnought test: DREADNOUGHT_BIN not set");
        return;
    };
    let Ok(model) = std::env::var("CLARA_TEST_MODEL") else {
        eprintln!("skipping live_dreadnought test: CLARA_TEST_MODEL not set");
        return;
    };

    let tmp = TempDir::new().unwrap();
    let mut cfg =
        DreadnoughtConfig::isolated(tmp.path(), Some(PathBuf::from(&model)), 2048).unwrap();
    cfg.binary_path = PathBuf::from(bin);

    let backend = Arc::new(DreadnoughtBackend::new(cfg));
    let cold_load_ms = backend.start().await.unwrap();
    assert!(cold_load_ms > 0.0);

    let health = backend.health().await.unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.engine, "dreadnought-1.0");

    let mem_loaded = backend.memory_telemetry().await;
    assert!(mem_loaded.process_rss_kib.is_some());

    // 1. Streaming generation + TTFT + token accounting
    let (_tx, rx) = watch::channel(false);
    let req = GenerateRequest {
        model: "qwen3.5-0.8b".to_string(),
        messages: vec![ChatMessage::user("Count from 1 to 5 in digits.")],
        max_tokens: 32,
        temperature: 0.0,
        stop_token_ids: Vec::new(),
        priority: InferencePriority::Normal,
        timeout: Duration::from_secs(30),
    };
    let mut chunks = 0usize;
    let stream_res = backend
        .generate_stream(&req, rx.clone(), |_d| {
            chunks += 1;
        })
        .await
        .unwrap();
    assert!(chunks > 0);
    assert!(!stream_res.content.is_empty());

    // 2. Context limit enforcement
    let mut too_big = req.clone();
    too_big.max_tokens = 4096;
    let err = backend.generate(&too_big, rx.clone()).await.unwrap_err();
    assert!(matches!(err, InferenceError::ContextLimitExceeded { .. }));

    // 3. Mid-stream cancellation
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let mut long_req = req.clone();
    long_req.messages = vec![ChatMessage::user("Write a 200 word essay about Rust.")];
    long_req.max_tokens = 256;
    let mut seen = 0usize;
    let cancel_res = backend
        .generate_stream(&long_req, cancel_rx, |_d| {
            seen += 1;
            if seen == 2 {
                let _ = cancel_tx.send(true);
            }
        })
        .await;
    assert!(matches!(cancel_res, Err(InferenceError::Cancelled)));

    // 4. Scheduler repeated runs & token accounting
    let sched = Arc::new(InferenceScheduler::new(Arc::clone(&backend), 8));
    let (worker_stop_tx, worker_stop_rx) = watch::channel(false);
    let sched_worker = Arc::clone(&sched);
    let worker_handle = tokio::spawn(async move {
        sched_worker.run_worker(worker_stop_rx).await;
    });

    for i in 0..3 {
        let mut r = req.clone();
        r.messages = vec![ChatMessage::user(format!("Say OK #{i}"))];
        let resp = sched.submit(r, rx.clone()).await.unwrap();
        assert!(!resp.content.is_empty());
    }
    let _ = worker_stop_tx.send(true);
    worker_handle.await.unwrap();
    let (pt, ct) = sched.token_totals();
    assert!(pt > 0 && ct > 0);

    // 5. Unload & verify NotLoaded
    backend.unload().await.unwrap();
    assert!(matches!(
        backend.health().await,
        Err(InferenceError::NotLoaded)
    ));
}
