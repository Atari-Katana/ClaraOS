//! Live Stage 5 Bureau integration test using shared Dreadnought inference.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use chrono::{Duration as ChronoDuration, Utc};
use clara_bureau::{
    AgentLifecycle, BureauRole, BureauRuntime, BureauStore, BureauTaskSpec,
    DreadnoughtBureauExecutor, ToolCapability,
};
use clara_core::temporal::{Actor, RecordId};
use clara_inference::{InferenceScheduler, LlamaCppBackend, LlamaCppConfig};
use clara_memory::{
    AccessClass, LexicalHashEmbedder, MemoryClass, MemoryEngine, NewMemory, VerificationStatus,
};
use tempfile::TempDir;
use tokio::sync::watch;

#[tokio::test]
#[ignore = "requires CLARA_TEST_MODEL live GGUF path"]
async fn live_bureau_delegation_verification_and_memory_update() {
    let model = std::env::var("CLARA_TEST_MODEL")
        .expect("live_bureau_delegation_verification_and_memory_update requires CLARA_TEST_MODEL");

    let tmp = TempDir::new().unwrap();
    let now = Utc::now();

    let store = Arc::new(BureauStore::open(&tmp.path().join("bureau.sqlite3")).unwrap());
    let mem = Arc::new(
        MemoryEngine::open(
            &tmp.path().join("mem.sqlite3"),
            Arc::new(LexicalHashEmbedder::default()),
        )
        .unwrap(),
    );
    mem.write_record(NewMemory {
        memory_class: MemoryClass::Semantic,
        content: "Clara OS uses Dreadnought for local GPU inference.".into(),
        subject_key: Some("inference_engine".into()),
        actor: Actor::Clara,
        source_provenance: "seed".into(),
        untrusted_source: false,
        observed_at: now,
        valid_from: None,
        valid_until: None,
        confidence: 1.0,
        verification_status: VerificationStatus::Verified,
        access_class: AccessClass::Internal,
        project_id: None,
        event_id: None,
        idempotency_key: None,
    })
    .unwrap();

    let lc_cfg = LlamaCppConfig::isolated(tmp.path(), Some(PathBuf::from(model)), 2048).unwrap();
    let backend = Arc::new(LlamaCppBackend::new(lc_cfg));
    backend.start().await.unwrap();

    let sched = Arc::new(InferenceScheduler::new(Arc::clone(&backend), 8));
    let (stop_tx, stop_rx) = watch::channel(false);
    let sched_w = Arc::clone(&sched);
    let worker = tokio::spawn(async move { sched_w.run_worker(stop_rx).await });

    let exec = Arc::new(DreadnoughtBureauExecutor::new(
        Arc::clone(&sched),
        "qwen3.5-0.8b",
        Duration::from_secs(30),
    ));
    let runtime = BureauRuntime::new(store.clone(), mem.clone(), exec);

    let id = runtime
        .delegate(&BureauTaskSpec {
            id: RecordId::new(),
            role: BureauRole::Researcher,
            goal: "Summarize which inference engine Clara OS uses.".into(),
            allowed_tools: vec![ToolCapability::ReadMemory],
            max_tokens: 128,
            deadline: now + ChronoDuration::minutes(5),
            parent_task_id: None,
            max_retries: 1,
        })
        .unwrap();

    let (_c_tx, c_rx) = watch::channel(false);
    let res = runtime.process_next(c_rx).await.unwrap().unwrap();
    assert!(res.verified);
    assert_eq!(
        store.get_lifecycle(id).unwrap(),
        Some(AgentLifecycle::Completed)
    );

    let _ = stop_tx.send(true);
    worker.await.unwrap();
    backend.unload().await.unwrap();
}
