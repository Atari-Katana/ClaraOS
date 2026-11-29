//! Live Stage 4 end-to-end continuous cognition test (Supervisor + Memory + Dreadnought).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use clara_cognition::{CognitiveBudget, CognitiveLoop, CycleOutcome, DreadnoughtReasoner};
use clara_core::temporal::Actor;
use clara_inference::{InferenceScheduler, LlamaCppBackend, LlamaCppConfig};
use clara_memory::{
    AccessClass, LexicalHashEmbedder, MemoryClass, MemoryEngine, NewMemory, VerificationStatus,
};
use clara_supervisor::{ResourceQuota, Supervisor, SupervisorStore};
use tempfile::TempDir;
use tokio::sync::watch;

#[tokio::test]
#[ignore = "requires CLARA_TEST_MODEL live GGUF path"]
async fn live_cognitive_cycle_with_llamacpp_and_memory() {
    let model = std::env::var("CLARA_TEST_MODEL")
        .expect("live_cognitive_cycle_with_llamacpp_and_memory requires CLARA_TEST_MODEL");

    let tmp = TempDir::new().unwrap();
    let now = Utc::now();

    let sup_store = Arc::new(SupervisorStore::open(&tmp.path().join("sup.sqlite3")).unwrap());
    let (sup, _) = Supervisor::start(sup_store, ResourceQuota::default()).unwrap();
    let sup = Arc::new(sup);

    let mem = Arc::new(
        MemoryEngine::open(
            &tmp.path().join("mem.sqlite3"),
            Arc::new(LexicalHashEmbedder::default()),
        )
        .unwrap(),
    );
    mem.write_record(NewMemory {
        memory_class: MemoryClass::Semantic,
        content: "Clara is researching low-latency Rust scheduling architectures.".into(),
        subject_key: Some("current_research".into()),
        actor: Actor::Clara,
        source_provenance: "seed".into(),
        untrusted_source: false,
        observed_at: now,
        valid_from: None,
        valid_until: None,
        confidence: 0.95,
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

    let reasoner = Arc::new(DreadnoughtReasoner::new(
        Arc::clone(&sched),
        "qwen3.5-0.8b",
        96,
        Duration::from_secs(30),
    ));

    let cog = CognitiveLoop::new(
        Arc::clone(&sup),
        Arc::clone(&mem),
        reasoner,
        CognitiveBudget::default(),
        now,
    );

    // Trigger an autonomous reflection without any chat prompt
    sup.store()
        .schedule_trigger(
            None,
            "autonomous_reflection",
            now,
            r#"{"topic":"current_research"}"#,
        )
        .unwrap();

    let outcome = cog.step(now).await.unwrap();
    assert!(matches!(outcome, CycleOutcome::Executed { .. }));

    // Next step with empty queue should restrain cleanly without calling LLM
    let idle = cog.step(now).await.unwrap();
    assert_eq!(idle, CycleOutcome::IdleRestraint);

    let _ = stop_tx.send(true);
    worker.await.unwrap();
    backend.unload().await.unwrap();
}
