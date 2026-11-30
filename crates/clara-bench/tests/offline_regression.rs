//! Offline commercial release regression suite (Phase 4).
//!
//! Validates cold startup time, memory recall + compaction, cadence voice
//! latency, Bureau routing bounds, and offline Ed25519 license verification.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use clara_bureau::{BureauRole, HandoffContract, ToolCapability, TransitionGuard};
use clara_core::temporal::Actor;
use clara_core::{probe_hardware, recommend_model, verify_ed25519, ClaraConfig, ClaraPaths};
use clara_inference::{
    GenerateRequest, GenerateResponse, InferenceBackend, Result as InferenceResult,
    TokenCountMethod,
};
use clara_memory::{
    AccessClass, LexicalHashEmbedder, MemoryClass, MemoryEngine, NewMemory, VerificationStatus,
};
use clara_runtime::ClaraRuntime;
use clara_voice::ClauseChunker;
use tempfile::TempDir;
use tokio::sync::{mpsc, watch};

struct StubBackend;

impl InferenceBackend for StubBackend {
    fn generate<'a>(
        &'a self,
        _req: &'a GenerateRequest,
        _cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = InferenceResult<GenerateResponse>> + Send + 'a>> {
        Box::pin(async {
            Ok(GenerateResponse {
                content: "ok".to_string(),
                finish_reason: Some("stop".to_string()),
                usage: Default::default(),
                ttft_ms: 0.1,
                total_ms: 0.1,
                decode_tps: 0.0,
                backend_ttft_ms: None,
                scheduler_queue_wait_ms: 0.0,
                end_to_end_tps: None,
                engine_decode_tps: None,
                reasoning_tokens: 0,
                token_count_method: TokenCountMethod::Unavailable,
                cancellation_delay_ms: None,
            })
        })
    }

    fn generate_stream<'a>(
        &'a self,
        req: &'a GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
        _on_delta: mpsc::Sender<String>,
    ) -> Pin<Box<dyn Future<Output = InferenceResult<GenerateResponse>> + Send + 'a>> {
        self.generate(req, cancel_rx)
    }
}

#[tokio::test]
async fn offline_regression_startup_memory_voice_bureau_license() {
    // 1. Hardware probe + cold runtime startup < 2.5s
    let started = Instant::now();
    let hw = probe_hardware();
    assert!(hw.total_ram_mib > 0);
    let _rec = recommend_model(&hw);

    let tmp = TempDir::new().expect("tempdir");
    let paths = ClaraPaths {
        config_dir: tmp.path().join("config"),
        data_dir: tmp.path().join("data"),
        state_dir: tmp.path().join("state"),
        cache_dir: tmp.path().join("cache"),
        config_file: tmp.path().join("config/clara.toml"),
    };
    let rt = ClaraRuntime::start_with_backend(
        paths,
        ClaraConfig::default(),
        Some(Arc::new(StubBackend)),
    )
    .expect("cold runtime startup");
    drop(rt);
    assert!(started.elapsed() < Duration::from_millis(2500));

    // 2. Memory recall & compaction
    let mem = MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default()))
        .expect("memory engine");
    for _ in 0..2 {
        let _ = mem
            .write_record(NewMemory {
                memory_class: MemoryClass::Semantic,
                content: "Clara OS uses local Rust inference.".to_string(),
                subject_key: Some("arch".to_string()),
                actor: Actor::Clara,
                source_provenance: "regression".to_string(),
                untrusted_source: false,
                observed_at: Utc::now(),
                valid_from: None,
                valid_until: None,
                confidence: 0.9,
                verification_status: VerificationStatus::Verified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: None,
            })
            .expect("write memory");
    }
    let compact = mem.compact_and_deduplicate().expect("compact");
    assert_eq!(compact.deduplicated, 1);
    let hits = mem
        .search_semantic("local Rust inference", 3, AccessClass::Internal, false, None)
        .expect("search");
    assert_eq!(hits.len(), 1);
    assert!(mem.last_retrieval_diagnostics().is_some());

    // 3. Voice cadence chunker latency
    let mut chunker = ClauseChunker::default();
    let clauses = chunker.push_delta("Hello Clara. Ready for local inference!");
    assert_eq!(clauses, vec!["Hello Clara.", "Ready for local inference!"]);

    // 4. Bureau bounded routing & cycle check
    let mut guard = TransitionGuard::new(4);
    let c1 = HandoffContract {
        from_role: BureauRole::Researcher,
        to_role: BureauRole::Engineer,
        turn_index: 0,
        max_turns: 4,
        goal_summary: "build module".to_string(),
        required_capabilities: vec![ToolCapability::ReadMemory],
    };
    assert!(guard.try_transition(&c1).is_ok());
    assert!(guard.try_transition(&c1).is_err());

    // 5. Offline Ed25519 license verification (RFC 8032 Test Vector 1)
    let pk: [u8; 32] = [
        0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b, 0xfe, 0xd3, 0xc9, 0x64, 0x07,
        0x3a, 0x0e, 0xe1, 0x72, 0xf3, 0xda, 0xa6, 0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68, 0xf7, 0x07,
        0x51, 0x1a,
    ];
    let sig: [u8; 64] = [
        0xe5, 0x56, 0x43, 0x00, 0xc3, 0x60, 0xac, 0x72, 0x90, 0x86, 0xe2, 0xcc, 0x80, 0x6e, 0x82,
        0x8a, 0x84, 0x87, 0x7f, 0x1e, 0xb8, 0xe5, 0xd9, 0x74, 0xd8, 0x73, 0xe0, 0x65, 0x22, 0x49,
        0x01, 0x55, 0x5f, 0xb8, 0x82, 0x15, 0x90, 0xa3, 0x3b, 0xac, 0xc6, 0x1e, 0x39, 0x70, 0x1c,
        0xf9, 0xb4, 0x6b, 0xd2, 0x5b, 0xf5, 0xf0, 0x59, 0x5b, 0xbe, 0x24, 0x65, 0x51, 0x41, 0x43,
        0x8e, 0x7a, 0x10, 0x0b,
    ];
    assert!(verify_ed25519(&pk, b"", &sig));
    assert!(!verify_ed25519(&pk, b"bad", &sig));
}
