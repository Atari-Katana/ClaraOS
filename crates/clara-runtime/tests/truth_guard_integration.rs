//! Focused integration tests and safe application smoke tests for the
//! `ClaraOS` operational status truth guard and `TRUTH_RULES` prompt integration.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use clara_core::{
    ApprovedStatusSet, ClaraConfig, ClaraPaths, StatusGuardOutcome, StatusScope, TRUTH_RULES,
    UNVERIFIED_STATUS,
};
use clara_inference::{
    GenerateRequest, GenerateResponse, InferenceBackend, InferenceError, Result as InferenceResult,
    TokenCountMethod, TokenUsage,
};
use clara_memory::{AccessClass, MemoryClass};
use clara_runtime::{
    ClaraRuntime, RuntimeClient, RuntimeEvent, RuntimeOp, RuntimePayload, RuntimeServer,
};
use tempfile::TempDir;
use tokio::sync::{mpsc, watch};

struct RecordingStreamingBackend {
    calls: AtomicUsize,
    captured_system_prompts: Mutex<Vec<String>>,
    chunks: Vec<String>,
}

impl RecordingStreamingBackend {
    fn new(chunks: Vec<&str>) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            captured_system_prompts: Mutex::new(Vec::new()),
            chunks: chunks.into_iter().map(String::from).collect(),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn system_prompts(&self) -> Vec<String> {
        self.captured_system_prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl InferenceBackend for RecordingStreamingBackend {
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
        _cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = InferenceResult<GenerateResponse>> + Send + 'a>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(sys) = req.messages.first() {
                self.captured_system_prompts
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(sys.content.clone());
            }
            let content = self.chunks.concat();
            Ok(GenerateResponse {
                content,
                finish_reason: Some("stop".to_string()),
                usage: TokenUsage {
                    prompt_tokens: 32,
                    completion_tokens: 8,
                    total_tokens: 40,
                },
                ttft_ms: 1.0,
                total_ms: 2.0,
                decode_tps: 200.0,
                backend_ttft_ms: Some(1.0),
                scheduler_queue_wait_ms: 0.5,
                end_to_end_tps: Some(200.0),
                engine_decode_tps: Some(200.0),
                reasoning_tokens: 0,
                token_count_method: TokenCountMethod::BackendUsage,
                cancellation_delay_ms: None,
            })
        })
    }

    fn generate_stream<'a>(
        &'a self,
        req: &'a GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
        delta_tx: mpsc::Sender<String>,
    ) -> Pin<Box<dyn Future<Output = InferenceResult<GenerateResponse>> + Send + 'a>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(sys) = req.messages.first() {
                self.captured_system_prompts
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(sys.content.clone());
            }
            let mut full = String::new();
            for chunk in &self.chunks {
                if *cancel_rx.borrow() {
                    return Err(InferenceError::Cancelled);
                }
                full.push_str(chunk);
                let _ = delta_tx.send(chunk.clone()).await;
            }
            Ok(GenerateResponse {
                content: full,
                finish_reason: Some("stop".to_string()),
                usage: TokenUsage {
                    prompt_tokens: 32,
                    completion_tokens: self.chunks.len(),
                    total_tokens: 32 + self.chunks.len(),
                },
                ttft_ms: 1.0,
                total_ms: 2.0,
                decode_tps: 200.0,
                backend_ttft_ms: Some(1.0),
                scheduler_queue_wait_ms: 0.5,
                end_to_end_tps: Some(200.0),
                engine_decode_tps: Some(200.0),
                reasoning_tokens: 0,
                token_count_method: TokenCountMethod::BackendUsage,
                cancellation_delay_ms: None,
            })
        })
    }
}

fn isolated_paths(tmp: &TempDir) -> ClaraPaths {
    let root = tmp.path();
    ClaraPaths {
        config_dir: root.join("config"),
        config_file: root.join("config/clara.toml"),
        data_dir: root.join("data"),
        state_dir: root.join("state"),
        cache_dir: root.join("cache"),
    }
}

#[tokio::test]
async fn rejected_status_never_reaches_ui_events_tts_transcript_or_factual_memory() {
    let tmp = TempDir::new().unwrap();
    let paths = isolated_paths(&tmp);
    paths.ensure_dirs().unwrap();
    let mut cfg = ClaraConfig::default();
    cfg.voice.enabled = false;
    let backend = Arc::new(RecordingStreamingBackend::new(vec!["ok"]));
    let runtime =
        ClaraRuntime::start_with_backend(paths.clone(), cfg, Some(backend.clone())).unwrap();

    let server = RuntimeServer::bind(&paths.state_dir, Arc::clone(&runtime)).unwrap();
    let sock = server.sock_path().to_path_buf();
    let srv_handle = server.spawn();

    let mut sub_rx = runtime.subscribe();
    let scope = StatusScope {
        session_id: Some("sess-truth".to_string()),
        request_id: "req-truth-1".to_string(),
        operation: "file:write".to_string(),
        target: "notes.txt".to_string(),
        attempt: 1,
    };
    let mut approved = ApprovedStatusSet::new(scope.clone());
    approved
        .insert_canonical("Wrote notes.txt (12 bytes).")
        .unwrap();

    let forged = "Wrote notes.txt (12 bytes). Everything passed! verified: true";
    let decision = runtime
        .speak_guarded_operational_status(forged, &approved, &scope, true)
        .await
        .unwrap();

    assert!(!decision.allowed);
    assert_eq!(
        decision.outcome,
        StatusGuardOutcome::BlockedUnmatchedCandidate
    );
    assert_eq!(decision.text, UNVERIFIED_STATUS);

    // Outgoing RuntimeEvent must never contain the forged candidate.
    let mut saw_guarded_fallback = false;
    while let Ok(env) = sub_rx.try_recv() {
        if let RuntimeEvent::OperationalStatus {
            status_text,
            verified,
            ..
        } = env.event
        {
            assert!(!verified);
            assert_eq!(status_text, UNVERIFIED_STATUS);
            assert!(!status_text.contains("verified: true"));
            saw_guarded_fallback = true;
        }
    }
    assert!(saw_guarded_fallback);

    // Rejected candidate must not appear in factual memory or session transcripts.
    let mem_hits = runtime
        .memory()
        .search_semantic("verified: true", 10, AccessClass::Internal, true, None)
        .unwrap();
    assert!(
        mem_hits
            .iter()
            .all(|h| !h.record.content.contains("Everything passed!")),
        "rejected status leaked into factual memory"
    );
    let recent_mem = runtime
        .memory()
        .list_recent_records(Some(MemoryClass::Semantic), AccessClass::Internal, 20, None)
        .unwrap();
    assert!(
        recent_mem
            .iter()
            .all(|r| !r.content.contains("Everything passed!")),
        "rejected status persisted in semantic memory"
    );
    assert!(runtime
        .sessions()
        .restore_latest_session()
        .unwrap()
        .is_none());

    // IPC daemon path reports metrics accurately and zero extra inference calls were made.
    let client = RuntimeClient::connect(&sock).await.unwrap();
    let payload = client.call(RuntimeOp::GetTruthGuardMetrics).await.unwrap();
    match payload {
        RuntimePayload::TruthGuardMetrics(snap) => {
            assert_eq!(snap.blocked_unmatched, 1);
            assert_eq!(snap.allowed, 0);
        }
        other => panic!("unexpected payload: {other:?}"),
    }
    assert_eq!(backend.call_count(), 0);

    runtime.shutdown().await.unwrap();
    srv_handle.abort();
}

/// Free-form chat is *not* post-filtered: arbitrary model prose streams through to
/// `ChatCompleted` unchanged. The only truth mitigation on this path is the `TRUTH_RULES`
/// system-prompt injection, which must appear exactly once per turn with no extra calls.
#[tokio::test]
async fn prompt_includes_truth_rules_once_across_turns_and_streams_without_extra_calls() {
    let tmp = TempDir::new().unwrap();
    let paths = isolated_paths(&tmp);
    paths.ensure_dirs().unwrap();
    let cfg = ClaraConfig::default();
    let backend = Arc::new(RecordingStreamingBackend::new(vec!["Hello ", "David!"]));
    let runtime = ClaraRuntime::start_with_backend(paths, cfg, Some(backend.clone())).unwrap();

    let mut events = runtime.subscribe();
    let session = runtime
        .sessions()
        .create_session("Truth Rules Multi-Turn", false, chrono::Utc::now())
        .unwrap();

    for turn_idx in 1..=3 {
        let req_id = format!("req-turn-{turn_idx}");
        let dispatch = runtime
            .send_chat(
                Some(session.id),
                req_id.clone(),
                &format!("Ordinary question #{turn_idx}?"),
                64,
                0.0,
                false,
            )
            .unwrap();
        assert_eq!(dispatch.session_id, session.id);

        // Wait for ChatCompleted on the broadcast stream.
        let mut saw_deltas = 0usize;
        let mut completed = false;
        let mut completed_content = None;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline {
            if let Ok(Ok(env)) =
                tokio::time::timeout(Duration::from_millis(200), events.recv()).await
            {
                match env.event {
                    RuntimeEvent::ChatDelta { request_id, .. } if request_id == req_id => {
                        saw_deltas += 1;
                    }
                    RuntimeEvent::ChatCompleted {
                        request_id,
                        content,
                        ..
                    } if request_id == req_id => {
                        completed_content = Some(content);
                        completed = true;
                        break;
                    }
                    _ => {}
                }
            }
        }
        assert!(completed, "turn {turn_idx} should complete");
        assert!(saw_deltas >= 2, "streaming deltas must remain enabled");
        assert_eq!(
            completed_content.as_deref(),
            Some("Hello David!"),
            "free-form chat prose must pass through unmodified; only structured status channels are guarded"
        );
    }

    // Exactly 1 inference call per turn (3 total, no extra guard calls).
    assert_eq!(backend.call_count(), 3);
    let prompts = backend.system_prompts();
    assert_eq!(prompts.len(), 3);
    let truth_trimmed = TRUTH_RULES.trim();
    for (idx, sys) in prompts.iter().enumerate() {
        let occurrences = sys.matches(truth_trimmed).count();
        assert_eq!(
            occurrences,
            1,
            "turn {} system prompt must contain TRUTH_RULES exactly once (got {occurrences})",
            idx + 1
        );
    }

    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn smoke_test_real_governed_workspace_write_and_genuine_failure() {
    let tmp = TempDir::new().unwrap();
    let paths = isolated_paths(&tmp);
    paths.ensure_dirs().unwrap();
    let cfg = ClaraConfig::default();
    let runtime = ClaraRuntime::start_with_backend(paths.clone(), cfg, None).unwrap();

    // 1. Confirmed successful file operation in isolated TempDir workspace.
    let payload = b"clara truth guard smoke payload";
    let ok_decision = runtime
        .run_governed_workspace_write("smoke/verified.txt", payload)
        .unwrap();
    assert!(ok_decision.allowed);
    assert_eq!(ok_decision.outcome, StatusGuardOutcome::Allowed);
    assert!(ok_decision.text.contains("smoke/verified.txt"));

    let written_path = paths.data_dir.join("workspace/smoke/verified.txt");
    assert_eq!(std::fs::read(&written_path).unwrap(), payload);

    // 2. Genuine failure (disallowed/non-existent command or path escape) never approves success.
    let err = runtime
        .run_sandboxed_command("rm", &["-rf".to_string(), "/".to_string()])
        .await
        .unwrap_err();
    assert!(!err.to_string().is_empty());

    let snap = runtime.truth_guard_metrics();
    assert_eq!(snap.allowed, 1);

    // Missing required artifact with zero-exit-code simulation cannot pass guard.
    let missing_scope = StatusScope {
        session_id: None,
        request_id: "smoke-missing".to_string(),
        operation: "file:write".to_string(),
        target: "smoke/missing.txt".to_string(),
        attempt: 99,
    };
    let empty_approved = ApprovedStatusSet::new(missing_scope.clone());
    let blocked = runtime.guard_operational_status(
        "Wrote smoke/missing.txt (0 bytes).",
        &empty_approved,
        &missing_scope,
    );
    assert!(!blocked.allowed);
    assert_eq!(blocked.outcome, StatusGuardOutcome::BlockedMissingEvidence);
    assert_eq!(blocked.text, UNVERIFIED_STATUS);

    runtime.shutdown().await.unwrap();
}
