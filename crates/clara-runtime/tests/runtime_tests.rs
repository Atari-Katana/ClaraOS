//! Integration tests for `clara-runtime`.

use std::future::Future;
use std::os::unix::fs::PermissionsExt;
use std::pin::Pin;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use chrono::Utc;
use clara_bureau::BureauRole;
use clara_core::temporal::Actor;
use clara_core::{ClaraConfig, ClaraPaths};
use clara_governor::AutonomyControlState;
use clara_inference::{
    ChatMessage, GenerateRequest, GenerateResponse, InferenceBackend, Result as InferenceResult,
    TokenCountMethod, TokenUsage,
};
use clara_memory::{AccessClass, MemoryClass, NewMemory, VerificationStatus};
use clara_projects::{ProjectStatus, ProjectTaskNode};
use clara_runtime::{
    ClaraRuntime, NamespaceLock, RuntimeClient, RuntimeError, RuntimeEvent, RuntimeOp,
    RuntimePayload, RuntimeServer,
};
use tempfile::TempDir;
use tokio::sync::{mpsc, watch};

struct MockBackend {
    chunks: Vec<String>,
}

impl MockBackend {
    fn new(chunks: Vec<&str>) -> Self {
        Self {
            chunks: chunks.into_iter().map(String::from).collect(),
        }
    }
}

impl InferenceBackend for MockBackend {
    fn generate<'a>(
        &'a self,
        _req: &'a GenerateRequest,
        _cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = InferenceResult<GenerateResponse>> + Send + 'a>> {
        let full = self.chunks.concat();
        Box::pin(async move {
            Ok(GenerateResponse {
                content: full,
                finish_reason: Some("stop".to_string()),
                usage: TokenUsage {
                    prompt_tokens: 12,
                    completion_tokens: 4,
                    total_tokens: 16,
                },
                ttft_ms: 5.0,
                total_ms: 15.0,
                decode_tps: 200.0,
                backend_ttft_ms: Some(5.0),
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
        _req: &'a GenerateRequest,
        _cancel_rx: watch::Receiver<bool>,
        on_delta: mpsc::Sender<String>,
    ) -> Pin<Box<dyn Future<Output = InferenceResult<GenerateResponse>> + Send + 'a>> {
        let chunks = self.chunks.clone();
        Box::pin(async move {
            let mut full = String::new();
            for c in &chunks {
                full.push_str(c);
                let _ = on_delta.send(c.clone()).await;
            }
            Ok(GenerateResponse {
                content: full,
                finish_reason: Some("stop".to_string()),
                usage: TokenUsage {
                    prompt_tokens: 12,
                    completion_tokens: chunks.len(),
                    total_tokens: 12 + chunks.len(),
                },
                ttft_ms: 4.0,
                total_ms: 12.0,
                decode_tps: 250.0,
                backend_ttft_ms: Some(4.0),
                scheduler_queue_wait_ms: 0.5,
                end_to_end_tps: Some(250.0),
                engine_decode_tps: Some(250.0),
                reasoning_tokens: 0,
                token_count_method: TokenCountMethod::BackendUsage,
                cancellation_delay_ms: None,
            })
        })
    }
}

fn test_paths(root: &TempDir) -> ClaraPaths {
    let base = root.path();
    ClaraPaths {
        config_dir: base.join("config"),
        data_dir: base.join("data"),
        state_dir: base.join("state"),
        cache_dir: base.join("cache"),
        config_file: base.join("config/clara.toml"),
    }
}

#[test]
fn namespace_lock_converges_on_single_owner() {
    let dir_a = TempDir::new().unwrap();
    let dir_b = TempDir::new().unwrap();

    let lock_a1 = NamespaceLock::acquire(dir_a.path()).expect("first owner should acquire lock");
    let err = NamespaceLock::acquire(dir_a.path())
        .expect_err("second owner on same namespace must fail with AlreadyOwned");
    assert!(
        matches!(err, RuntimeError::AlreadyOwned(_)),
        "expected AlreadyOwned, got {err:?}"
    );

    // Separate namespace succeeds concurrently.
    let lock_b = NamespaceLock::acquire(dir_b.path()).expect("separate namespace should succeed");

    // Dropping lock_a1 releases the namespace for a new owner.
    drop(lock_a1);
    let _lock_a2 =
        NamespaceLock::acquire(dir_a.path()).expect("lock should be acquirable after drop");
    drop(lock_b);
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn ipc_socket_restricts_permissions_and_replays_events_without_duplicating_turns() {
    let tmp = TempDir::new().unwrap();
    let paths = test_paths(&tmp);
    let config = ClaraConfig::default();
    let backend: Arc<dyn InferenceBackend> =
        Arc::new(MockBackend::new(vec!["Hello ", "from ", "Clara!"]));

    let runtime = ClaraRuntime::start_with_backend(paths.clone(), config, Some(backend))
        .expect("runtime should start");
    let server =
        RuntimeServer::bind(&paths.state_dir, Arc::clone(&runtime)).expect("server should bind");
    let sock_path = server.sock_path().to_path_buf();

    let mode = std::fs::metadata(&sock_path)
        .expect("socket metadata")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600, "IPC socket permissions must be 0o600");

    let _server_handle = server.spawn();

    let client = RuntimeClient::connect(&sock_path)
        .await
        .expect("client should connect");

    let ack = client
        .call(RuntimeOp::SendChat {
            session_id: None,
            request_id: "req-ipc-1".to_string(),
            content: "Hi Clara".to_string(),
            max_tokens: 64,
            temperature: 0.2,
            fresh_context: false,
        })
        .await
        .expect("SendChat should succeed");

    let session_id = match ack {
        RuntimePayload::ChatAccepted {
            session_id,
            request_id,
            ..
        } => {
            assert_eq!(request_id, "req-ipc-1");
            session_id
        }
        other => panic!("expected ChatAccepted, got {other:?}"),
    };

    // Wait for completion via SubscribeEvents from seq 0.
    let mut sub = client
        .subscribe_events(0)
        .await
        .expect("subscribe_events should succeed");
    let mut completed_content = None;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline {
        if let Ok(Ok(Some(env))) = tokio::time::timeout(Duration::from_secs(2), sub.next()).await {
            if let RuntimeEvent::ChatCompleted {
                request_id,
                content,
                ..
            } = env.event
            {
                if request_id == "req-ipc-1" {
                    completed_content = Some(content);
                    break;
                }
            }
        }
    }
    assert_eq!(
        completed_content.as_deref(),
        Some("Hello from Clara!"),
        "expected ChatCompleted event"
    );

    // RestoreSession + replaying SubscribeEvents(since_seq=0) must not duplicate turns.
    let restored = client
        .call(RuntimeOp::RestoreSession)
        .await
        .expect("RestoreSession should succeed");
    match restored {
        RuntimePayload::SessionRestored { session, turns } => {
            let s = session.expect("session should exist");
            assert_eq!(s.id, session_id);
            assert_eq!(
                turns.len(),
                2,
                "expected exactly 1 user turn + 1 assistant turn, got {}",
                turns.len()
            );
        }
        other => panic!("expected SessionRestored, got {other:?}"),
    }

    let mut sub_replay = client
        .subscribe_events(0)
        .await
        .expect("replay subscribe should succeed");
    let mut completed_events = 0_usize;
    while let Ok(Ok(Some(env))) =
        tokio::time::timeout(Duration::from_millis(100), sub_replay.next()).await
    {
        if matches!(env.event, RuntimeEvent::ChatCompleted { .. }) {
            completed_events += 1;
        }
    }
    assert_eq!(completed_events, 1, "replay should emit ChatCompleted once");

    let turns_after = client
        .call(RuntimeOp::ListTurns {
            session_id,
            limit: 50,
            offset: 0,
        })
        .await
        .expect("ListTurns should succeed");
    match turns_after {
        RuntimePayload::Turns(turns) => assert_eq!(turns.len(), 2),
        other => panic!("expected Turns, got {other:?}"),
    }

    runtime.shutdown().await.expect("shutdown should succeed");
}

struct RecordingBackend {
    chunks: Vec<String>,
    recorded_prompts: Arc<StdMutex<Vec<Vec<ChatMessage>>>>,
}

impl RecordingBackend {
    fn new(chunks: Vec<&str>, recorded_prompts: Arc<StdMutex<Vec<Vec<ChatMessage>>>>) -> Self {
        Self {
            chunks: chunks.into_iter().map(String::from).collect(),
            recorded_prompts,
        }
    }
}

impl InferenceBackend for RecordingBackend {
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
        _cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = InferenceResult<GenerateResponse>> + Send + 'a>> {
        self.recorded_prompts
            .lock()
            .unwrap()
            .push(req.messages.clone());
        let full = self.chunks.concat();
        Box::pin(async move {
            Ok(GenerateResponse {
                content: full,
                finish_reason: Some("stop".to_string()),
                usage: TokenUsage {
                    prompt_tokens: 12,
                    completion_tokens: 4,
                    total_tokens: 16,
                },
                ttft_ms: 5.0,
                total_ms: 15.0,
                decode_tps: 200.0,
                backend_ttft_ms: Some(5.0),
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
        _cancel_rx: watch::Receiver<bool>,
        on_delta: mpsc::Sender<String>,
    ) -> Pin<Box<dyn Future<Output = InferenceResult<GenerateResponse>> + Send + 'a>> {
        self.recorded_prompts
            .lock()
            .unwrap()
            .push(req.messages.clone());
        let chunks = self.chunks.clone();
        Box::pin(async move {
            let mut full = String::new();
            for c in &chunks {
                full.push_str(c);
                let _ = on_delta.send(c.clone()).await;
            }
            Ok(GenerateResponse {
                content: full,
                finish_reason: Some("stop".to_string()),
                usage: TokenUsage {
                    prompt_tokens: 12,
                    completion_tokens: chunks.len(),
                    total_tokens: 12 + chunks.len(),
                },
                ttft_ms: 4.0,
                total_ms: 12.0,
                decode_tps: 250.0,
                backend_ttft_ms: Some(4.0),
                scheduler_queue_wait_ms: 0.5,
                end_to_end_tps: Some(250.0),
                engine_decode_tps: Some(250.0),
                reasoning_tokens: 0,
                token_count_method: TokenCountMethod::BackendUsage,
                cancellation_delay_ms: None,
            })
        })
    }
}

async fn wait_for_chat_completed(
    rx: &mut tokio::sync::broadcast::Receiver<clara_runtime::RuntimeEventEnvelope>,
    target_request_id: &str,
) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline {
        if let Ok(Ok(env)) = tokio::time::timeout(Duration::from_secs(2), rx.recv()).await {
            if let RuntimeEvent::ChatCompleted { request_id, .. } = env.event {
                if request_id == target_request_id {
                    return;
                }
            }
        }
    }
    panic!("timed out waiting for ChatCompleted for {target_request_id}");
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn send_chat_persists_episodic_memories_and_retrieves_private_and_internal_memories() {
    let tmp = TempDir::new().unwrap();
    let paths = test_paths(&tmp);
    let mut config = ClaraConfig::default();
    config.persona.bio = "A meticulous systems researcher.".to_string();

    let recorded_prompts: Arc<StdMutex<Vec<Vec<ChatMessage>>>> =
        Arc::new(StdMutex::new(Vec::new()));
    let backend: Arc<dyn InferenceBackend> = Arc::new(RecordingBackend::new(
        vec!["Noted, ", "Cobalt-42 ", "acknowledged."],
        Arc::clone(&recorded_prompts),
    ));

    let runtime = ClaraRuntime::start_with_backend(paths.clone(), config.clone(), Some(backend))
        .expect("runtime should start");

    // Seed a PrivateUser memory that should be retrieved on send_chat.
    let now = Utc::now();
    runtime
        .memory()
        .write_record(NewMemory {
            memory_class: MemoryClass::Semantic,
            content: "PrivateUser note: the launch codename is Cobalt-42.".to_string(),
            subject_key: None,
            actor: Actor::User,
            source_provenance: "test_seed".to_string(),
            untrusted_source: false,
            observed_at: now,
            valid_from: Some(now),
            valid_until: None,
            confidence: 1.0,
            verification_status: VerificationStatus::Verified,
            access_class: AccessClass::PrivateUser,
            project_id: None,
            event_id: None,
            idempotency_key: None,
        })
        .expect("seed PrivateUser memory");

    let mut rx = runtime.subscribe();
    let ack1 = runtime
        .send_chat(
            None,
            "req-mem-1".to_string(),
            "What is the Cobalt-42 codename?",
            64,
            0.0,
            false,
        )
        .expect("first send_chat should succeed");
    wait_for_chat_completed(&mut rx, &ack1.request_id).await;

    // Verify first prompt used persona.assemble_chat_system_prompt and retrieved the PrivateUser memory.
    {
        let prompts = recorded_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 1);
        let system_content = &prompts[0][0].content;
        assert!(
            system_content.contains("A meticulous systems researcher."),
            "expected persona bio in system prompt, got: {system_content}"
        );
        assert!(
            system_content.contains("Cobalt-42"),
            "expected PrivateUser memory in system prompt, got: {system_content}"
        );
    }

    // Verify episodic memories (User + Clara) were persisted with AccessClass::Internal.
    let hits = runtime
        .memory()
        .search_semantic(
            "Cobalt-42",
            10,
            AccessClass::Internal,
            false,
            Some(Utc::now()),
        )
        .expect("search_semantic should succeed");
    assert!(
        hits.iter()
            .any(|h| h.record.memory_class == MemoryClass::Episodic
                && h.record.content == "User: What is the Cobalt-42 codename?"),
        "expected User episodic memory, got: {hits:?}"
    );
    assert!(
        hits.iter()
            .any(|h| h.record.memory_class == MemoryClass::Episodic
                && h.record.content == "Clara: Noted, Cobalt-42 acknowledged."),
        "expected Clara episodic memory, got: {hits:?}"
    );

    // Test live reconfiguration via RuntimeOp::Configure over IPC.
    let server =
        RuntimeServer::bind(&paths.state_dir, Arc::clone(&runtime)).expect("server should bind");
    let sock_path = server.sock_path().to_path_buf();
    let _server_handle = server.spawn();

    let client = RuntimeClient::connect(&sock_path)
        .await
        .expect("client should connect");
    let mut updated_config = config;
    updated_config.persona_name = "Clara Prime".to_string();
    updated_config.persona.bio = "Updated live persona biography.".to_string();
    updated_config.inference.max_context_tokens = 8192;

    let resp = client
        .call(RuntimeOp::Configure {
            core_config: Box::new(updated_config),
        })
        .await
        .expect("Configure should succeed");
    assert!(matches!(resp, RuntimePayload::Status(_)));
    assert_eq!(runtime.config().persona_name, "Clara Prime");
    assert_eq!(runtime.config().inference.max_context_tokens, 8192);

    // Start a new session with fresh_context=false so MemoryEngine retrieval is active;
    // the second prompt must retrieve the Internal episodic memories via MemoryEngine.
    let followup_session = runtime
        .new_session(Some("Follow-up"), false)
        .expect("new_session should succeed");
    let ack2 = runtime
        .send_chat(
            Some(followup_session.id),
            "req-mem-2".to_string(),
            "Did you acknowledge Cobalt-42 earlier?",
            64,
            0.0,
            false,
        )
        .expect("second send_chat should succeed");
    wait_for_chat_completed(&mut rx, &ack2.request_id).await;

    {
        let prompts = recorded_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        let system_content = &prompts[1][0].content;
        assert!(
            system_content.contains("Clara Prime"),
            "expected updated persona_name in system prompt, got: {system_content}"
        );
        assert!(
            system_content.contains("Updated live persona biography."),
            "expected updated persona bio in system prompt, got: {system_content}"
        );
        assert!(
            system_content.contains("Clara: Noted, Cobalt-42 acknowledged.")
                || system_content.contains("User: What is the Cobalt-42 codename?"),
            "expected persisted Internal episodic memory in subsequent prompt, got: {system_content}"
        );
    }

    runtime.shutdown().await.expect("shutdown should succeed");
}

#[tokio::test]
async fn runtime_routes_chat_through_scheduler_and_stop_preserves_project() {
    let tmp = TempDir::new().unwrap();
    let paths = test_paths(&tmp);
    let config = ClaraConfig::default();
    let backend: Arc<dyn InferenceBackend> =
        Arc::new(MockBackend::new(vec!["Scheduled ", "reply."]));

    let runtime = ClaraRuntime::start_with_backend(paths.clone(), config, Some(backend))
        .expect("runtime should start");

    // 1. SendChat routes through InferenceScheduler and completes.
    let mut rx = runtime.subscribe();
    let ack = runtime
        .send_chat(
            None,
            "req-sched-1".to_string(),
            "Test scheduler",
            64,
            0.0,
            false,
        )
        .expect("send_chat should succeed");

    let mut got_completed = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline {
        if let Ok(Ok(env)) = tokio::time::timeout(Duration::from_secs(2), rx.recv()).await {
            if let RuntimeEvent::ChatCompleted {
                request_id,
                content,
                ..
            } = env.event
            {
                if request_id == ack.request_id {
                    assert_eq!(content, "Scheduled reply.");
                    got_completed = true;
                    break;
                }
            }
        }
    }
    assert!(got_completed, "chat should complete via scheduler");

    // 2. Create a project and test StopProject -> ResumeProject -> StepProjects.
    let now = Utc::now();
    runtime
        .governor()
        .set_control_state(AutonomyControlState::Enabled, now)
        .expect("enable autonomy");

    let interest = runtime
        .curiosity()
        .propose_candidate(
            "Verify runtime project lifecycle",
            "Ensure stop preserves project and resume allows stepping",
            vec!["runtime".to_string()],
            0.9,
            now,
        )
        .expect("propose_candidate should succeed");

    let project = runtime
        .projects()
        .propose_from_interest(
            runtime.curiosity(),
            &interest,
            &[ProjectTaskNode {
                title: "Draft verification note".to_string(),
                role: BureauRole::Researcher,
                estimated_minutes: 10,
                depends_on_indices: vec![],
            }],
            1000,
            now,
        )
        .expect("propose_from_interest should succeed");

    // Step once while active: advances the project and produces an artifact.
    let (adv_initial, summary) = runtime
        .evaluate_projects()
        .expect("evaluate_projects should succeed");
    assert_eq!(adv_initial, Some(project.id), "summary: {summary}");

    let stop_gen = runtime
        .stop_project(project.id, Some("operator pause"))
        .expect("stop_project should succeed");
    assert!(stop_gen >= 1);

    let stopped = runtime
        .projects()
        .get_project(project.id)
        .expect("stopped project must still exist");
    assert_eq!(stopped.status, ProjectStatus::Stopped);

    // Stepping while stopped must not advance the stopped project.
    let (adv_while_stopped, _) = runtime
        .evaluate_projects()
        .expect("evaluate_projects should succeed");
    assert!(
        adv_while_stopped.is_none(),
        "stopped project must not advance"
    );

    // Resume preserves the project and restores Active status.
    let resume_gen = runtime
        .resume_project(project.id)
        .expect("resume_project should succeed");
    assert!(resume_gen > stop_gen);

    let resumed = runtime
        .projects()
        .get_project(project.id)
        .expect("resumed project must still exist");
    assert_eq!(resumed.status, ProjectStatus::Active);

    runtime.shutdown().await.expect("shutdown should succeed");
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn governance_and_context_ipc_end_to_end() {
    use clara_governor::RetentionPolicy;
    use clara_memory::{AccessClass, MemoryClass, NewMemory, VerificationStatus};

    let tmp = TempDir::new().unwrap();
    let paths = test_paths(&tmp);
    let runtime = ClaraRuntime::start_with_backend(paths.clone(), ClaraConfig::default(), None)
        .expect("runtime starts");
    let server = RuntimeServer::bind(&paths.state_dir, Arc::clone(&runtime)).expect("server binds");
    let sock_path = server.sock_path().to_path_buf();
    let server_handle = server.spawn();

    let rec = runtime
        .memory()
        .write_record(NewMemory {
            memory_class: MemoryClass::Semantic,
            content: "Original memory content for governance test".to_string(),
            subject_key: None,
            actor: Actor::User,
            source_provenance: "test".to_string(),
            untrusted_source: false,
            observed_at: Utc::now(),
            valid_from: Some(Utc::now()),
            valid_until: None,
            confidence: 1.0,
            verification_status: VerificationStatus::Verified,
            access_class: AccessClass::PrivateUser,
            project_id: None,
            event_id: None,
            idempotency_key: None,
        })
        .unwrap();

    let client = RuntimeClient::connect(&sock_path).await.unwrap();

    let RuntimePayload::ContextStatus(status) = client
        .call(RuntimeOp::GetContextStatus)
        .await
        .unwrap()
    else {
        panic!("expected ContextStatus");
    };
    assert_eq!(status.persistence_health, "ok");

    let RuntimePayload::MemoryRecords(found) = client
        .call(RuntimeOp::InspectMemorySources {
            query: Some("governance".to_string()),
            limit: 10,
        })
        .await
        .unwrap()
    else {
        panic!("expected MemoryRecords");
    };
    assert!(found.iter().any(|m| m.id == rec.id));

    client
        .call(RuntimeOp::PinMemory {
            memory_id: rec.id,
            pinned: true,
        })
        .await
        .unwrap();

    let RuntimePayload::MemoryRecord(corrected) = client
        .call(RuntimeOp::CorrectMemory {
            target_id: rec.id,
            corrected_content: "Corrected memory content".to_string(),
            reason: "user correction".to_string(),
        })
        .await
        .unwrap()
    else {
        panic!("expected MemoryRecord");
    };
    assert_eq!(corrected.content, "Corrected memory content");

    let policy = RetentionPolicy {
        enabled: true,
        policy_version: 1,
        eligible_classes: vec!["memory".to_string()],
        min_age_secs: 0,
        recent_turns_protected: 10,
        max_records_per_sweep: 10,
        max_uncompressed_bytes_per_sweep: 100_000,
        max_fraction_bps_per_sweep: 10_000,
        max_uncompressed_bytes_per_24h: 100_000,
        allow_pinned: false,
        grace_period_secs: 3600,
        storage_high_water_bytes: 0,
    };
    let grant = None;
    client
        .call(RuntimeOp::SetRetentionPolicy { policy, grant })
        .await
        .unwrap();

    // Pinned record should be excluded from non-explicit sweep preview.
    let RuntimePayload::DeletionPlan(plan) = client
        .call(RuntimeOp::PreviewRetentionSweep {
            reason: "routine sweep".to_string(),
            explicit_forget: false,
            target_ids: vec![rec.id],
        })
        .await
        .unwrap()
    else {
        panic!("expected DeletionPlan");
    };
    assert!(plan.items.is_empty());
    assert_eq!(plan.excluded_ids, vec![rec.id.to_string()]);

    // Unpin, preview, execute tombstone, then restore.
    client
        .call(RuntimeOp::PinMemory {
            memory_id: rec.id,
            pinned: false,
        })
        .await
        .unwrap();

    let RuntimePayload::DeletionPlan(plan2) = client
        .call(RuntimeOp::PreviewRetentionSweep {
            reason: "routine sweep".to_string(),
            explicit_forget: false,
            target_ids: vec![rec.id],
        })
        .await
        .unwrap()
    else {
        panic!("expected DeletionPlan");
    };
    assert_eq!(plan2.items.len(), 1);

    let RuntimePayload::RetentionSweepExecuted { deleted_count } = client
        .call(RuntimeOp::ExecuteRetentionSweep {
            plan: plan2,
            explicit_grant: None,
        })
        .await
        .unwrap()
    else {
        panic!("expected RetentionSweepExecuted");
    };
    assert_eq!(deleted_count, 1);

    client
        .call(RuntimeOp::RestoreTombstoned { memory_id: rec.id })
        .await
        .unwrap();

    let RuntimePayload::CheckpointCreated {
        checkpoint_dir,
        files,
    } = client
        .call(RuntimeOp::CreateContextCheckpoint)
        .await
        .unwrap()
    else {
        panic!("expected CheckpointCreated");
    };
    assert_eq!(files.len(), 4);
    for f in &files {
        assert!(std::path::Path::new(&checkpoint_dir).join(f).exists());
    }

    let RuntimePayload::EmotionState {
        state: emotion_state,
        label: emotion_label,
        ..
    } = client.call(RuntimeOp::GetEmotionState).await.unwrap()
    else {
        panic!("expected EmotionState");
    };
    assert_eq!(emotion_state.label(), emotion_label);

    let RuntimePayload::SandboxCapabilities(caps) = client
        .call(RuntimeOp::GetSandboxCapabilities)
        .await
        .unwrap()
    else {
        panic!("expected SandboxCapabilities");
    };
    assert!(!caps.bwrap_path.is_empty());

    client.call(RuntimeOp::RevokeRetentionPolicy).await.unwrap();
    client.call(RuntimeOp::Shutdown).await.unwrap();
    let _ = server_handle.await;
}
