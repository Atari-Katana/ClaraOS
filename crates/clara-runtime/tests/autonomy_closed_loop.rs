//! End-to-end closed-loop autonomy integration tests for `ClaraRuntime`.
//!
//! Uses real `ClaraRuntime`, `MemoryEngine`, `CuriosityEngine`, `GoalGenerator`,
//! `Supervisor`, `InferenceScheduler`, `InferReasoner`, and `CognitiveLoop`
//! backed by real `SQLite` persistence in a `TempDir`.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration as StdDuration;

use chrono::{Duration, Utc};
use clara_cognition::{
    CognitiveBudget, CognitiveDecision, CognitiveLoop, CycleOutcome, InferReasoner,
};
use clara_core::{ClaraConfig, ClaraPaths};
use clara_inference::{
    GenerateRequest, GenerateResponse, InferenceBackend, Result as InferenceResult,
    TokenCountMethod, TokenUsage,
};
use clara_memory::{AccessClass, MemoryClass};
use clara_projects::GoalState;
use clara_runtime::ClaraRuntime;
use clara_supervisor::EventStatus;
use tempfile::TempDir;
use tokio::sync::{mpsc, watch};

struct StructuredModelBackend {
    response_json: String,
    calls: AtomicUsize,
}

impl StructuredModelBackend {
    fn new(response_json: impl Into<String>) -> Self {
        Self {
            response_json: response_json.into(),
            calls: AtomicUsize::new(0),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
}

impl InferenceBackend for StructuredModelBackend {
    fn generate<'a>(
        &'a self,
        _req: &'a GenerateRequest,
        _cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = InferenceResult<GenerateResponse>> + Send + 'a>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let content = self.response_json.clone();
        Box::pin(async move {
            Ok(GenerateResponse {
                content,
                finish_reason: Some("stop".to_string()),
                usage: TokenUsage {
                    prompt_tokens: 24,
                    completion_tokens: 18,
                    total_tokens: 42,
                },
                ttft_ms: 2.0,
                total_ms: 6.0,
                decode_tps: 300.0,
                backend_ttft_ms: Some(2.0),
                scheduler_queue_wait_ms: 0.2,
                end_to_end_tps: Some(300.0),
                engine_decode_tps: Some(300.0),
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
        self.calls.fetch_add(1, Ordering::Relaxed);
        let content = self.response_json.clone();
        Box::pin(async move {
            let _ = on_delta.send(content.clone()).await;
            Ok(GenerateResponse {
                content,
                finish_reason: Some("stop".to_string()),
                usage: TokenUsage {
                    prompt_tokens: 24,
                    completion_tokens: 18,
                    total_tokens: 42,
                },
                ttft_ms: 2.0,
                total_ms: 6.0,
                decode_tps: 300.0,
                backend_ttft_ms: Some(2.0),
                scheduler_queue_wait_ms: 0.2,
                end_to_end_tps: Some(300.0),
                engine_decode_tps: Some(300.0),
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

fn build_cognitive_loop(
    runtime: &ClaraRuntime,
    config: &ClaraConfig,
    budget: CognitiveBudget,
    now: chrono::DateTime<Utc>,
) -> CognitiveLoop {
    let scheduler = runtime
        .scheduler()
        .expect("runtime must have a configured InferenceScheduler");
    let model_name = config
        .inference
        .default_model
        .clone()
        .unwrap_or_else(|| "default".to_string());
    let reasoner = Arc::new(
        InferReasoner::with_persona(
            Arc::clone(scheduler),
            model_name,
            256,
            StdDuration::from_secs(10),
            config.persona_name.clone(),
            config.persona.clone(),
        )
        .with_autonomy(config.autonomy.clone()),
    );
    CognitiveLoop::new(
        Arc::clone(runtime.supervisor()),
        Arc::clone(runtime.memory()),
        reasoner,
        budget,
        now,
    )
    .with_goal_generator(Arc::clone(runtime.goals()))
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn idle_autonomy_closed_loop_completes_goal_and_persists_episodic_telemetry() {
    let tmp = TempDir::new().unwrap();
    let paths = test_paths(&tmp);
    let config = ClaraConfig::default();
    let now = Utc::now();

    let backend = Arc::new(StructuredModelBackend::new(
        r#"{"action":"record_insight","content":"Episodic telemetry continuity verified for autonomous curiosity goal.","subject_key":"episodic_telemetry_audit"}"#,
    ));
    let runtime = ClaraRuntime::start_with_backend(
        paths,
        config.clone(),
        Some(Arc::clone(&backend) as Arc<dyn InferenceBackend>),
    )
    .expect("runtime should start with real SQLite stores and scheduler");

    let cognitive_loop = build_cognitive_loop(&runtime, &config, CognitiveBudget::default(), now);

    // Confirm system starts idle with no pending supervisor events or goals.
    assert_eq!(
        runtime
            .supervisor()
            .store()
            .count_events(EventStatus::Pending)
            .unwrap(),
        0
    );
    assert!(runtime.goals().list_goals().unwrap().is_empty());

    // 1. Trigger a real internal drive/curiosity interest while idle and sync drives -> goals.
    let interest = runtime
        .curiosity()
        .propose_candidate(
            "Investigate episodic telemetry continuity",
            "Verify self-directed tasks retain motivational provenance",
            vec!["autonomy".to_string(), "telemetry".to_string()],
            0.9,
            now,
        )
        .expect("curiosity candidate should be accepted");

    let synced = runtime
        .sync_drives_to_goals(now)
        .expect("sync_drives_to_goals should emit and ingest drive signals");
    assert_eq!(synced, 1);

    // 2. Assert GoalGenerator created and prioritized a GoalRecord with priority_score > 0.0.
    let goals = runtime.goals().list_goals().unwrap();
    assert_eq!(goals.len(), 1);
    let goal = &goals[0];
    assert!(
        goal.priority_score > 0.0,
        "expected non-zero motivational weighting, got {}",
        goal.priority_score
    );
    assert_eq!(goal.drive_id, Some(interest.id));
    assert_eq!(goal.state, GoalState::Pending);

    // 3. Assert CognitiveLoop::step executes the goal via the idle autonomous path (no supervisor event)
    //    and produces a RecordInsight decision (emitting GoalStatus::Complete feedback).
    assert_eq!(
        runtime
            .supervisor()
            .store()
            .count_events(EventStatus::Pending)
            .unwrap(),
        0
    );
    let outcome = cognitive_loop.step(now).await.unwrap();
    assert!(
        matches!(
            outcome,
            CycleOutcome::Executed {
                decision: CognitiveDecision::RecordInsight { .. },
                ..
            }
        ),
        "expected Executed(RecordInsight), got {outcome:?}"
    );
    assert_eq!(backend.call_count(), 1);

    // 4. Assert GoalGenerator received GoalStatus::Complete and retired the goal to Completed.
    let retired_goal = runtime.goals().get_goal(goal.id).unwrap().unwrap();
    assert_eq!(retired_goal.state, GoalState::Completed);

    // Subsequent step with no new drives or events must rest without invoking inference.
    let idle_outcome = cognitive_loop
        .step(now + Duration::seconds(5))
        .await
        .unwrap();
    assert_eq!(idle_outcome, CycleOutcome::IdleRestraint);
    assert_eq!(backend.call_count(), 1);

    // 5. Assert MemoryEngine persisted ActionTelemetry in MemoryClass::Episodic and returns it
    //    from both query_action_telemetry and search_semantic.
    let telemetry_hits = runtime
        .memory()
        .query_action_telemetry("Investigate episodic telemetry continuity", 5, Some(now))
        .unwrap();
    assert_eq!(telemetry_hits.len(), 1);
    let telemetry_rec = &telemetry_hits[0].record;
    assert_eq!(telemetry_rec.memory_class, MemoryClass::Episodic);
    assert_eq!(
        telemetry_rec.source_provenance,
        "autonomous_action_telemetry"
    );
    assert!(telemetry_rec.content.contains(&goal.id.to_string()));
    assert!(telemetry_rec.content.contains(&interest.id.to_string()));
    assert!(telemetry_rec.content.contains("action=record_insight"));
    assert!(telemetry_rec.content.contains("outcome=complete"));

    let semantic_hits = runtime
        .memory()
        .search_semantic(
            "Autonomous action telemetry Investigate episodic telemetry continuity",
            10,
            AccessClass::Internal,
            false,
            Some(now),
        )
        .unwrap();
    assert!(
        semantic_hits
            .iter()
            .any(|h| h.record.id == telemetry_rec.id
                && h.record.memory_class == MemoryClass::Episodic),
        "expected search_semantic to return the persisted Episodic ActionTelemetry record"
    );

    runtime.shutdown().await.unwrap();
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn reactive_supervisor_event_preempts_goals_and_blocked_feedback_respects_bounds() {
    let tmp = TempDir::new().unwrap();
    let paths = test_paths(&tmp);
    let config = ClaraConfig::default();
    let base_now = Utc::now();

    // Backend returns `stay_idle`, which CognitiveLoop maps to GoalStatus::Blocked for goals.
    let backend = Arc::new(StructuredModelBackend::new(
        r#"{"action":"stay_idle","reason":"awaiting external verification"}"#,
    ));
    let runtime = ClaraRuntime::start_with_backend(
        paths,
        config.clone(),
        Some(Arc::clone(&backend) as Arc<dyn InferenceBackend>),
    )
    .expect("runtime should start");

    // Allow enough consecutive no-ops to exercise full GoalGenerator retry/subgoal depth bounds.
    let budget = CognitiveBudget {
        max_consecutive_noops: 32,
        ..CognitiveBudget::default()
    };
    let cognitive_loop = build_cognitive_loop(&runtime, &config, budget, base_now);

    // Propose an interest and sync it to GoalGenerator.
    let _interest = runtime
        .curiosity()
        .propose_candidate(
            "Deferred background exploration",
            "Should yield to reactive supervisor events and respect retry bounds",
            vec!["verification".to_string()],
            0.85,
            base_now,
        )
        .unwrap();
    assert_eq!(runtime.sync_drives_to_goals(base_now).unwrap(), 1);
    let root_goal = runtime.goals().list_goals().unwrap().pop().unwrap();
    assert_eq!(root_goal.state, GoalState::Pending);

    // 1. Schedule a reactive SupervisorEvent and verify it preempts the goal queue.
    runtime
        .supervisor()
        .store()
        .schedule_trigger(None, "reactive_interrupt", base_now, r#"{"urgent":true}"#)
        .unwrap();
    let preempt_outcome = cognitive_loop.step(base_now).await.unwrap();
    assert!(matches!(preempt_outcome, CycleOutcome::Executed { .. }));
    assert_eq!(backend.call_count(), 1);

    let still_pending = runtime.goals().get_goal(root_goal.id).unwrap().unwrap();
    assert_eq!(
        still_pending.state,
        GoalState::Pending,
        "reactive supervisor event must preempt the autonomous goal queue"
    );

    // 2. Now with no pending supervisor events, exercise Blocked feedback and cooldown/retry/depth bounds.
    //    Default GoalPolicy: max_retries = 3, max_subgoal_depth = 2, blocked_backoff_secs = 60.
    let mut cursor = base_now + Duration::seconds(1);

    // Depth 0, retry 1 -> Blocked with 60s cooldown.
    let out = cognitive_loop.step(cursor).await.unwrap();
    assert!(matches!(out, CycleOutcome::Executed { .. }));
    let g0 = runtime.goals().get_goal(root_goal.id).unwrap().unwrap();
    assert_eq!(g0.state, GoalState::Blocked);
    assert_eq!(g0.retry_count, 1);

    // Immediate step before cooldown expires must rest without thrashing or invoking inference.
    let calls_before_cooldown_check = backend.call_count();
    let restrained = cognitive_loop
        .step(cursor + Duration::seconds(5))
        .await
        .unwrap();
    assert_eq!(restrained, CycleOutcome::IdleRestraint);
    assert_eq!(backend.call_count(), calls_before_cooldown_check);

    // Depth 0, retry 2 (after 60s cooldown) -> Blocked with 120s cooldown.
    cursor += Duration::seconds(61);
    let out = cognitive_loop.step(cursor).await.unwrap();
    assert!(matches!(out, CycleOutcome::Executed { .. }));
    let g0 = runtime.goals().get_goal(root_goal.id).unwrap().unwrap();
    assert_eq!(g0.state, GoalState::Blocked);
    assert_eq!(g0.retry_count, 2);

    // Depth 0, retry 3 (after 120s cooldown) -> Abandoned + spawns depth 1 subgoal.
    cursor += Duration::seconds(121);
    let out = cognitive_loop.step(cursor).await.unwrap();
    assert!(matches!(out, CycleOutcome::Executed { .. }));
    let g0 = runtime.goals().get_goal(root_goal.id).unwrap().unwrap();
    assert_eq!(g0.state, GoalState::Abandoned);
    assert_eq!(g0.retry_count, 3);

    let all_goals = runtime.goals().list_goals().unwrap();
    let depth1_goal = all_goals
        .iter()
        .find(|g| g.parent_goal_id == Some(root_goal.id))
        .expect("depth 1 subgoal should be created after depth 0 exhausts retries");
    assert_eq!(depth1_goal.depth, 1);
    assert_eq!(depth1_goal.state, GoalState::Pending);

    // Exhaust depth 1 -> spawns depth 2.
    for backoff in [0_i64, 61, 121] {
        cursor += Duration::seconds(backoff);
        let out = cognitive_loop.step(cursor).await.unwrap();
        assert!(matches!(out, CycleOutcome::Executed { .. }));
    }
    let d1_after = runtime.goals().get_goal(depth1_goal.id).unwrap().unwrap();
    assert_eq!(d1_after.state, GoalState::Abandoned);

    let all_goals = runtime.goals().list_goals().unwrap();
    let depth2_goal = all_goals
        .iter()
        .find(|g| g.parent_goal_id == Some(depth1_goal.id))
        .expect("depth 2 subgoal should be created after depth 1 exhausts retries");
    assert_eq!(depth2_goal.depth, 2);
    assert_eq!(depth2_goal.state, GoalState::Pending);

    // Exhaust depth 2 -> Abandoned WITHOUT spawning depth 3 (respects max_subgoal_depth = 2).
    for backoff in [0_i64, 61, 121] {
        cursor += Duration::seconds(backoff);
        let out = cognitive_loop.step(cursor).await.unwrap();
        assert!(matches!(out, CycleOutcome::Executed { .. }));
    }
    let d2_after = runtime.goals().get_goal(depth2_goal.id).unwrap().unwrap();
    assert_eq!(d2_after.state, GoalState::Abandoned);

    let final_goals = runtime.goals().list_goals().unwrap();
    assert_eq!(
        final_goals.len(),
        3,
        "must not spawn depth 3 subgoal beyond max_subgoal_depth=2"
    );

    // Next step must return IdleRestraint without thrashing.
    let calls_at_exhaustion = backend.call_count();
    let final_idle = cognitive_loop
        .step(cursor + Duration::seconds(1000))
        .await
        .unwrap();
    assert_eq!(final_idle, CycleOutcome::IdleRestraint);
    assert_eq!(backend.call_count(), calls_at_exhaustion);

    runtime.shutdown().await.unwrap();
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn consolidation_promotes_procedural_memory_and_updates_baselines() {
    let tmp = TempDir::new().unwrap();
    let paths = test_paths(&tmp);
    let config = ClaraConfig::default();
    let base_now = Utc::now();

    let backend = Arc::new(StructuredModelBackend::new(
        r#"{"action":"record_insight","content":"Recurring verification check succeeded.","subject_key":"procedural_verification"}"#,
    ));
    let runtime = ClaraRuntime::start_with_backend(
        paths,
        config.clone(),
        Some(Arc::clone(&backend) as Arc<dyn InferenceBackend>),
    )
    .expect("runtime should start with real SQLite stores and scheduler");

    let cognitive_loop =
        build_cognitive_loop(&runtime, &config, CognitiveBudget::default(), base_now);

    let initial_offsets = runtime.curiosity().baseline_offsets().unwrap();
    assert_eq!(initial_offsets, (0.0, 0.0));
    assert!(runtime.goals().behavioral_profile().updated_at.is_none());

    // Propose two distinct curiosity interests, sync drives -> goals, and execute both goal cycles.
    let cycle_specs = [
        (
            "Verify sqlite backup integrity",
            "Check snapshot consistency after idle period",
            vec!["sqlite".to_string(), "backup".to_string()],
            base_now,
        ),
        (
            "Audit memory index latency",
            "Measure semantic lookup response time under load",
            vec!["latency".to_string(), "indexing".to_string()],
            base_now + Duration::seconds(10),
        ),
    ];

    for (title, rationale, tags, ts) in &cycle_specs {
        runtime
            .curiosity()
            .propose_candidate(title, rationale, tags.clone(), 0.9, *ts)
            .expect("curiosity candidate should be accepted");
    }

    assert_eq!(
        runtime
            .sync_drives_to_goals(base_now + Duration::seconds(10))
            .unwrap(),
        2
    );

    for (_, _, _, ts) in &cycle_specs {
        let outcome = cognitive_loop.step(*ts).await.unwrap();
        assert!(
            matches!(
                outcome,
                CycleOutcome::Executed {
                    decision: CognitiveDecision::RecordInsight { .. },
                    ..
                }
            ),
            "expected Executed(RecordInsight), got {outcome:?}"
        );
    }

    assert_eq!(backend.call_count(), 2);
    let completed_goals = runtime.goals().list_goals().unwrap();
    assert_eq!(completed_goals.len(), 2);
    assert!(completed_goals
        .iter()
        .all(|g| g.state == GoalState::Completed));

    // Confirm both ActionTelemetry records were persisted in MemoryClass::Episodic.
    let consolidation_now = base_now + Duration::seconds(30);
    let episodic = runtime
        .memory()
        .list_recent_records(
            Some(MemoryClass::Episodic),
            AccessClass::Internal,
            10,
            Some(consolidation_now),
        )
        .unwrap();
    let telemetry_count = episodic
        .iter()
        .filter(|r| r.source_provenance == "autonomous_action_telemetry")
        .count();
    assert_eq!(telemetry_count, 2);

    // Run consolidation cycle and verify procedural promotion + upward feedback routing.
    let feedback = runtime
        .run_consolidation_cycle(consolidation_now)
        .expect("run_consolidation_cycle should succeed");

    assert!(
        !feedback.promoted_patterns.is_empty(),
        "expected promoted_patterns to be non-empty, got {feedback:?}"
    );
    assert!(
        feedback
            .promoted_patterns
            .contains(&"record_insight".to_string()),
        "expected 'record_insight' in promoted_patterns, got {:?}",
        feedback.promoted_patterns
    );

    let procedural_records = runtime
        .memory()
        .list_recent_records(
            Some(MemoryClass::Procedural),
            AccessClass::Internal,
            10,
            Some(consolidation_now),
        )
        .unwrap();
    assert!(
        procedural_records
            .iter()
            .any(|r| r.memory_class == MemoryClass::Procedural
                && r.content.contains("record_insight")),
        "expected promoted MemoryClass::Procedural record in MemoryEngine, got {procedural_records:?}"
    );

    let (novelty_offset, relevance_offset) = runtime.curiosity().baseline_offsets().unwrap();
    assert!(
        (novelty_offset - feedback.novelty_baseline_delta).abs() < 1e-9,
        "expected novelty_offset ({novelty_offset}) to match delta ({})",
        feedback.novelty_baseline_delta
    );
    assert!(
        (relevance_offset - feedback.relevance_baseline_delta).abs() < 1e-9,
        "expected relevance_offset ({relevance_offset}) to match delta ({})",
        feedback.relevance_baseline_delta
    );
    assert!(
        relevance_offset > 0.0,
        "expected positive relevance_offset after pattern promotion, got {relevance_offset}"
    );

    let profile = runtime.goals().behavioral_profile();
    assert_eq!(profile.updated_at, Some(consolidation_now));

    runtime.shutdown().await.unwrap();
}
