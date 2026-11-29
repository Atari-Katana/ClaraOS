//! Section 7 Mandatory End-to-End Acceptance Scenario (live Dreadnought + all subsystems).
//!
//! Run with:
//! `DREADNOUGHT_BIN=/path/to/dreadnought CLARA_TEST_MODEL=/path/to/model.gguf cargo run --release --offline -p clara-bench --example e2e_acceptance`

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use chrono::{Duration as ChronoDuration, NaiveTime, Utc};
use clara_bureau::{BureauRole, BureauRuntime, BureauStore, DreadnoughtBureauExecutor};
use clara_conversation::{ConversationCoordinator, DreadnoughtChatResponder};
use clara_core::temporal::{Actor, CalendarEvent, Ownership, RecordMeta, RoutineDefinition};
use clara_core::ClaraPaths;
use clara_curiosity::{CuriosityEngine, CuriosityPolicy};
use clara_inference::{InferenceScheduler, LlamaCppBackend, LlamaCppConfig};
use clara_memory::{
    AccessClass, LexicalHashEmbedder, MemoryClass, MemoryEngine, NewMemory, VerificationStatus,
};
use clara_observatory::{BehaviorOrigin, NewObservation, ObservationCategory, ObservatoryStore};
use clara_projects::{ProjectManager, ProjectStatus, ProjectTaskNode};
use clara_sandbox::{SandboxPolicy, SandboxRunner};
use clara_supervisor::{ResourceQuota, Supervisor, SupervisorStore};
use clara_ui::ClaraUiModel;
use clara_uto::{RecurrencePattern, TemporalStore};
use tempfile::TempDir;
use tokio::sync::watch;

#[tokio::main]
#[allow(clippy::too_many_lines)]
async fn main() {
    let model = std::env::var("CLARA_TEST_MODEL")
        .unwrap_or_else(|_| "Qwen3.8-27B-IQ3_XXS.gguf".to_string());

    let tmp = TempDir::new().unwrap();
    let now = Utc::now();

    let mut env = BTreeMap::new();
    for (k, sub) in [
        ("CLARA_CONFIG_HOME", "cfg"),
        ("CLARA_DATA_HOME", "data"),
        ("CLARA_STATE_HOME", "state"),
        ("CLARA_CACHE_HOME", "cache"),
    ] {
        env.insert(k.to_string(), tmp.path().join(sub).display().to_string());
    }
    let paths = ClaraPaths::resolve_with_env(&env).unwrap();
    paths.ensure_dirs().unwrap();

    // 1. Initialize all durable stores + Dreadnought
    let sup_store =
        Arc::new(SupervisorStore::open(&paths.data_dir.join("supervisor.sqlite3")).unwrap());
    let (sup, _) = Supervisor::start(sup_store, ResourceQuota::default()).unwrap();
    let sup = Arc::new(sup);

    let mem = Arc::new(
        MemoryEngine::open(
            &paths.data_dir.join("memory.sqlite3"),
            Arc::new(LexicalHashEmbedder::default()),
        )
        .unwrap(),
    );
    let uto = Arc::new(TemporalStore::open(&paths.data_dir.join("uto.sqlite3")).unwrap());
    let obs =
        Arc::new(ObservatoryStore::open(&paths.data_dir.join("observatory.sqlite3")).unwrap());

    // Seed conflicting memory claims so Curiosity discovers a real gap
    for c in [
        "Local inference latency is 40ms with Q8_0",
        "Local inference latency is 220ms under contention",
    ] {
        mem.write_record(NewMemory {
            memory_class: MemoryClass::Working,
            content: c.into(),
            subject_key: Some("inference_latency_gap".into()),
            actor: Actor::Clara,
            source_provenance: "telemetry".into(),
            untrusted_source: false,
            observed_at: now,
            valid_from: None,
            valid_until: None,
            confidence: 0.75,
            verification_status: VerificationStatus::Unverified,
            access_class: AccessClass::Internal,
            project_id: None,
            event_id: None,
            idempotency_key: None,
        })
        .unwrap();
    }

    let lc_cfg =
        LlamaCppConfig::isolated(&paths.state_dir, Some(PathBuf::from(model)), 2048).unwrap();
    let backend = Arc::new(LlamaCppBackend::new(lc_cfg));
    backend.start().await.unwrap();

    let sched = Arc::new(InferenceScheduler::new(Arc::clone(&backend), 16));
    let (stop_tx, stop_rx) = watch::channel(false);
    let sched_w = Arc::clone(&sched);
    let worker = tokio::spawn(async move { sched_w.run_worker(stop_rx).await });

    // 2. Discover interest from memory gap
    let curiosity = CuriosityEngine::open(
        &paths.data_dir.join("curiosity.sqlite3"),
        Arc::clone(&mem),
        CuriosityPolicy::default(),
    )
    .unwrap();
    let interests = curiosity.form_interests_from_memory_gaps(now).unwrap();
    let interest = &interests[0];
    let mut prev_tokens = {
        let (pt, ct) = sched.token_totals();
        pt + ct
    };
    obs.record(NewObservation {
        recorded_at: now,
        origin: BehaviorOrigin::AutonomousChoice,
        category: ObservationCategory::InterestFormation,
        actor: Actor::Clara,
        summary: format!("Discovered interest: {}", interest.title),
        tokens_cost: prev_tokens,
    })
    .unwrap();

    // 3. User creates a ProtectedUser calendar appointment; Clara consults Calendar & schedules around it
    let user_appt = CalendarEvent {
        meta: RecordMeta::new(Ownership::ProtectedUser, Actor::User, now),
        title: "User Protected Meeting".into(),
        starts_at: now + ChronoDuration::hours(1),
        ends_at: now + ChronoDuration::hours(2),
        all_day: false,
        timezone: "America/Chicago".into(),
        location: None,
        recurrence_rule: None,
        linked_task_id: None,
    };
    uto.create_event(&user_appt).unwrap();

    // 4. Create Project + TODO DAG + Routine + Calendar reservation
    let bureau_store = Arc::new(BureauStore::open(&paths.data_dir.join("bureau.sqlite3")).unwrap());
    let bureau_exec = Arc::new(DreadnoughtBureauExecutor::new(
        Arc::clone(&sched),
        "qwen3.5-0.8b",
        Duration::from_secs(120),
    ));
    let bureau = Arc::new(BureauRuntime::new(
        bureau_store,
        Arc::clone(&mem),
        bureau_exec,
    ));
    let proj_mgr = ProjectManager::open(
        &paths.data_dir.join("projects.sqlite3"),
        paths.data_dir.join("artifacts"),
        Arc::clone(&uto),
        bureau,
    )
    .unwrap();

    let proj = proj_mgr
        .propose_from_interest(
            &curiosity,
            interest,
            &[
                ProjectTaskNode {
                    title: "Analyze latency measurements".into(),
                    role: BureauRole::Researcher,
                    estimated_minutes: 25,
                    depends_on_indices: vec![],
                },
                ProjectTaskNode {
                    title: "Write latency summary artifact".into(),
                    role: BureauRole::Engineer,
                    estimated_minutes: 20,
                    depends_on_indices: vec![0],
                },
            ],
            2000,
            now,
        )
        .unwrap();

    let clara_slot = uto
        .schedule_clara_event_avoiding_protected(CalendarEvent {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: "Clara Project Work Session".into(),
            starts_at: now + ChronoDuration::minutes(90),
            ends_at: now + ChronoDuration::minutes(120),
            all_day: false,
            timezone: "America/Chicago".into(),
            location: None,
            recurrence_rule: None,
            linked_task_id: Some(proj.task_ids[0]),
        })
        .unwrap();
    assert_eq!(clara_slot.starts_at, user_appt.ends_at);

    let routine = RoutineDefinition {
        meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
        title: "Daily Latency Audit".into(),
        pattern: "daily".into(),
        timezone: "America/Chicago".into(),
        flexible: true,
        min_duration_minutes: 15,
        max_duration_minutes: 30,
        linked_task_id: Some(proj.task_ids[0]),
    };
    uto.create_routine(&routine, &RecurrencePattern::Daily)
        .unwrap();
    let _ = uto
        .materialize_routine_occurrences(
            routine.meta.id,
            NaiveTime::from_hms_opt(9, 0, 0).unwrap(),
            now,
            now + ChronoDuration::days(1),
            &std::collections::HashSet::new(),
        )
        .unwrap();

    // 5. Execute Sandbox tool + Step 1 of Project (Bureau + Dreadnought)
    let sandbox_ws = paths.state_dir.join("sandbox-ws");
    std::fs::create_dir_all(&sandbox_ws).unwrap();
    std::fs::write(
        sandbox_ws.join("metrics.txt"),
        "ttft=40.9ms decode=385tps\n",
    )
    .unwrap();
    let sandbox = SandboxRunner::new(SandboxPolicy::strict(sandbox_ws));
    let (_sb_tx, sb_rx) = watch::channel(false);
    let sb_out = sandbox.run("cat", &["metrics.txt"], sb_rx).await.unwrap();
    assert_eq!(sb_out.exit_code, 0);

    let (_c_tx, c_rx) = watch::channel(false);
    assert_eq!(
        proj_mgr
            .step_project(proj.id, now, c_rx.clone())
            .await
            .unwrap(),
        ProjectStatus::Active
    );

    // 6. Interrupt for live User Conversation (safe checkpoint pause/resume) -> explain findings
    let chat_resp = Arc::new(DreadnoughtChatResponder::new(
        Arc::clone(&sched),
        "qwen3.5-0.8b",
        Duration::from_secs(120),
    ));
    let conv = ConversationCoordinator::new(Arc::clone(&sup), Arc::clone(&mem), chat_resp);
    conv.set_active_work(proj.id, &proj.title, 1).await;
    let reply = conv
        .handle_user_turn(
            "What are you working on and what did you find?",
            c_rx.clone(),
        )
        .await
        .unwrap();
    assert!(!reply.is_empty());
    let (pt1, ct1) = sched.token_totals();
    let total_tokens_1 = pt1 + ct1;
    let turn_tokens_cost = total_tokens_1.saturating_sub(prev_tokens);
    prev_tokens = total_tokens_1;
    obs.record(NewObservation {
        recorded_at: Utc::now(),
        origin: BehaviorOrigin::UserIntervention,
        category: ObservationCategory::UserIntervention,
        actor: Actor::User,
        summary: "User conversation interrupted & resumed project cleanly".into(),
        tokens_cost: turn_tokens_cost,
    })
    .unwrap();

    // 7. Resume & Complete Step 2 of Project + Verify Artifacts, Observatory, and UI Synchronization
    assert_eq!(
        proj_mgr
            .step_project(proj.id, Utc::now(), c_rx)
            .await
            .unwrap(),
        ProjectStatus::Completed
    );
    let artifacts = proj_mgr.list_artifacts(proj.id).unwrap();
    assert_eq!(artifacts.len(), 2);

    let (pt2, ct2) = sched.token_totals();
    let step2_tokens_cost = (pt2 + ct2).saturating_sub(prev_tokens);
    obs.record(NewObservation {
        recorded_at: Utc::now(),
        origin: BehaviorOrigin::AutonomousChoice,
        category: ObservationCategory::ProjectOutcome,
        actor: Actor::Clara,
        summary: format!(
            "Project {} completed with {} artifacts",
            proj.id,
            artifacts.len()
        ),
        tokens_cost: step2_tokens_cost,
    })
    .unwrap();

    let obs_sum = obs.longitudinal_summary().unwrap();
    assert!(obs_sum.chain_verified);
    assert_eq!(obs_sum.total_records, 3);

    // Verify ClaraUiModel sees the exact same synchronized events & observatory records
    let ui_model = ClaraUiModel::open(&paths).unwrap();
    assert!(ui_model.events_snapshot.len() >= 2);
    assert_eq!(ui_model.observatory_summary.total_records, 3);
    assert!(ui_model.observatory_summary.chain_verified);

    let _ = stop_tx.send(true);
    worker.await.unwrap();
    backend.unload().await.unwrap();

    println!("=== Section 7 End-to-End Acceptance Scenario: PASS ===");
    println!("Interest: {}", interest.title);
    println!("Project: {} (artifacts={})", proj.id, artifacts.len());
    println!(
        "Clara reply excerpt: {}",
        reply.chars().take(120).collect::<String>()
    );
    println!(
        "Observatory: records={}, chain_verified={}",
        obs_sum.total_records, obs_sum.chain_verified
    );
    println!(
        "UI synced events: {}, observatory records: {}",
        ui_model.events_snapshot.len(),
        ui_model.observatory_summary.total_records
    );
}
