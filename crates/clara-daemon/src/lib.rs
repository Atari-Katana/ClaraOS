//! Clara OS daemon runtime library (Stage 1: Persistent Cognitive Supervisor).

use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use clara_cognition::{
    CognitiveBudget, CognitiveDecision, CognitiveLoop, CycleOutcome, InferReasoner,
};
use clara_core::temporal::Actor;
use clara_core::{AffectiveTrigger, ClaraConfig, ClaraPaths, GoalStatus, PersonaIdentity, Result};
use clara_governor::AutonomyControlState;
use clara_memory::{LibraryAutoChecker, MemoryEngine};
use clara_observatory::{BehaviorOrigin, NewObservation, ObservationCategory, ObservatoryStore};
use clara_runtime::{ClaraRuntime, RuntimeError, RuntimeEvent, RuntimeServer};
use clara_supervisor::Supervisor;
use tokio::sync::watch;
use tracing::{debug, error, info, warn};

const COGNITIVE_MAX_TOKENS: usize = 512;
const COGNITIVE_TIMEOUT_SECS: u64 = 30;

/// Initialize tracing subscriber with env-filter (`CLARA_LOG` or `RUST_LOG`).
pub fn init_tracing() {
    let filter = tracing_subscriber::EnvFilter::try_from_env("CLARA_LOG")
        .or_else(|_| tracing_subscriber::EnvFilter::try_from_default_env())
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));

    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(true)
        .try_init();
}

/// Load portable configuration and ensure XDG directories exist.
pub fn bootstrap() -> Result<(ClaraPaths, ClaraConfig, PersonaIdentity)> {
    let paths = ClaraPaths::resolve()?;
    paths.ensure_dirs()?;
    let config = ClaraConfig::load_or_default(paths.clone())?;
    let _ = clara_core::resolve_and_verify_license(&paths, &config)?;
    let identity = PersonaIdentity::default();
    Ok((paths, config, identity))
}

/// Run the Stage 1 Persistent Cognitive Supervisor loop until `shutdown_rx` receives `true`,
/// `RuntimeOp::Shutdown` is received over IPC, or `once` is set.
#[allow(clippy::too_many_lines)]
pub async fn run_loop(
    paths: &ClaraPaths,
    config: &ClaraConfig,
    identity: &PersonaIdentity,
    mut shutdown_rx: watch::Receiver<bool>,
    once: bool,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let runtime = match ClaraRuntime::start(paths.clone(), config.clone()).await {
        Ok(rt) => rt,
        Err(RuntimeError::AlreadyOwned(msg)) => {
            warn!(
                reason = %msg,
                state_dir = %paths.state_dir.display(),
                "clara-os daemon already owns this namespace; exiting without starting a second instance"
            );
            return Ok(());
        }
        Err(err) => return Err(Box::new(err)),
    };

    let server = match RuntimeServer::bind(&paths.state_dir, Arc::clone(&runtime)) {
        Ok(srv) => srv,
        Err(err) => {
            let _ = runtime.shutdown().await;
            return Err(Box::new(err));
        }
    };
    let sock_path = server.sock_path().to_path_buf();
    let server_handle = server.spawn();

    run_library_check(
        runtime.library_checker(),
        runtime.memory(),
        runtime.observatory(),
    )
    .await;

    let inference_ready = runtime.scheduler().is_some();
    let initial_state = runtime.supervisor().state().await;
    let mode_label = if inference_ready {
        "cognitive (llama-server connected)"
    } else {
        "supervisor-only (no LLM reachable)"
    };
    info!(
        persona = %identity.name,
        engine = %config.inference.engine,
        idle_tick_ms = config.limits.idle_tick_ms,
        state = %initial_state,
        sock = %sock_path.display(),
        mode = mode_label,
        "clara-os daemon initialized"
    );

    record_observation(
        runtime.observatory(),
        BehaviorOrigin::Scripted,
        ObservationCategory::IdlePeriod,
        Actor::System,
        format!(
            "daemon started: persona='{}' mode='{}' state='{}'",
            identity.name, mode_label, initial_state
        ),
        0,
    )
    .await;

    if once {
        shutdown_daemon(
            &runtime,
            server_handle,
            &sock_path,
            "daemon shut down cleanly (--once)".to_string(),
        )
        .await?;
        info!("--once flag set; runtime shut down cleanly");
        return Ok(());
    }

    let cognitive_loop = runtime.scheduler().map(|scheduler| {
        let model_name = config
            .inference
            .default_model
            .clone()
            .unwrap_or_else(|| "default".to_string());
        let reasoner = Arc::new(
            InferReasoner::with_persona(
                Arc::clone(scheduler),
                model_name,
                COGNITIVE_MAX_TOKENS,
                Duration::from_secs(COGNITIVE_TIMEOUT_SECS),
                config.persona_name.clone(),
                config.persona.clone(),
            )
            .with_autonomy(config.autonomy.clone()),
        );
        CognitiveLoop::new(
            Arc::clone(runtime.supervisor()),
            Arc::clone(runtime.memory()),
            reasoner,
            CognitiveBudget::default(),
            Utc::now(),
        )
        .with_goal_generator(Arc::clone(runtime.goals()))
    });

    let mut runtime_shutdown_rx = runtime.shutdown_rx();
    let tick = Duration::from_millis(config.limits.idle_tick_ms);
    let mut interval = tokio::time::interval(tick);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut library_tick_counter: u64 = 0;

    let shutdown_reason = loop {
        if *shutdown_rx.borrow() {
            break "shutdown signal received";
        }
        if *runtime_shutdown_rx.borrow() {
            break "runtime IPC shutdown";
        }
        tokio::select! {
            _ = interval.tick() => {
                library_tick_counter = library_tick_counter.wrapping_add(1);
                if library_tick_counter % 10 == 0 {
                    run_library_check(
                        runtime.library_checker(),
                        runtime.memory(),
                        runtime.observatory(),
                    )
                    .await;
                }

                let gov = Arc::clone(runtime.governor());
                let control_state_res =
                    tokio::task::spawn_blocking(move || gov.control_state()).await;
                match control_state_res {
                    Ok(Ok(AutonomyControlState::Enabled)) => {
                        let rt_sync = Arc::clone(&runtime);
                        match tokio::task::spawn_blocking(move || {
                            rt_sync.sync_drives_to_goals(Utc::now())
                        })
                        .await
                        {
                            Ok(Ok(count)) => {
                                if count > 0 {
                                    debug!(goals_synced = count, "synced curiosity drives into goal generator");
                                }
                            }
                            Ok(Err(err)) => {
                                error!(error = %err, "failed to sync drives to goals");
                            }
                            Err(err) => {
                                error!(error = %err, "drive-to-goal sync task failed");
                            }
                        }
                        if let Some(ref cog) = cognitive_loop {
                            run_cognitive_tick(cog, &runtime, library_tick_counter).await;
                        } else {
                            run_supervisor_tick(runtime.supervisor()).await;
                        }
                        if library_tick_counter % 20 == 0 {
                            let rt_cons = Arc::clone(&runtime);
                            match tokio::task::spawn_blocking(move || {
                                rt_cons.run_consolidation_cycle(Utc::now())
                            })
                            .await
                            {
                                Ok(Ok(fb)) => {
                                    if fb.consolidated_count > 0 || !fb.promoted_patterns.is_empty()
                                    {
                                        debug!(
                                            consolidated = fb.consolidated_count,
                                            promoted = fb.promoted_patterns.len(),
                                            "completed memory consolidation & baseline feedback"
                                        );
                                    }
                                }
                                Ok(Err(err)) => {
                                    error!(error = %err, "consolidation cycle failed");
                                }
                                Err(err) => {
                                    error!(error = %err, "consolidation cycle task failed");
                                }
                            }
                        }
                        evaluate_projects_tick(&runtime).await;
                    }
                    Ok(Ok(state @ (AutonomyControlState::Paused | AutonomyControlState::Stopped))) => {
                        debug!(
                            control_state = state.as_str(),
                            "autonomy governor non-enabled; skipping cognitive and project ticks"
                        );
                    }
                    Ok(Err(err)) => {
                        error!(error = %err, "failed to read autonomy governor control state");
                    }
                    Err(err) => {
                        error!(error = %err, "autonomy governor control state task failed");
                    }
                }
            }
            changed = shutdown_rx.changed() => {
                match changed {
                    Ok(()) if *shutdown_rx.borrow() => {
                        info!("shutdown signal received; shutting down runtime");
                        break "shutdown signal received";
                    }
                    Ok(()) => {}
                    Err(_) => {
                        warn!("shutdown channel closed; shutting down runtime");
                        break "shutdown channel closed";
                    }
                }
            }
            changed = runtime_shutdown_rx.changed() => {
                match changed {
                    Ok(()) if *runtime_shutdown_rx.borrow() => {
                        info!("runtime IPC shutdown received; shutting down daemon");
                        break "runtime IPC shutdown";
                    }
                    Ok(()) => {}
                    Err(_) => {
                        warn!("runtime shutdown channel closed; shutting down daemon");
                        break "runtime shutdown channel closed";
                    }
                }
            }
        }
    };

    shutdown_daemon(
        &runtime,
        server_handle,
        &sock_path,
        format!("daemon shut down cleanly: {shutdown_reason}"),
    )
    .await?;

    Ok(())
}

async fn shutdown_daemon(
    runtime: &ClaraRuntime,
    mut server_handle: tokio::task::JoinHandle<()>,
    sock_path: &std::path::Path,
    observation_summary: String,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    record_observation(
        runtime.observatory(),
        BehaviorOrigin::Scripted,
        ObservationCategory::IdlePeriod,
        Actor::System,
        observation_summary,
        0,
    )
    .await;
    runtime.shutdown().await?;
    match tokio::time::timeout(Duration::from_secs(5), &mut server_handle).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            if !err.is_cancelled() {
                warn!(error = %err, "IPC server task join error");
            }
        }
        Err(_) => {
            warn!("IPC server did not exit within 5s; aborting");
            server_handle.abort();
            let _ = server_handle.await;
        }
    }
    remove_socket_file(sock_path);
    Ok(())
}

fn remove_socket_file(sock_path: &std::path::Path) {
    if sock_path.exists() {
        if let Err(err) = std::fs::remove_file(sock_path) {
            warn!(path = %sock_path.display(), error = %err, "failed to remove runtime.sock");
        }
    }
}

async fn evaluate_projects_tick(runtime: &Arc<ClaraRuntime>) {
    let rt = Arc::clone(runtime);
    match tokio::task::spawn_blocking(move || rt.evaluate_projects()).await {
        Ok(Ok((Some(project_id), summary))) => {
            info!(project_id = %project_id, summary = %summary, "advanced managed project");
        }
        Ok(Ok((None, _))) => {}
        Ok(Err(err)) => {
            warn!(error = %err, "project evaluation tick failed");
        }
        Err(err) => {
            warn!(error = %err, "project evaluation task join error");
        }
    }
}

const IDLE_DECAY_TICK_INTERVAL: u64 = 10;

fn decision_to_goal_status(decision: &CognitiveDecision) -> GoalStatus {
    match decision {
        CognitiveDecision::RecordInsight { subject_key, .. } => GoalStatus::Complete {
            reason: "recorded cognitive insight".to_string(),
            metadata: serde_json::json!({
                "action": "record_insight",
                "subject_key": subject_key,
            }),
        },
        CognitiveDecision::ScheduleFollowup {
            kind,
            delay_seconds,
            note,
        } => GoalStatus::Complete {
            reason: format!("scheduled followup: {kind}"),
            metadata: serde_json::json!({
                "action": "schedule_followup",
                "kind": kind,
                "delay_seconds": delay_seconds,
                "note": note,
            }),
        },
        CognitiveDecision::StayIdle { reason } => GoalStatus::Blocked {
            reason: reason.clone(),
            metadata: serde_json::json!({
                "action": "stay_idle",
            }),
        },
    }
}

async fn apply_emotion_trigger(runtime: &Arc<ClaraRuntime>, trigger: AffectiveTrigger) {
    let rt = Arc::clone(runtime);
    match tokio::task::spawn_blocking(move || {
        let transition = rt.emotion().apply_trigger(&trigger, Utc::now())?;
        rt.emit_event(RuntimeEvent::AffectiveStateChanged {
            state: transition.state,
            label: transition.new_label,
        });
        Ok::<(), RuntimeError>(())
    })
    .await
    {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            warn!(error = %err, "failed to apply affective trigger");
        }
        Err(err) => {
            warn!(error = %err, "affective trigger task join error");
        }
    }
}

async fn run_cognitive_tick(
    cognitive_loop: &CognitiveLoop,
    runtime: &Arc<ClaraRuntime>,
    tick_counter: u64,
) {
    let observatory = runtime.observatory();
    match cognitive_loop.step(Utc::now()).await {
        Ok(CycleOutcome::IdleRestraint) => {
            if tick_counter % IDLE_DECAY_TICK_INTERVAL == 0 {
                apply_emotion_trigger(runtime, AffectiveTrigger::IdleDecay).await;
            }
        }
        Ok(CycleOutcome::BudgetRestrained) => {
            record_observation(
                observatory,
                BehaviorOrigin::Scripted,
                ObservationCategory::LoopWarning,
                Actor::System,
                "cognitive cycle restrained by budget or noop backoff".to_string(),
                0,
            )
            .await;
        }
        Ok(CycleOutcome::Executed {
            decision,
            tokens_used,
            latency_us,
        }) => {
            let status = decision_to_goal_status(&decision);
            let tokens_cost = u64::try_from(tokens_used).unwrap_or(u64::MAX);
            record_observation(
                observatory,
                BehaviorOrigin::AutonomousChoice,
                ObservationCategory::Decision,
                Actor::Clara,
                format!("cognitive cycle executed ({latency_us}us): {decision:?}"),
                tokens_cost,
            )
            .await;
            apply_emotion_trigger(
                runtime,
                AffectiveTrigger::GoalOutcome {
                    status,
                    drive_relevance: 0.5,
                },
            )
            .await;
        }
        Err(err) => {
            error!(error = %err, "cognitive cycle error");
            record_observation(
                observatory,
                BehaviorOrigin::SystemIdleFailure,
                ObservationCategory::Failure,
                Actor::System,
                format!("cognitive cycle error: {err}"),
                0,
            )
            .await;
            apply_emotion_trigger(runtime, AffectiveTrigger::SystemError { severity: 0.5 }).await;
        }
    }
}

async fn run_supervisor_tick(supervisor: &Supervisor) {
    match supervisor.try_claim_next(Utc::now()).await {
        Ok(Some((ev, permit))) => {
            info!(event_id = %ev.id, kind = %ev.kind, "dispatched supervisor event");
            if let Err(err) = supervisor.complete_event(ev.id, permit).await {
                error!(error = %err, "failed to complete event");
            }
        }
        Ok(None) => {}
        Err(err) => {
            error!(error = %err, "supervisor tick error");
        }
    }
}

async fn run_library_check(
    checker: &Arc<LibraryAutoChecker>,
    memory: &Arc<MemoryEngine>,
    observatory: &Arc<ObservatoryStore>,
) {
    let checker = Arc::clone(checker);
    let memory = Arc::clone(memory);
    let observatory = Arc::clone(observatory);
    if let Err(err) = tokio::task::spawn_blocking(move || match checker.scan_and_ingest(&memory, Utc::now()) {
        Ok(report) => {
            if let Some(summary) = report.summary_message() {
                info!(summary = %summary, "library autochecker committed new documents to memory");
                record_observation_sync(
                    &observatory,
                    BehaviorOrigin::Scripted,
                    ObservationCategory::IdlePeriod,
                    Actor::Clara,
                    summary,
                    0,
                );
            }
        }
        Err(err) => {
            warn!(error = %err, "library autochecker scan failed");
        }
    })
    .await
    {
        warn!(error = %err, "library autochecker task join error");
    }
}

async fn record_observation(
    observatory: &Arc<ObservatoryStore>,
    origin: BehaviorOrigin,
    category: ObservationCategory,
    actor: Actor,
    summary: String,
    tokens_cost: u64,
) {
    let observatory = Arc::clone(observatory);
    if let Err(err) = tokio::task::spawn_blocking(move || {
        record_observation_sync(&observatory, origin, category, actor, summary, tokens_cost);
    })
    .await
    {
        warn!(error = %err, "observatory record task join error");
    }
}

fn record_observation_sync(
    observatory: &ObservatoryStore,
    origin: BehaviorOrigin,
    category: ObservationCategory,
    actor: Actor,
    summary: String,
    tokens_cost: u64,
) {
    if let Err(err) = observatory.record(NewObservation {
        recorded_at: Utc::now(),
        origin,
        category,
        actor,
        summary,
        tokens_cost,
    }) {
        warn!(error = %err, "failed to record observatory entry");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clara_runtime::RuntimeClient;
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    fn test_paths(tmp: &TempDir) -> ClaraPaths {
        let mut env = BTreeMap::new();
        env.insert(
            "CLARA_CONFIG_HOME".into(),
            tmp.path().join("cfg").display().to_string(),
        );
        env.insert(
            "CLARA_DATA_HOME".into(),
            tmp.path().join("data").display().to_string(),
        );
        env.insert(
            "CLARA_STATE_HOME".into(),
            tmp.path().join("state").display().to_string(),
        );
        env.insert(
            "CLARA_CACHE_HOME".into(),
            tmp.path().join("cache").display().to_string(),
        );
        let paths = ClaraPaths::resolve_with_env(&env).unwrap();
        paths.ensure_dirs().unwrap();
        paths
    }

    #[tokio::test]
    async fn daemon_starts_and_shuts_down_cleanly() {
        let tmp = TempDir::new().unwrap();
        let paths = test_paths(&tmp);
        let mut cfg = ClaraConfig::load_or_default(paths.clone()).unwrap();
        cfg.inference.endpoint = Some("http://127.0.0.1:1".to_string());
        let id = PersonaIdentity::default();

        let (tx, rx) = watch::channel(false);
        let paths_clone = paths.clone();
        let handle = tokio::spawn(async move {
            run_loop(&paths_clone, &cfg, &id, rx, false)
                .await
                .map_err(|e| e.to_string())
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(paths.state_dir.join("runtime.lock").exists());
        assert!(paths.state_dir.join("runtime.sock").exists());

        tx.send(true).unwrap();
        handle.await.unwrap().unwrap();
        assert!(!paths.state_dir.join("runtime.sock").exists());
    }

    #[tokio::test]
    async fn daemon_once_opens_subsystems_and_records_observations() {
        let tmp = TempDir::new().unwrap();
        let paths = test_paths(&tmp);
        let mut cfg = ClaraConfig::load_or_default(paths.clone()).unwrap();
        cfg.inference.endpoint = Some("http://127.0.0.1:1".to_string());
        let id = PersonaIdentity::default();

        let (_tx, rx) = watch::channel(false);
        run_loop(&paths, &cfg, &id, rx, true).await.unwrap();

        assert!(paths.data_dir.join("supervisor.sqlite3").exists());
        assert!(paths.data_dir.join("memory.sqlite3").exists());
        assert!(paths.data_dir.join("uto.sqlite3").exists());
        assert!(paths.data_dir.join("observatory.sqlite3").exists());
        assert!(paths.data_dir.join("governor.sqlite3").exists());
        assert!(paths.data_dir.join("projects.sqlite3").exists());
        assert!(paths.data_dir.join("emotion.sqlite3").exists());
        assert!(!paths.state_dir.join("runtime.sock").exists());

        let obs = ObservatoryStore::open(&paths.data_dir.join("observatory.sqlite3")).unwrap();
        let count = obs.verify_chain().unwrap();
        assert!(count >= 2);
        let records = obs.list_all().unwrap();
        assert!(records.iter().any(|r| r.summary.contains("daemon started")));
        assert!(records
            .iter()
            .any(|r| r.summary.contains("daemon shut down cleanly")));
    }

    #[tokio::test]
    async fn daemon_exits_cleanly_when_namespace_already_owned() {
        let tmp = TempDir::new().unwrap();
        let paths = test_paths(&tmp);
        let mut cfg = ClaraConfig::load_or_default(paths.clone()).unwrap();
        cfg.inference.endpoint = Some("http://127.0.0.1:1".to_string());
        let id = PersonaIdentity::default();

        let first_runtime = ClaraRuntime::start_with_backend(paths.clone(), cfg.clone(), None)
            .expect("first runtime should acquire namespace");

        let (_tx, rx) = watch::channel(false);
        // Second owner should log and return Ok(()) without starting a duplicate runtime.
        run_loop(&paths, &cfg, &id, rx, false).await.unwrap();

        first_runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn daemon_shuts_down_on_ipc_shutdown_op() {
        let tmp = TempDir::new().unwrap();
        let paths = test_paths(&tmp);
        let mut cfg = ClaraConfig::load_or_default(paths.clone()).unwrap();
        cfg.inference.endpoint = Some("http://127.0.0.1:1".to_string());
        let id = PersonaIdentity::default();

        let (_tx, rx) = watch::channel(false);
        let paths_clone = paths.clone();
        let handle = tokio::spawn(async move {
            run_loop(&paths_clone, &cfg, &id, rx, false)
                .await
                .map_err(|e| e.to_string())
        });

        // Wait for runtime.sock to be bound.
        let sock_path = paths.state_dir.join("runtime.sock");
        for _ in 0..40 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(sock_path.exists());

        let client = RuntimeClient::connect(&sock_path).await.unwrap();
        let payload = client
            .call(clara_runtime::RuntimeOp::GetStatus)
            .await
            .unwrap();
        match payload {
            clara_runtime::RuntimePayload::Status(status) => {
                assert!(!status.inference_ready);
            }
            other => panic!("unexpected payload: {other:?}"),
        }
        let shut = client
            .call(clara_runtime::RuntimeOp::Shutdown)
            .await
            .unwrap();
        assert!(matches!(shut, clara_runtime::RuntimePayload::ShuttingDown));

        handle.await.unwrap().unwrap();
        assert!(!sock_path.exists());
    }

    #[tokio::test]
    async fn cognitive_decisions_map_to_goal_status_and_update_emotion() {
        let tmp = TempDir::new().unwrap();
        let paths = test_paths(&tmp);
        let mut cfg = ClaraConfig::load_or_default(paths.clone()).unwrap();
        cfg.inference.endpoint = Some("http://127.0.0.1:1".to_string());
        let runtime = ClaraRuntime::start_with_backend(paths, cfg, None).unwrap();

        let insight_status = decision_to_goal_status(&CognitiveDecision::RecordInsight {
            content: "learned something".to_string(),
            subject_key: Some("topic".to_string()),
        });
        assert!(matches!(insight_status, GoalStatus::Complete { .. }));

        let followup_status = decision_to_goal_status(&CognitiveDecision::ScheduleFollowup {
            kind: "check".to_string(),
            delay_seconds: 60,
            note: "later".to_string(),
        });
        assert!(matches!(followup_status, GoalStatus::Complete { .. }));

        let idle_status = decision_to_goal_status(&CognitiveDecision::StayIdle {
            reason: "nothing to do".to_string(),
        });
        assert!(matches!(idle_status, GoalStatus::Blocked { .. }));

        apply_emotion_trigger(
            &runtime,
            AffectiveTrigger::GoalOutcome {
                status: insight_status,
                drive_relevance: 0.5,
            },
        )
        .await;
        apply_emotion_trigger(
            &runtime,
            AffectiveTrigger::GoalOutcome {
                status: idle_status,
                drive_relevance: 0.5,
            },
        )
        .await;
        apply_emotion_trigger(&runtime, AffectiveTrigger::IdleDecay).await;
        apply_emotion_trigger(&runtime, AffectiveTrigger::SystemError { severity: 0.5 }).await;

        let transitions = runtime.emotion().recent_transitions(10).unwrap();
        assert_eq!(transitions.len(), 4);
        assert_eq!(transitions[0].trigger_kind, "system_error");
        assert_eq!(transitions[1].trigger_kind, "idle_decay");
        assert_eq!(transitions[2].trigger_kind, "goal_blocked");
        assert_eq!(transitions[3].trigger_kind, "goal_complete");

        runtime.shutdown().await.unwrap();
    }
}
