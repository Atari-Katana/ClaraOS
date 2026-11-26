//! Clara OS daemon runtime library (Stage 1: Persistent Cognitive Supervisor).

use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use clara_cognition::{CognitiveBudget, CognitiveLoop, CycleOutcome, DreadnoughtReasoner};
use clara_core::temporal::Actor;
use clara_core::{ClaraConfig, ClaraPaths, PersonaIdentity, Result};
use clara_inference::{InferenceScheduler, LlamaCppBackend};
use clara_memory::{LexicalHashEmbedder, MemoryEngine};
use clara_observatory::{BehaviorOrigin, NewObservation, ObservationCategory, ObservatoryStore};
use clara_supervisor::{ResourceQuota, Supervisor, SupervisorStore};
use clara_uto::TemporalStore;
use tokio::sync::watch;
use tracing::{error, info, warn};

const DEFAULT_LLAMA_SERVER_URL: &str = "http://127.0.0.1:8080";
const LLAMA_PROBE_TIMEOUT_MS: u64 = 500;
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
    let identity = PersonaIdentity::default();
    Ok((paths, config, identity))
}

/// Run the Stage 1 Persistent Cognitive Supervisor loop until `shutdown_rx` receives `true`
/// or `once` is set.
#[allow(clippy::too_many_lines)]
pub async fn run_loop(
    paths: &ClaraPaths,
    config: &ClaraConfig,
    identity: &PersonaIdentity,
    mut shutdown_rx: watch::Receiver<bool>,
    once: bool,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let db_path = paths.data_dir.join("supervisor.sqlite3");
    let store = Arc::new(SupervisorStore::open(&db_path)?);
    let quota = ResourceQuota {
        max_queued_inference: config.inference.max_queued_requests,
        ..ResourceQuota::default()
    };
    let (supervisor, recovery) = Supervisor::start(store, quota)?;
    let supervisor = Arc::new(supervisor);

    let memory = Arc::new(MemoryEngine::open(
        &paths.data_dir.join("memory.sqlite3"),
        Arc::new(LexicalHashEmbedder::default()),
    )?);
    let _temporal = Arc::new(TemporalStore::open(&paths.data_dir.join("uto.sqlite3"))?);
    let observatory = Arc::new(ObservatoryStore::open(
        &paths.data_dir.join("observatory.sqlite3"),
    )?);

    let (base_url, health_url) = resolve_llama_urls(config);
    let llama_reachable = probe_llama_server(&health_url).await;

    let initial_state = supervisor.state().await;
    let mode_label = if llama_reachable {
        "cognitive (llama-server connected)"
    } else {
        "supervisor-only (no LLM reachable)"
    };
    info!(
        persona = %identity.name,
        engine = %config.inference.engine,
        idle_tick_ms = config.limits.idle_tick_ms,
        requeued = recovery.requeued_in_flight,
        checkpoints = recovery.checkpoints_restored,
        state = %initial_state,
        llama_url = %base_url,
        mode = mode_label,
        "clara-os daemon initialized"
    );

    record_observation(
        &observatory,
        BehaviorOrigin::Scripted,
        ObservationCategory::IdlePeriod,
        Actor::System,
        format!(
            "daemon started: persona='{}' mode='{}' state='{}'",
            identity.name, mode_label, initial_state
        ),
        0,
    );

    if once {
        supervisor.shutdown().await?;
        record_observation(
            &observatory,
            BehaviorOrigin::Scripted,
            ObservationCategory::IdlePeriod,
            Actor::System,
            "daemon shut down cleanly (--once)".to_string(),
            0,
        );
        info!("--once flag set; supervisor shut down cleanly");
        return Ok(());
    }

    let (cognitive_loop, worker_handle) = if llama_reachable {
        let backend = Arc::new(LlamaCppBackend::connect_existing(
            base_url,
            config.inference.max_context_tokens,
        ));
        let scheduler = Arc::new(InferenceScheduler::new(
            backend,
            config.inference.max_queued_requests,
        ));
        let worker_scheduler = Arc::clone(&scheduler);
        let worker_shutdown = shutdown_rx.clone();
        let handle = tokio::spawn(async move {
            worker_scheduler.run_worker(worker_shutdown).await;
        });

        let model_name = config
            .inference
            .default_model
            .clone()
            .unwrap_or_else(|| "default".to_string());
        let reasoner = Arc::new(DreadnoughtReasoner::with_persona(
            scheduler,
            model_name,
            COGNITIVE_MAX_TOKENS,
            Duration::from_secs(COGNITIVE_TIMEOUT_SECS),
            identity.name.clone(),
            config.persona.clone(),
        ));
        let loop_ctl = CognitiveLoop::new(
            Arc::clone(&supervisor),
            Arc::clone(&memory),
            reasoner,
            CognitiveBudget::default(),
            Utc::now(),
        );
        (Some(loop_ctl), Some(handle))
    } else {
        (None, None)
    };

    let tick = Duration::from_millis(config.limits.idle_tick_ms);
    let mut interval = tokio::time::interval(tick);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let shutdown_reason = loop {
        tokio::select! {
            _ = interval.tick() => {
                if let Some(ref cog) = cognitive_loop {
                    run_cognitive_tick(cog, &observatory).await;
                } else {
                    run_supervisor_tick(&supervisor).await;
                }
            }
            changed = shutdown_rx.changed() => {
                match changed {
                    Ok(()) if *shutdown_rx.borrow() => {
                        info!("shutdown signal received; shutting down supervisor");
                        break "shutdown signal received";
                    }
                    Ok(()) => {}
                    Err(_) => {
                        warn!("shutdown channel closed; shutting down supervisor");
                        break "shutdown channel closed";
                    }
                }
            }
        }
    };

    if let Some(handle) = worker_handle {
        if let Err(err) = handle.await {
            warn!(error = %err, "inference scheduler worker join error");
        }
    }

    supervisor.shutdown().await?;
    record_observation(
        &observatory,
        BehaviorOrigin::Scripted,
        ObservationCategory::IdlePeriod,
        Actor::System,
        format!("daemon shut down cleanly: {shutdown_reason}"),
        0,
    );

    Ok(())
}

fn resolve_llama_urls(config: &ClaraConfig) -> (String, String) {
    let raw = std::env::var("LLAMA_SERVER_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            config
                .inference
                .endpoint
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .unwrap_or_else(|| DEFAULT_LLAMA_SERVER_URL.to_string());

    if let Some(base) = raw.strip_suffix("/health") {
        let base_url = base.trim_end_matches('/').to_string();
        (base_url, raw)
    } else {
        let base_url = raw.trim_end_matches('/').to_string();
        let health_url = format!("{base_url}/health");
        (base_url, health_url)
    }
}

async fn probe_llama_server(health_url: &str) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_millis(LLAMA_PROBE_TIMEOUT_MS))
        .build()
    else {
        return false;
    };
    matches!(client.get(health_url).send().await, Ok(resp) if resp.status().is_success())
}

async fn run_cognitive_tick(cognitive_loop: &CognitiveLoop, observatory: &ObservatoryStore) {
    match cognitive_loop.step(Utc::now()).await {
        Ok(CycleOutcome::IdleRestraint) => {}
        Ok(CycleOutcome::BudgetRestrained) => {
            record_observation(
                observatory,
                BehaviorOrigin::Scripted,
                ObservationCategory::LoopWarning,
                Actor::System,
                "cognitive cycle restrained by budget or noop backoff".to_string(),
                0,
            );
        }
        Ok(CycleOutcome::Executed {
            decision,
            tokens_used,
            latency_us,
        }) => {
            let tokens_cost = u64::try_from(tokens_used).unwrap_or(u64::MAX);
            record_observation(
                observatory,
                BehaviorOrigin::AutonomousChoice,
                ObservationCategory::Decision,
                Actor::Clara,
                format!("cognitive cycle executed ({latency_us}us): {decision:?}"),
                tokens_cost,
            );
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
            );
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

fn record_observation(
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
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    #[tokio::test]
    async fn daemon_starts_and_shuts_down_cleanly() {
        let tmp = TempDir::new().unwrap();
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
        let cfg = ClaraConfig::load_or_default(paths.clone()).unwrap();
        let id = PersonaIdentity::default();

        let (tx, rx) = watch::channel(false);
        let handle = tokio::spawn(async move {
            run_loop(&paths, &cfg, &id, rx, false)
                .await
                .map_err(|e| e.to_string())
        });
        tokio::time::sleep(Duration::from_millis(25)).await;
        tx.send(true).unwrap();
        handle.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn daemon_once_opens_subsystems_and_records_observations() {
        let tmp = TempDir::new().unwrap();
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
        let cfg = ClaraConfig::load_or_default(paths.clone()).unwrap();
        let id = PersonaIdentity::default();

        let (_tx, rx) = watch::channel(false);
        run_loop(&paths, &cfg, &id, rx, true).await.unwrap();

        assert!(paths.data_dir.join("supervisor.sqlite3").exists());
        assert!(paths.data_dir.join("memory.sqlite3").exists());
        assert!(paths.data_dir.join("uto.sqlite3").exists());
        assert!(paths.data_dir.join("observatory.sqlite3").exists());

        let obs = ObservatoryStore::open(&paths.data_dir.join("observatory.sqlite3")).unwrap();
        let count = obs.verify_chain().unwrap();
        assert_eq!(count, 2);
        let records = obs.list_all().unwrap();
        assert!(records[0].summary.contains("daemon started"));
        assert!(records[1].summary.contains("daemon shut down cleanly"));
    }
}
