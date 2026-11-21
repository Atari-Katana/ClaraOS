//! Clara OS daemon runtime library (Stage 1: Persistent Cognitive Supervisor).

use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use clara_core::{ClaraConfig, ClaraPaths, PersonaIdentity, Result};
use clara_supervisor::{ResourceQuota, Supervisor, SupervisorStore};
use tokio::sync::watch;
use tracing::{error, info, warn};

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

    let initial_state = supervisor.state().await;
    info!(
        persona = %identity.name,
        engine = %config.inference.engine,
        idle_tick_ms = config.limits.idle_tick_ms,
        requeued = recovery.requeued_in_flight,
        checkpoints = recovery.checkpoints_restored,
        state = %initial_state,
        "clara-os supervisor initialized (no LLM loaded)"
    );

    if once {
        supervisor.shutdown().await?;
        info!("--once flag set; supervisor shut down cleanly");
        return Ok(());
    }

    let tick = Duration::from_millis(config.limits.idle_tick_ms);
    let mut interval = tokio::time::interval(tick);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            _ = interval.tick() => {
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
            changed = shutdown_rx.changed() => {
                match changed {
                    Ok(()) if *shutdown_rx.borrow() => {
                        info!("shutdown signal received; shutting down supervisor");
                        supervisor.shutdown().await?;
                        break;
                    }
                    Ok(()) => {}
                    Err(_) => {
                        warn!("shutdown channel closed; shutting down supervisor");
                        supervisor.shutdown().await?;
                        break;
                    }
                }
            }
        }
    }

    Ok(())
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
}
