//! Clara OS daemon runtime library (Stage 0 foundation).

use std::time::Duration;

use clara_core::{ClaraConfig, ClaraPaths, PersonaIdentity, Result};
use tokio::sync::watch;
use tracing::{info, warn};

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

/// Run the Stage 0 idle event loop until `shutdown_rx` receives `true` or `once` is set.
pub async fn run_loop(
    config: &ClaraConfig,
    identity: &PersonaIdentity,
    mut shutdown_rx: watch::Receiver<bool>,
    once: bool,
) -> Result<()> {
    info!(
        persona = %identity.name,
        engine = %config.inference.engine,
        idle_tick_ms = config.limits.idle_tick_ms,
        "clara-os daemon initialized (no LLM loaded)"
    );

    if once {
        info!("--once flag set; shutting down cleanly after initialization");
        return Ok(());
    }

    let tick = Duration::from_millis(config.limits.idle_tick_ms);
    let mut interval = tokio::time::interval(tick);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            _ = interval.tick() => {
                // Stage 0: minimal idle heartbeat without busy-waiting.
            }
            changed = shutdown_rx.changed() => {
                match changed {
                    Ok(()) if *shutdown_rx.borrow() => {
                        info!("shutdown signal received; exiting cleanly");
                        break;
                    }
                    Ok(()) => {}
                    Err(_) => {
                        warn!("shutdown channel closed; exiting cleanly");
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
        let cfg = ClaraConfig::load_or_default(paths).unwrap();
        let id = PersonaIdentity::default();

        let (tx, rx) = watch::channel(false);
        let handle = tokio::spawn(async move { run_loop(&cfg, &id, rx, false).await });
        tokio::time::sleep(Duration::from_millis(25)).await;
        tx.send(true).unwrap();
        handle.await.unwrap().unwrap();
    }
}
