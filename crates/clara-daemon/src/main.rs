//! Entrypoint for the `clara-os` daemon binary.

use std::path::Path;
use std::process::ExitCode;

use clara_autotuner::{
    AutotunerStore, SamplingDefaults, SettingRegistry, TrialMetrics, TrialStatus, TunableSnapshot,
};
use clara_cognition::CognitiveBudget;
use clara_daemon::{bootstrap, init_tracing, run_loop};
use clara_governor::GovernorStore;
use clara_inference::LlamaCppConfig;
use clara_sandbox::SandboxPolicy;
use tokio::sync::watch;
use tracing::{error, warn};

#[tokio::main]
#[allow(clippy::too_many_lines)]
async fn main() -> ExitCode {
    init_tracing();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let once = args.iter().any(|a| a == "--once");
    let check_config = args.iter().any(|a| a == "--check-config");
    let print_paths = args.iter().any(|a| a == "--print-paths");
    let onboard = args.iter().any(|a| a == "--onboard");
    let autotune_list = args.iter().any(|a| a == "--autotune-list");
    let mut autotune_set: Option<String> = None;
    let mut idx = 0;
    while idx < args.len() {
        if args[idx] == "--autotune-set" {
            let Some(val) = args.get(idx + 1) else {
                eprintln!("--autotune-set requires a <key>=<value> argument");
                return ExitCode::FAILURE;
            };
            autotune_set = Some(val.clone());
            idx += 2;
        } else if let Some(val) = args[idx].strip_prefix("--autotune-set=") {
            if val.is_empty() {
                eprintln!("--autotune-set= requires a non-empty <key>=<value> argument");
                return ExitCode::FAILURE;
            }
            autotune_set = Some(val.to_string());
            idx += 1;
        } else {
            idx += 1;
        }
    }

    let (paths, mut config, identity) = match bootstrap() {
        Ok(res) => res,
        Err(err) => {
            error!(error = %err, "failed to bootstrap clara-os");
            return ExitCode::FAILURE;
        }
    };

    if onboard {
        let profile = clara_core::probe_hardware();
        let recommendation = clara_core::recommend_model(&profile);
        let payload = serde_json::json!({
            "hardware": profile,
            "recommendation": recommendation,
            "models_dir": paths.models_dir(),
        });
        match serde_json::to_string_pretty(&payload) {
            Ok(json) => {
                println!("{json}");
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                error!(error = %err, "failed to serialize onboarding probe");
                return ExitCode::FAILURE;
            }
        }
    }

    if autotune_list {
        let registry = SettingRegistry::new();
        let Ok(llamacpp) = LlamaCppConfig::isolated(
            &paths.state_dir,
            config.inference.default_model.as_ref().map(Into::into),
            config.inference.max_context_tokens,
        ) else {
            eprintln!("failed to build LlamaCppConfig");
            return ExitCode::FAILURE;
        };
        let mut snap = TunableSnapshot::from_configs(
            &config,
            &llamacpp,
            &CognitiveBudget::default(),
            &SandboxPolicy::strict(paths.state_dir.clone()),
            &SamplingDefaults::default(),
        );
        overlay_latest_applied_snapshot(&mut snap, &paths.data_dir.join("autotuner.sqlite3"));
        let payload: Vec<serde_json::Value> = registry
            .list()
            .into_iter()
            .map(|def| {
                serde_json::json!({
                    "key": def.key,
                    "subsystem": def.subsystem,
                    "description": def.description,
                    "domain": def.domain,
                    "current": snap.values.get(&def.key),
                    "default": def.default_value,
                })
            })
            .collect();
        match serde_json::to_string_pretty(&payload) {
            Ok(json) => println!("{json}"),
            Err(err) => {
                error!(error = %err, "failed to serialize autotuner settings");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    if let Some(assign) = autotune_set {
        let Some((key, raw_val)) = assign.split_once('=') else {
            eprintln!("invalid --autotune-set syntax (expected key=value): {assign}");
            return ExitCode::FAILURE;
        };
        let registry = SettingRegistry::new();
        let val = match registry.parse_assignment(key.trim(), raw_val.trim()) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::FAILURE;
            }
        };
        let Ok(llamacpp) = LlamaCppConfig::isolated(
            &paths.state_dir,
            config.inference.default_model.as_ref().map(Into::into),
            config.inference.max_context_tokens,
        ) else {
            eprintln!("failed to build LlamaCppConfig");
            return ExitCode::FAILURE;
        };
        let mut snap = TunableSnapshot::from_configs(
            &config,
            &llamacpp,
            &CognitiveBudget::default(),
            &SandboxPolicy::strict(paths.state_dir.clone()),
            &SamplingDefaults::default(),
        );
        let autotuner_db = paths.data_dir.join("autotuner.sqlite3");
        overlay_latest_applied_snapshot(&mut snap, &autotuner_db);
        if let Err(err) = snap.set(&registry, key.trim(), val) {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
        snap.apply_to_core_config(&mut config);
        if let Err(err) = config.validate() {
            eprintln!("invalid config after update: {err}");
            return ExitCode::FAILURE;
        }
        let serialized = match toml::to_string_pretty(&config) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("failed to serialize config: {err}");
                return ExitCode::FAILURE;
            }
        };
        let gov_store = match GovernorStore::open(&paths.data_dir.join("governor.sqlite3")) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("failed to open governor store: {err}");
                return ExitCode::FAILURE;
            }
        };
        let now = chrono::Utc::now();
        if let Err(err) = gov_store.versioned_write(&paths.config_file, serialized.as_bytes(), now)
        {
            eprintln!("failed to write versioned config: {err}");
            return ExitCode::FAILURE;
        }
        let autotuner_store = match AutotunerStore::open(&autotuner_db) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("failed to open autotuner store: {err}");
                return ExitCode::FAILURE;
            }
        };
        if let Err(err) = autotuner_store.record_trial(
            &snap,
            &TrialMetrics {
                succeeded: true,
                ..Default::default()
            },
            0.0,
            TrialStatus::Applied,
            &format!("cli:set:{}", key.trim()),
            now,
        ) {
            eprintln!("failed to persist autotuner snapshot: {err}");
            return ExitCode::FAILURE;
        }
        println!(
            "OK: updated '{}' in {}",
            key.trim(),
            paths.config_file.display()
        );
        return ExitCode::SUCCESS;
    }

    if print_paths {
        match serde_json::to_string_pretty(&paths) {
            Ok(json) => println!("{json}"),
            Err(err) => {
                error!(error = %err, "failed to serialize paths");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    if check_config {
        println!(
            "OK: persona='{}' engine='{}' config='{}'",
            identity.name,
            config.inference.engine,
            paths.config_file.display()
        );
        return ExitCode::SUCCESS;
    }

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let _shutdown_keepalive = shutdown_tx.clone();
    tokio::spawn(async move {
        match wait_for_termination_signal().await {
            Ok(()) => {
                let _ = shutdown_tx.send(true);
            }
            Err(err) => {
                error!(error = %err, "signal listener failed; continuing without signal shutdown");
            }
        }
    });

    if let Err(err) = run_loop(&paths, &config, &identity, shutdown_rx, once).await {
        error!(error = %err, "daemon exited with error");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

async fn wait_for_termination_signal() -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm = signal(SignalKind::terminate())?;
        tokio::select! {
            res = tokio::signal::ctrl_c() => res,
            _ = sigterm.recv() => Ok(()),
        }
    }
    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c().await
    }
}

fn overlay_latest_applied_snapshot(snap: &mut TunableSnapshot, db_path: &Path) {
    if !db_path.exists() {
        return;
    }
    let store = match AutotunerStore::open(db_path) {
        Ok(store) => store,
        Err(err) => {
            warn!(path = %db_path.display(), error = %err, "failed to open autotuner store for snapshot overlay");
            return;
        }
    };
    let trials = match store.list_trials(10_000) {
        Ok(trials) => trials,
        Err(err) => {
            warn!(path = %db_path.display(), error = %err, "failed to list autotuner trials for snapshot overlay");
            return;
        }
    };
    if let Some(latest) = trials
        .into_iter()
        .filter(|t| t.status == TrialStatus::Applied)
        .max_by_key(|t| t.created_at)
    {
        for (k, v) in latest.snapshot.values {
            snap.values.insert(k, v);
        }
    }
}
