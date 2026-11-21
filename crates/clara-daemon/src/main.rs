//! Entrypoint for the `clara-os` daemon binary.

use std::process::ExitCode;

use clara_daemon::{bootstrap, init_tracing, run_loop};
use tokio::sync::watch;
use tracing::error;

#[tokio::main]
async fn main() -> ExitCode {
    init_tracing();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let once = args.iter().any(|a| a == "--once");
    let check_config = args.iter().any(|a| a == "--check-config");
    let print_paths = args.iter().any(|a| a == "--print-paths");

    let (paths, config, identity) = match bootstrap() {
        Ok(res) => res,
        Err(err) => {
            error!(error = %err, "failed to bootstrap clara-os");
            return ExitCode::FAILURE;
        }
    };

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
    tokio::spawn(async move {
        if let Err(err) = wait_for_termination_signal().await {
            error!(error = %err, "signal listener failed");
        }
        let _ = shutdown_tx.send(true);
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
