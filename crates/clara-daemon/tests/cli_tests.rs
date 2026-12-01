//! CLI integration tests for `clara-os` context status and checkpoint flags.

use std::path::Path;
use std::process::Command;

use tempfile::TempDir;

fn run_clara_os(home: &Path, args: &[&str]) -> std::process::Output {
    let bin = env!("CARGO_BIN_EXE_clara-os");
    Command::new(bin)
        .args(args)
        .env("CLARA_CONFIG_HOME", home.join("cfg"))
        .env("CLARA_DATA_HOME", home.join("data"))
        .env("CLARA_STATE_HOME", home.join("state"))
        .env("CLARA_CACHE_HOME", home.join("cache"))
        .output()
        .expect("run clara-os binary")
}

#[test]
fn cli_context_status_and_checkpoint_exit_cleanly() {
    let tmp = TempDir::new().unwrap();

    // 1. --context-status prints real persistence/retention/outbox JSON and exits 0.
    let status_out = run_clara_os(tmp.path(), &["--context-status"]);
    assert!(
        status_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&status_out.stderr)
    );
    let status_json: serde_json::Value =
        serde_json::from_slice(&status_out.stdout).expect("valid context-status JSON");
    assert_eq!(status_json["persistence_health"], "ok");
    assert!(status_json["sessions_schema_version"].as_u64().unwrap_or(0) >= 2);
    assert_eq!(status_json["learning_pending"], 0);
    assert_eq!(status_json["retention_policy"]["enabled"], false);

    // 2. --checkpoint creates SQLite backup_to snapshots and exits 0.
    let ckpt_out = run_clara_os(tmp.path(), &["--checkpoint"]);
    assert!(
        ckpt_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ckpt_out.stderr)
    );
    let ckpt_json: serde_json::Value =
        serde_json::from_slice(&ckpt_out.stdout).expect("valid checkpoint JSON");
    let ckpt_dir = Path::new(
        ckpt_json["checkpoint_dir"]
            .as_str()
            .expect("checkpoint_dir string"),
    );
    assert!(ckpt_dir.join("sessions.sqlite3").exists());
    assert!(ckpt_dir.join("memory.sqlite3").exists());
    assert!(ckpt_dir.join("governor.sqlite3").exists());
}
