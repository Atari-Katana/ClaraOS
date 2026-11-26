//! Bubblewrap (`bwrap`) isolated command runner with timeouts and cancellation.

use std::path::Path;
use std::process::Stdio;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::process::Command;
use tokio::sync::watch;

use crate::error::{Result, SandboxError};
use crate::policy::SandboxPolicy;

/// Captured output and timing of a sandboxed execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub duration_ms: u64,
}

/// Runs commands inside an isolated Linux namespace via `/usr/bin/bwrap`.
pub struct SandboxRunner {
    bwrap_bin: String,
    policy: SandboxPolicy,
}

impl SandboxRunner {
    /// Create a new runner enforcing `policy`.
    #[must_use]
    pub fn new(policy: SandboxPolicy) -> Self {
        let bwrap_bin =
            std::env::var("CLARA_BWRAP_BIN").unwrap_or_else(|_| "/usr/bin/bwrap".to_string());
        Self { bwrap_bin, policy }
    }

    /// Execute `program` with `args` inside the isolated Bubblewrap sandbox.
    pub async fn run(
        &self,
        program: &str,
        args: &[&str],
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<SandboxOutput> {
        self.policy.authorize_command(program)?;
        if *cancel_rx.borrow() {
            return Err(SandboxError::Cancelled);
        }

        std::fs::create_dir_all(&self.policy.workspace_root).map_err(|e| {
            SandboxError::Execution(format!("failed to create workspace_root: {e}"))
        })?;

        let mut cmd = Command::new(&self.bwrap_bin);
        cmd.arg("--die-with-parent")
            .arg("--new-session")
            .arg("--unshare-pid")
            .arg("--unshare-ipc")
            .arg("--unshare-uts")
            .arg("--unshare-cgroup-try")
            .arg("--cap-drop")
            .arg("ALL");

        if !self.policy.allow_network {
            cmd.arg("--unshare-net");
        }

        for sys_dir in ["/usr", "/bin", "/lib", "/lib64"] {
            if Path::new(sys_dir).exists() {
                cmd.arg("--ro-bind").arg(sys_dir).arg(sys_dir);
            }
        }

        cmd.arg("--proc")
            .arg("/proc")
            .arg("--dev")
            .arg("/dev")
            .arg("--tmpfs")
            .arg("/tmp")
            .arg("--bind")
            .arg(&self.policy.workspace_root)
            .arg("/workspace")
            .arg("--chdir")
            .arg("/workspace")
            .arg("--clearenv")
            .arg("--setenv")
            .arg("PATH")
            .arg("/usr/bin:/bin")
            .arg("--setenv")
            .arg("HOME")
            .arg("/workspace")
            .arg("--");

        let has_limits = self.policy.max_memory_bytes.is_some()
            || self.policy.max_cpu_seconds.is_some()
            || self.policy.max_pids.is_some();
        if has_limits && Path::new("/usr/bin/prlimit").exists() {
            cmd.arg("/usr/bin/prlimit");
            if let Some(mem) = self.policy.max_memory_bytes {
                cmd.arg(format!("--as={mem}"));
            }
            if let Some(cpu) = self.policy.max_cpu_seconds {
                cmd.arg(format!("--cpu={cpu}"));
            }
            if let Some(pids) = self.policy.max_pids {
                cmd.arg(format!("--nproc={pids}"));
            }
            cmd.arg("--");
        }

        cmd.arg(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let started = Instant::now();
        let child = cmd
            .spawn()
            .map_err(|e| SandboxError::Execution(format!("failed to spawn bwrap: {e}")))?;

        let out = tokio::select! {
            _ = cancel_rx.changed() => {
                return Err(SandboxError::Cancelled);
            }
            () = tokio::time::sleep(self.policy.max_wall_time) => {
                return Err(SandboxError::Timeout(
                    u64::try_from(self.policy.max_wall_time.as_millis()).unwrap_or(u64::MAX),
                ));
            }
            res = child.wait_with_output() => {
                res.map_err(|e| SandboxError::Execution(format!("wait failed: {e}")))?
            }
        };

        let max_b = self.policy.max_output_bytes;
        let stdout_slice = &out.stdout[..out.stdout.len().min(max_b)];
        let stderr_slice = &out.stderr[..out.stderr.len().min(max_b)];

        Ok(SandboxOutput {
            exit_code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(stdout_slice).into_owned(),
            stderr: String::from_utf8_lossy(stderr_slice).into_owned(),
            duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[tokio::test]
    async fn sandbox_allows_workspace_work_and_blocks_escapes_and_network() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("hello.txt"), "clara-sandbox-ok\n").unwrap();

        let policy = SandboxPolicy::strict(ws.clone());

        // 1. Path escape & network & disallowed command blocked at policy layer
        assert!(policy
            .resolve_workspace_path(Path::new("../../etc/passwd"))
            .is_err());
        assert!(policy.authorize_network_host("api.openai.com").is_err());
        assert!(policy.authorize_command("curl").is_err());
        assert!(policy.authorize_command("python3").is_err());

        // 2. Real Bubblewrap execution if /usr/bin/bwrap is present
        if !Path::new("/usr/bin/bwrap").exists() {
            return;
        }
        let runner = SandboxRunner::new(policy);
        let (_tx, rx) = watch::channel(false);

        let ok_out = runner.run("cat", &["hello.txt"], rx.clone()).await.unwrap();
        assert_eq!(ok_out.exit_code, 0);
        assert_eq!(ok_out.stdout.trim(), "clara-sandbox-ok");

        // Attempting to read host /etc/passwd fails inside bwrap (not mounted!)
        let esc_out = runner.run("cat", &["/etc/passwd"], rx).await.unwrap();
        assert_ne!(esc_out.exit_code, 0);
    }

    #[tokio::test]
    async fn sandbox_enforces_resource_limits() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("hello.txt"), "limit-check\n").unwrap();

        let mut policy = SandboxPolicy::strict(ws);
        assert_eq!(policy.max_memory_bytes, Some(512 * 1024 * 1024));
        assert_eq!(policy.max_cpu_seconds, Some(30));
        assert_eq!(policy.max_pids, Some(64));

        if !Path::new("/usr/bin/bwrap").exists() || !Path::new("/usr/bin/prlimit").exists() {
            return;
        }

        policy.max_memory_bytes = Some(256 * 1024 * 1024);
        policy.max_cpu_seconds = Some(15);
        policy.max_pids = Some(32);

        let runner = SandboxRunner::new(policy.clone());
        let (_tx, rx) = watch::channel(false);

        let limits_out = runner
            .run("cat", &["/proc/self/limits"], rx.clone())
            .await
            .unwrap();
        assert_eq!(limits_out.exit_code, 0, "stderr: {}", limits_out.stderr);
        assert!(limits_out.stdout.contains("268435456"));
        assert!(limits_out.stdout.contains("15"));
        assert!(limits_out.stdout.contains("32"));

        // Enforcing an impossibly small address space limit causes child failure.
        let mut tight_policy = policy;
        tight_policy.max_memory_bytes = Some(1024);
        let tight_runner = SandboxRunner::new(tight_policy);
        let fail_out = tight_runner.run("cat", &["hello.txt"], rx).await.unwrap();
        assert_ne!(fail_out.exit_code, 0);
    }
}
