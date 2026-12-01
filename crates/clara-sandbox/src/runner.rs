//! Bubblewrap (`bwrap`) isolated command runner with timeouts and cancellation.

use std::path::Path;
use std::process::Stdio;
use std::time::Instant;

use chrono::Utc;
use clara_governor::{
    ActionInitiator, ActionOperation, AutonomyGovernor, EffectfulAction, ExplicitUserGrant,
    GovernorDecision,
};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt};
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

    /// Evaluate `program` and `args` through `governor` before spawning `bwrap`.
    pub async fn run_governed(
        &self,
        governor: &AutonomyGovernor,
        program: &str,
        args: &[&str],
        initiator: ActionInitiator,
        explicit_grant: Option<ExplicitUserGrant>,
        cancel_rx: watch::Receiver<bool>,
    ) -> Result<SandboxOutput> {
        let action = EffectfulAction {
            tool_name: format!("sandbox:{program}"),
            operation: ActionOperation::ShellCommand {
                program: program.to_string(),
                args: args.iter().map(|arg| (*arg).to_string()).collect(),
            },
            initiator,
            capability_available: true,
            explicit_grant,
        };
        let decision = governor
            .evaluate(&action, Utc::now())
            .map_err(|e| SandboxError::PolicyDenied(format!("governor evaluation failed: {e}")))?;

        match decision {
            GovernorDecision::Allow { .. } => self.run(program, args, cancel_rx).await,
            GovernorDecision::ApprovalRequired {
                approval_id,
                reason,
                ..
            } => Err(SandboxError::PolicyDenied(format!(
                "governor approval required ({approval_id}): {reason}"
            ))),
            GovernorDecision::Unavailable { reason, .. } => Err(SandboxError::PolicyDenied(
                format!("governor capability unavailable: {reason}"),
            )),
            GovernorDecision::EvidenceRequired { reason, .. } => Err(SandboxError::PolicyDenied(
                format!("governor evidence required: {reason}"),
            )),
        }
    }

    fn build_command(&self, program: &str, args: &[&str]) -> Command {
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

        cmd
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

        let mut cmd = self.build_command(program, args);

        let started = Instant::now();
        let mut child = cmd
            .spawn()
            .map_err(|e| SandboxError::Execution(format!("failed to spawn bwrap: {e}")))?;

        let limit =
            u64::try_from(self.policy.max_output_bytes.saturating_add(1)).unwrap_or(u64::MAX);
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let outcome = {
            let timeout = tokio::time::sleep(self.policy.max_wall_time);
            tokio::pin!(timeout);
            let wait_fut = async {
                let (stdout_res, stderr_res, status_res) = tokio::join!(
                    read_bounded_stream(stdout_pipe, limit),
                    read_bounded_stream(stderr_pipe, limit),
                    child.wait(),
                );
                Ok::<_, std::io::Error>((stdout_res?, stderr_res?, status_res?))
            };
            tokio::pin!(wait_fut);
            let mut cancel_closed = false;

            loop {
                tokio::select! {
                    res = cancel_rx.changed(), if !cancel_closed => {
                        match res {
                            Ok(()) => {
                                if *cancel_rx.borrow() {
                                    break SelectOutcome::Cancelled;
                                }
                            }
                            Err(_) => {
                                cancel_closed = true;
                            }
                        }
                    }
                    () = &mut timeout => {
                        break SelectOutcome::TimedOut;
                    }
                    res = &mut wait_fut => {
                        break SelectOutcome::Done(res);
                    }
                }
            }
        };

        let (stdout_bytes, stderr_bytes, status) = match outcome {
            SelectOutcome::Done(res) => {
                res.map_err(|e| SandboxError::Execution(format!("wait failed: {e}")))?
            }
            SelectOutcome::Cancelled => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(SandboxError::Cancelled);
            }
            SelectOutcome::TimedOut => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(SandboxError::Timeout(
                    u64::try_from(self.policy.max_wall_time.as_millis()).unwrap_or(u64::MAX),
                ));
            }
        };

        let max_b = self.policy.max_output_bytes;
        let stdout_slice = &stdout_bytes[..stdout_bytes.len().min(max_b)];
        let stderr_slice = &stderr_bytes[..stderr_bytes.len().min(max_b)];

        Ok(SandboxOutput {
            exit_code: status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(stdout_slice).into_owned(),
            stderr: String::from_utf8_lossy(stderr_slice).into_owned(),
            duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }
}

enum SelectOutcome {
    Done(std::io::Result<(Vec<u8>, Vec<u8>, std::process::ExitStatus)>),
    Cancelled,
    TimedOut,
}

async fn read_bounded_stream<R: AsyncRead + Unpin>(
    stream: Option<R>,
    limit: u64,
) -> std::io::Result<Vec<u8>> {
    let Some(reader) = stream else {
        return Ok(Vec::new());
    };
    let mut buf = Vec::new();
    reader.take(limit).read_to_end(&mut buf).await?;
    Ok(buf)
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

    #[tokio::test]
    async fn run_governed_intercepts_destructive_commands_and_allows_cat() {
        use clara_governor::GovernorStore;
        use std::sync::Arc;

        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("hello.txt"), "clara-sandbox-ok\n").unwrap();
        std::fs::write(ws.join("foo"), "keep-me\n").unwrap();

        let mut policy = SandboxPolicy::strict(ws.clone());
        policy.allowed_commands.insert("sh".to_string());
        policy.allowed_commands.insert("rm".to_string());
        let runner = SandboxRunner::new(policy);

        let gov = AutonomyGovernor::new(Arc::new(GovernorStore::open_in_memory().unwrap()));
        let (_tx, rx) = watch::channel(false);

        let sh_res = runner
            .run_governed(
                &gov,
                "sh",
                &["-c", "rm -f foo"],
                ActionInitiator::BackgroundAutonomy,
                None,
                rx.clone(),
            )
            .await;
        assert!(matches!(sh_res, Err(SandboxError::PolicyDenied(_))));
        assert!(ws.join("foo").exists());

        let rm_res = runner
            .run_governed(
                &gov,
                "rm",
                &["-rf", "foo"],
                ActionInitiator::BackgroundAutonomy,
                None,
                rx.clone(),
            )
            .await;
        assert!(matches!(rm_res, Err(SandboxError::PolicyDenied(_))));
        assert!(ws.join("foo").exists());
        assert_eq!(gov.pending_approvals().unwrap().len(), 2);

        if !Path::new("/usr/bin/bwrap").exists() {
            return;
        }
        let cat_out = runner
            .run_governed(
                &gov,
                "cat",
                &["hello.txt"],
                ActionInitiator::BackgroundAutonomy,
                None,
                rx,
            )
            .await
            .unwrap();
        assert_eq!(cat_out.exit_code, 0);
        assert_eq!(cat_out.stdout.trim(), "clara-sandbox-ok");
    }

    #[tokio::test]
    async fn dropping_cancel_sender_does_not_cancel_running_command() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();

        let fake_bwrap = tmp.path().join("fake_bwrap.sh");
        std::fs::write(&fake_bwrap, "#!/bin/sh\nsleep 0.05\nprintf 'completed'\n").unwrap();
        let mut perms = std::fs::metadata(&fake_bwrap).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_bwrap, perms).unwrap();

        let policy = SandboxPolicy::strict(ws);
        let mut runner = SandboxRunner::new(policy);
        runner.bwrap_bin = fake_bwrap.to_string_lossy().into_owned();

        let (tx, rx) = watch::channel(false);
        let handle = tokio::spawn(async move { runner.run("cat", &["ignored"], rx).await });

        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        drop(tx);

        let out = handle.await.unwrap().unwrap();
        assert_eq!(out.exit_code, 0);
        assert_eq!(out.stdout, "completed");
    }

    #[tokio::test]
    async fn cancellation_kills_and_reaps_child_immediately() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();
        let pid_file = tmp.path().join("child.pid");

        let fake_bwrap = tmp.path().join("fake_bwrap.sh");
        std::fs::write(
            &fake_bwrap,
            format!("#!/bin/sh\necho $$ > \"{}\"\nexec sleep 10\n", pid_file.display()),
        )
        .unwrap();
        let mut perms = std::fs::metadata(&fake_bwrap).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_bwrap, perms).unwrap();

        let policy = SandboxPolicy::strict(ws);
        let mut runner = SandboxRunner::new(policy);
        runner.bwrap_bin = fake_bwrap.to_string_lossy().into_owned();

        let (tx, rx) = watch::channel(false);
        let handle = tokio::spawn(async move { runner.run("cat", &["ignored"], rx).await });

        // Wait for the child to write its PID.
        let mut pid = None;
        for _ in 0..50 {
            if let Ok(contents) = std::fs::read_to_string(&pid_file) {
                if let Ok(parsed) = contents.trim().parse::<u32>() {
                    pid = Some(parsed);
                    break;
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        let pid = pid.expect("fake_bwrap should have written its pid");

        tx.send(true).unwrap();
        let res = handle.await.unwrap();
        assert!(matches!(res, Err(SandboxError::Cancelled)));
        assert!(
            !Path::new(&format!("/proc/{pid}")).exists(),
            "child pid {pid} should be killed and reaped immediately"
        );
    }

    #[tokio::test]
    async fn timeout_kills_and_reaps_child_immediately() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();
        let pid_file = tmp.path().join("child.pid");

        let fake_bwrap = tmp.path().join("fake_bwrap.sh");
        std::fs::write(
            &fake_bwrap,
            format!("#!/bin/sh\necho $$ > \"{}\"\nexec sleep 10\n", pid_file.display()),
        )
        .unwrap();
        let mut perms = std::fs::metadata(&fake_bwrap).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_bwrap, perms).unwrap();

        let mut policy = SandboxPolicy::strict(ws);
        policy.max_wall_time = std::time::Duration::from_millis(100);
        let mut runner = SandboxRunner::new(policy);
        runner.bwrap_bin = fake_bwrap.to_string_lossy().into_owned();

        let (_tx, rx) = watch::channel(false);
        let res = runner.run("cat", &["ignored"], rx).await;
        assert!(matches!(res, Err(SandboxError::Timeout(_))));

        let pid: u32 = std::fs::read_to_string(&pid_file)
            .expect("fake_bwrap should have written its pid")
            .trim()
            .parse()
            .unwrap();
        assert!(
            !Path::new(&format!("/proc/{pid}")).exists(),
            "child pid {pid} should be killed and reaped immediately"
        );
    }
}
