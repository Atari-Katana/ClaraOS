//! Bubblewrap (`bwrap`) isolated command runner with timeouts and cancellation.

use std::path::{Path, PathBuf};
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

/// Host sandbox binary availability reported by [`SandboxRunner::check_capabilities`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxCapabilities {
    pub bwrap_path: String,
    pub bwrap_available: bool,
    pub prlimit_path: String,
    pub prlimit_available: bool,
}

/// Captured output and timing of a sandboxed execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub duration_ms: u64,
    #[serde(default)]
    pub stdout_truncated: bool,
    #[serde(default)]
    pub stderr_truncated: bool,
    #[serde(default)]
    pub prlimit_applied: bool,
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

    /// Return a reference to the active [`SandboxPolicy`].
    #[must_use]
    pub fn policy(&self) -> &SandboxPolicy {
        &self.policy
    }

    /// Inspect host availability of `bwrap` and `prlimit`.
    #[must_use]
    pub fn check_capabilities(&self) -> SandboxCapabilities {
        let prlimit_path = "/usr/bin/prlimit".to_string();
        SandboxCapabilities {
            bwrap_path: self.bwrap_bin.clone(),
            bwrap_available: Path::new(&self.bwrap_bin).exists(),
            prlimit_available: Path::new(&prlimit_path).exists(),
            prlimit_path,
        }
    }

    /// Return `true` if the configured `bwrap` binary exists on disk.
    #[must_use]
    pub fn is_bwrap_available(&self) -> bool {
        Path::new(&self.bwrap_bin).exists()
    }

    fn evaluate_governor(governor: &AutonomyGovernor, action: &EffectfulAction) -> Result<()> {
        let decision = governor
            .evaluate(action, Utc::now())
            .map_err(|e| SandboxError::PolicyDenied(format!("governor evaluation failed: {e}")))?;

        match decision {
            GovernorDecision::Allow { .. } => Ok(()),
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

    /// Read a file inside `workspace_root` after path-escape validation and governor evaluation.
    pub fn read_workspace_file(
        &self,
        governor: &AutonomyGovernor,
        rel: &Path,
        initiator: ActionInitiator,
    ) -> Result<Vec<u8>> {
        let path = self.policy.resolve_workspace_path(rel)?;
        let action = EffectfulAction {
            tool_name: "sandbox:read_file".to_string(),
            operation: ActionOperation::ReadOnly,
            initiator,
            capability_available: true,
            explicit_grant: None,
        };
        Self::evaluate_governor(governor, &action)?;
        std::fs::read(&path).map_err(|e| {
            SandboxError::Execution(format!(
                "failed to read workspace file '{}': {e}",
                path.display()
            ))
        })
    }

    /// Write a file inside `workspace_root` after path-escape validation and governor evaluation.
    pub fn write_workspace_file(
        &self,
        governor: &AutonomyGovernor,
        rel: &Path,
        data: &[u8],
        initiator: ActionInitiator,
        explicit_grant: Option<ExplicitUserGrant>,
    ) -> Result<PathBuf> {
        let path = self.policy.resolve_workspace_path(rel)?;
        let target_id = rel.display().to_string();
        let operation = if path.exists() {
            ActionOperation::VersionedEdit {
                target_id,
                prior_hash: None,
            }
        } else {
            ActionOperation::CreateOrAppend { target_id }
        };
        let action = EffectfulAction {
            tool_name: "sandbox:write_file".to_string(),
            operation,
            initiator,
            capability_available: true,
            explicit_grant,
        };
        Self::evaluate_governor(governor, &action)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                SandboxError::Execution(format!("failed to create parent directory: {e}"))
            })?;
        }
        std::fs::write(&path, data).map_err(|e| {
            SandboxError::Execution(format!(
                "failed to write workspace file '{}': {e}",
                path.display()
            ))
        })?;
        Ok(path)
    }

    /// List entries of a directory inside `workspace_root` after path-escape validation and governor evaluation.
    pub fn list_workspace_dir(
        &self,
        governor: &AutonomyGovernor,
        rel: &Path,
        initiator: ActionInitiator,
    ) -> Result<Vec<String>> {
        let path = self.policy.resolve_workspace_path(rel)?;
        let action = EffectfulAction {
            tool_name: "sandbox:list_dir".to_string(),
            operation: ActionOperation::ReadOnly,
            initiator,
            capability_available: true,
            explicit_grant: None,
        };
        Self::evaluate_governor(governor, &action)?;
        let read_dir = std::fs::read_dir(&path).map_err(|e| {
            SandboxError::Execution(format!(
                "failed to list workspace dir '{}': {e}",
                path.display()
            ))
        })?;
        let mut entries = Vec::new();
        for entry in read_dir {
            let entry = entry.map_err(|e| {
                SandboxError::Execution(format!("failed to read directory entry: {e}"))
            })?;
            entries.push(entry.file_name().to_string_lossy().into_owned());
        }
        entries.sort();
        Ok(entries)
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
        Self::evaluate_governor(governor, &action)?;
        self.run(program, args, cancel_rx).await
    }

    fn build_command(&self, program: &str, args: &[&str]) -> (Command, bool) {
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

        for ro_path in &self.policy.allowed_ro_paths {
            if ro_path.exists() {
                let mount_path =
                    std::fs::canonicalize(ro_path).unwrap_or_else(|_| ro_path.clone());
                cmd.arg("--ro-bind").arg(&mount_path).arg(&mount_path);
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
            .arg("/workspace");

        for (key, value) in &self.policy.env_allowlist {
            cmd.arg("--setenv").arg(key).arg(value);
        }

        cmd.arg("--");

        let has_limits = self.policy.max_memory_bytes.is_some()
            || self.policy.max_cpu_seconds.is_some()
            || self.policy.max_pids.is_some();
        let prlimit_applied = has_limits && Path::new("/usr/bin/prlimit").exists();
        if prlimit_applied {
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

        (cmd, prlimit_applied)
    }

    /// Execute `program` with `args` inside the isolated Bubblewrap sandbox.
    pub async fn run(
        &self,
        program: &str,
        args: &[&str],
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<SandboxOutput> {
        self.policy.authorize_invocation(program, args)?;
        if *cancel_rx.borrow() {
            return Err(SandboxError::Cancelled);
        }

        std::fs::create_dir_all(&self.policy.workspace_root).map_err(|e| {
            SandboxError::Execution(format!("failed to create workspace_root: {e}"))
        })?;

        let (mut cmd, prlimit_applied) = self.build_command(program, args);

        let started = Instant::now();
        let mut child = cmd
            .spawn()
            .map_err(|e| SandboxError::Execution(format!("failed to spawn bwrap: {e}")))?;

        let max_bytes = self.policy.max_output_bytes;
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let outcome = {
            let timeout = tokio::time::sleep(self.policy.max_wall_time);
            tokio::pin!(timeout);
            let wait_fut = async {
                let (stdout_res, stderr_res, status_res) = tokio::join!(
                    read_bounded_stream(stdout_pipe, max_bytes),
                    read_bounded_stream(stderr_pipe, max_bytes),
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

        let ((stdout_bytes, stdout_truncated), (stderr_bytes, stderr_truncated), status) =
            match outcome {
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

        Ok(SandboxOutput {
            exit_code: status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
            stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
            duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            stdout_truncated,
            stderr_truncated,
            prlimit_applied,
        })
    }
}

type StreamCapture = (Vec<u8>, bool);

enum SelectOutcome {
    Done(std::io::Result<(StreamCapture, StreamCapture, std::process::ExitStatus)>),
    Cancelled,
    TimedOut,
}

async fn read_bounded_stream<R: AsyncRead + Unpin>(
    stream: Option<R>,
    max_bytes: usize,
) -> std::io::Result<StreamCapture> {
    let Some(mut reader) = stream else {
        return Ok((Vec::new(), false));
    };
    let mut captured = Vec::new();
    let mut truncated = false;
    let mut scratch = [0u8; 4096];

    loop {
        let n = reader.read(&mut scratch).await?;
        if n == 0 {
            break;
        }
        if captured.len() < max_bytes {
            let remaining = max_bytes - captured.len();
            let to_copy = n.min(remaining);
            captured.extend_from_slice(&scratch[..to_copy]);
            if n > remaining {
                truncated = true;
            }
        } else {
            truncated = true;
        }
    }

    Ok((captured, truncated))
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

        // Attempting to read host /etc/passwd is blocked by authorize_invocation first
        let esc_err = runner.run("cat", &["/etc/passwd"], rx.clone()).await;
        assert!(matches!(esc_err, Err(SandboxError::PathEscape(_))));

        // Even with allow_absolute_arg_paths = true, /etc/passwd fails inside bwrap (not mounted!)
        let mut abs_policy = runner.policy().clone();
        abs_policy.allow_absolute_arg_paths = true;
        let abs_runner = SandboxRunner::new(abs_policy);
        let esc_out = abs_runner.run("cat", &["/etc/passwd"], rx).await.unwrap();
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
        policy.allow_absolute_arg_paths = true;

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

    #[tokio::test]
    async fn run_drains_large_stdout_and_sets_stdout_truncated() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();

        let fake_bwrap = tmp.path().join("fake_bwrap.sh");
        // Produce 2048 bytes of 'A' on stdout; if SIGPIPE kills it, exit code would be non-zero.
        std::fs::write(
            &fake_bwrap,
            "#!/bin/sh\nhead -c 2048 /dev/zero | tr '\\0' 'A'\n",
        )
        .unwrap();
        let mut perms = std::fs::metadata(&fake_bwrap).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_bwrap, perms).unwrap();

        let mut policy = SandboxPolicy::strict(ws);
        policy.max_output_bytes = 128;
        let mut runner = SandboxRunner::new(policy);
        runner.bwrap_bin = fake_bwrap.to_string_lossy().into_owned();

        let (_tx, rx) = watch::channel(false);
        let out = runner.run("echo", &["ignored"], rx).await.unwrap();
        assert_eq!(out.exit_code, 0);
        assert_eq!(out.stdout.len(), 128);
        assert!(out.stdout_truncated);
        assert!(!out.stderr_truncated);
    }

    #[tokio::test]
    async fn run_rejects_disallowed_args_via_authorize_invocation() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();

        let runner = SandboxRunner::new(SandboxPolicy::strict(ws));
        let (_tx, rx) = watch::channel(false);

        let err = runner
            .run("cat", &["../outside.txt"], rx.clone())
            .await
            .unwrap_err();
        assert!(matches!(err, SandboxError::PathEscape(_)));

        let err_abs = runner.run("cat", &["/etc/passwd"], rx).await.unwrap_err();
        assert!(matches!(err_abs, SandboxError::PathEscape(_)));
    }

    #[test]
    fn check_capabilities_reports_bwrap_and_prlimit_availability() {
        let tmp = TempDir::new().unwrap();
        let policy = SandboxPolicy::strict(tmp.path().to_path_buf());
        let mut runner = SandboxRunner::new(policy);

        let missing = tmp.path().join("nonexistent-bwrap");
        runner.bwrap_bin = missing.to_string_lossy().into_owned();
        let caps = runner.check_capabilities();
        assert_eq!(caps.bwrap_path, runner.bwrap_bin);
        assert!(!caps.bwrap_available);
        assert!(!runner.is_bwrap_available());

        let existing = tmp.path().join("present-bwrap");
        std::fs::write(&existing, "").unwrap();
        runner.bwrap_bin = existing.to_string_lossy().into_owned();
        let caps2 = runner.check_capabilities();
        assert!(caps2.bwrap_available);
        assert!(runner.is_bwrap_available());
    }

    #[test]
    fn governed_workspace_file_operations_work_and_block_escapes() {
        use clara_governor::GovernorStore;
        use std::sync::Arc;

        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();

        let runner = SandboxRunner::new(SandboxPolicy::strict(ws));
        let gov = AutonomyGovernor::new(Arc::new(GovernorStore::open_in_memory().unwrap()));

        let written_path = runner
            .write_workspace_file(
                &gov,
                Path::new("nested/note.txt"),
                b"hello clara",
                ActionInitiator::Chat,
                None,
            )
            .unwrap();
        assert!(written_path.ends_with("nested/note.txt"));

        let data = runner
            .read_workspace_file(
                &gov,
                Path::new("nested/note.txt"),
                ActionInitiator::BackgroundAutonomy,
            )
            .unwrap();
        assert_eq!(data, b"hello clara");

        let entries = runner
            .list_workspace_dir(
                &gov,
                Path::new("nested"),
                ActionInitiator::BackgroundAutonomy,
            )
            .unwrap();
        assert_eq!(entries, vec!["note.txt".to_string()]);

        // Path escapes rejected
        assert!(matches!(
            runner.read_workspace_file(
                &gov,
                Path::new("../escape.txt"),
                ActionInitiator::Chat
            ),
            Err(SandboxError::PathEscape(_))
        ));
        assert!(matches!(
            runner.write_workspace_file(
                &gov,
                Path::new("/etc/evil"),
                b"x",
                ActionInitiator::Chat,
                None
            ),
            Err(SandboxError::PathEscape(_))
        ));
        assert!(matches!(
            runner.list_workspace_dir(
                &gov,
                Path::new("../../"),
                ActionInitiator::Chat
            ),
            Err(SandboxError::PathEscape(_))
        ));
    }
}
