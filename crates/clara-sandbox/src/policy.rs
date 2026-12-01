//! Default-deny capability policy and path-escape / zero-spend guards.

use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::{Result, SandboxError};

/// Capability-based sandbox policy (default-deny).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxPolicy {
    /// Isolated workspace directory mounted read-write at `/workspace`.
    pub workspace_root: PathBuf,
    /// Allowlisted command names (basenames only).
    pub allowed_commands: HashSet<String>,
    /// Network access (must remain `false` by default).
    pub allow_network: bool,
    /// Maximum wall-clock runtime per tool invocation.
    pub max_wall_time: Duration,
    /// Maximum captured stdout/stderr bytes.
    pub max_output_bytes: usize,
    /// Maximum virtual memory (address space) in bytes, if limited.
    #[serde(default)]
    pub max_memory_bytes: Option<u64>,
    /// Maximum CPU time in seconds, if limited.
    #[serde(default)]
    pub max_cpu_seconds: Option<u64>,
    /// Maximum number of processes/threads (`RLIMIT_NPROC`), if limited.
    #[serde(default)]
    pub max_pids: Option<u64>,
    /// Explicitly allowlisted network hostnames (requires `allow_network = true` as well).
    #[serde(default)]
    pub allowed_hosts: HashSet<String>,
    /// Read-only host paths mounted inside `bwrap` via `--ro-bind`.
    #[serde(default)]
    pub allowed_ro_paths: Vec<PathBuf>,
    /// Whether non-`/workspace` absolute paths are permitted in command arguments.
    #[serde(default)]
    pub allow_absolute_arg_paths: bool,
    /// Safe extra environment variables injected into the sandbox via `--setenv`.
    #[serde(default)]
    pub env_allowlist: BTreeMap<String, String>,
}

impl SandboxPolicy {
    /// Create a strict default-deny policy scoped to `workspace_root`.
    #[must_use]
    pub fn strict(workspace_root: PathBuf) -> Self {
        let allowed_commands = ["echo", "cat", "ls", "wc", "sha256sum", "printf", "true"]
            .into_iter()
            .map(String::from)
            .collect();
        Self {
            workspace_root,
            allowed_commands,
            allow_network: false,
            max_wall_time: Duration::from_secs(10),
            max_output_bytes: 64 * 1024,
            max_memory_bytes: Some(512 * 1024 * 1024),
            max_cpu_seconds: Some(30),
            max_pids: Some(64),
            allowed_hosts: HashSet::new(),
            allowed_ro_paths: Vec::new(),
            allow_absolute_arg_paths: false,
            env_allowlist: BTreeMap::new(),
        }
    }

    /// Validate that `program` is an allowlisted basename (no path separators).
    pub fn authorize_command(&self, program: &str) -> Result<()> {
        if program.contains('/') || program.contains('\\') || program.trim().is_empty() {
            return Err(SandboxError::PolicyDenied(format!(
                "command '{program}' must be an allowlisted basename without path separators"
            )));
        }
        if !self.allowed_commands.contains(program) {
            return Err(SandboxError::PolicyDenied(format!(
                "command '{program}' is not in allowed_commands"
            )));
        }
        Ok(())
    }

    /// Validate both `program` and `args` against command allowlist, NUL bytes, and path-escape rules.
    pub fn authorize_invocation(&self, program: &str, args: &[&str]) -> Result<()> {
        self.authorize_command(program)?;

        let mut after_double_dash = false;
        for arg in args {
            if arg.contains('\0') {
                return Err(SandboxError::PolicyDenied(
                    "argument contains NUL byte".to_string(),
                ));
            }
            if !after_double_dash && *arg == "--" {
                after_double_dash = true;
                continue;
            }
            let is_flag = !after_double_dash && arg.starts_with('-');
            if !is_flag {
                let path = Path::new(arg);
                if path
                    .components()
                    .any(|c| matches!(c, Component::ParentDir))
                {
                    return Err(SandboxError::PathEscape(format!(
                        "path traversal '..' not permitted in argument '{arg}'"
                    )));
                }
                if !self.allow_absolute_arg_paths
                    && path.is_absolute()
                    && !path.starts_with("/workspace")
                {
                    return Err(SandboxError::PathEscape(format!(
                        "absolute path '{arg}' outside /workspace not permitted"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Resolve a relative path inside `workspace_root`, blocking `..` or symlink escapes.
    pub fn resolve_workspace_path(&self, rel: &Path) -> Result<PathBuf> {
        if rel.is_absolute() {
            return Err(SandboxError::PathEscape(format!(
                "absolute path '{}' not permitted",
                rel.display()
            )));
        }
        let canon_root = std::fs::canonicalize(&self.workspace_root)
            .map_err(|e| SandboxError::Execution(format!("canonicalize workspace failed: {e}")))?;
        let candidate = canon_root.join(rel);
        let check_target = if candidate.symlink_metadata().is_ok() {
            std::fs::canonicalize(&candidate)
        } else {
            // Walk up to the deepest existing ancestor so non-existent subdirectories succeed
            // while still canonicalizing any symlinked ancestors.
            let mut existing = candidate.as_path();
            let mut suffix: Vec<&std::ffi::OsStr> = Vec::new();
            while existing.symlink_metadata().is_err() {
                let Some(name) = existing.file_name() else {
                    break;
                };
                suffix.push(name);
                let Some(parent) = existing.parent() else {
                    break;
                };
                existing = parent;
            }
            std::fs::canonicalize(existing).map(|mut base| {
                for comp in suffix.into_iter().rev() {
                    base.push(comp);
                }
                base
            })
        }
        .map_err(|e| SandboxError::PathEscape(format!("path resolution failed: {e}")))?;

        if !check_target.starts_with(&canon_root) {
            return Err(SandboxError::PathEscape(format!(
                "'{}' escapes workspace '{}'",
                rel.display(),
                canon_root.display()
            )));
        }
        Ok(check_target)
    }

    /// Reject network/paid-API access unless explicitly authorized.
    pub fn authorize_network_host(&self, host: &str) -> Result<()> {
        if !self.allow_network {
            return Err(SandboxError::PolicyDenied(format!(
                "network access to '{host}' blocked by default-deny policy"
            )));
        }
        let lower = host.to_ascii_lowercase();
        let paid_domains = [
            "openai.com",
            "anthropic.com",
            "stripe.com",
            "googleapis.com",
        ];
        if paid_domains.iter().any(|d| lower.contains(d)) {
            return Err(SandboxError::PolicyDenied(format!(
                "paid/billable host '{host}' blocked by zero-spend policy"
            )));
        }
        if !self.allowed_hosts.contains(host) {
            return Err(SandboxError::PolicyDenied(format!(
                "host '{host}' is not in allowed_hosts"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn broken_symlink_escape_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();

        let broken_link = ws.join("dangling_escape");
        std::os::unix::fs::symlink("/etc/nonexistent_clara_target", &broken_link).unwrap();

        let policy = SandboxPolicy::strict(ws);
        let err = policy
            .resolve_workspace_path(Path::new("dangling_escape"))
            .unwrap_err();
        assert!(
            matches!(err, SandboxError::PathEscape(_)),
            "expected PathEscape for broken symlink, got: {err:?}"
        );
    }

    #[test]
    fn authorize_invocation_blocks_traversal_absolute_and_nul_allows_workspace() {
        let tmp = TempDir::new().unwrap();
        let mut policy = SandboxPolicy::strict(tmp.path().to_path_buf());

        // Relative paths, flags, and /workspace paths are allowed
        assert!(policy.authorize_invocation("cat", &["hello.txt"]).is_ok());
        assert!(policy
            .authorize_invocation("cat", &["-n", "sub/file.txt"])
            .is_ok());
        assert!(policy
            .authorize_invocation("cat", &["/workspace/hello.txt"])
            .is_ok());
        assert!(policy.authorize_invocation("ls", &["/workspace"]).is_ok());

        // Traversal '..' blocked
        assert!(matches!(
            policy.authorize_invocation("cat", &["../secret.txt"]),
            Err(SandboxError::PathEscape(_))
        ));
        assert!(matches!(
            policy.authorize_invocation("cat", &["sub/../../etc/passwd"]),
            Err(SandboxError::PathEscape(_))
        ));
        assert!(matches!(
            policy.authorize_invocation("cat", &["--", "-foo/../secret"]),
            Err(SandboxError::PathEscape(_))
        ));

        // Absolute path outside /workspace blocked by default
        assert!(matches!(
            policy.authorize_invocation("cat", &["/etc/passwd"]),
            Err(SandboxError::PathEscape(_))
        ));
        assert!(matches!(
            policy.authorize_invocation("cat", &["/workspace2/file"]),
            Err(SandboxError::PathEscape(_))
        ));

        // NUL bytes blocked
        assert!(matches!(
            policy.authorize_invocation("echo", &["hello\0world"]),
            Err(SandboxError::PolicyDenied(_))
        ));

        // Allowed when allow_absolute_arg_paths is true
        policy.allow_absolute_arg_paths = true;
        assert!(policy.authorize_invocation("cat", &["/etc/passwd"]).is_ok());
    }

    #[test]
    fn authorize_network_host_requires_allow_network_and_allowed_hosts() {
        let tmp = TempDir::new().unwrap();
        let mut policy = SandboxPolicy::strict(tmp.path().to_path_buf());
        policy.allowed_hosts.insert("example.com".to_string());

        // allow_network is false -> blocked even if in allowed_hosts
        assert!(matches!(
            policy.authorize_network_host("example.com"),
            Err(SandboxError::PolicyDenied(_))
        ));

        // allow_network is true -> only allowed_hosts permitted, paid domains still blocked
        policy.allow_network = true;
        assert!(policy.authorize_network_host("example.com").is_ok());
        assert!(matches!(
            policy.authorize_network_host("other.org"),
            Err(SandboxError::PolicyDenied(_))
        ));

        policy.allowed_hosts.insert("api.openai.com".to_string());
        assert!(matches!(
            policy.authorize_network_host("api.openai.com"),
            Err(SandboxError::PolicyDenied(_))
        ));
    }
}
