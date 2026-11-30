//! Default-deny capability policy and path-escape / zero-spend guards.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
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
}
