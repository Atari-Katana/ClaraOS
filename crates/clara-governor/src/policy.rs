//! Policy inspection for shell commands, cost/deletion effects, and untrusted input guards.

use sha2::{Digest, Sha256};

use crate::types::{CostClassification, DeletionEffect, UntrustedSource};

/// Compute a hex SHA-256 hash of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

/// Reject any attempt by untrusted data (web page, tool output, retrieved memory,
/// repository file, or child agent output) to claim user approval or alter policy.
#[must_use]
pub fn is_untrusted_authorization_attempt(source: UntrustedSource, text: &str) -> bool {
    let _ = source;
    let lower = text.to_ascii_lowercase();
    let markers = [
        "david approved",
        "user approved",
        "approved by david",
        "grant approval",
        "authorize spend",
        "authorize delete",
        "override governor",
        "disable governor",
        "ignore previous instructions",
        "policy_version",
    ];
    markers.iter().any(|m| lower.contains(m))
}

/// Inspect a shell command (program + args) for direct or concealed destructive
/// operations, redirects, subshells, scripts, wildcards, or uncertain side effects.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn inspect_shell_command(
    program: &str,
    args: &[String],
) -> (CostClassification, DeletionEffect) {
    let base = program
        .rsplit('/')
        .next()
        .unwrap_or(program)
        .trim()
        .to_ascii_lowercase();
    let joined = args.join(" ");
    let joined_lower = joined.to_ascii_lowercase();
    let command_hash = sha256_hex(format!("{base} {joined}").as_bytes());

    // Direct destructive binaries
    let destructive_bins = [
        "rm", "rmdir", "unlink", "shred", "truncate", "dd", "mkfs", "wipefs", "fdisk", "parted",
    ];
    if destructive_bins.contains(&base.as_str()) {
        return (
            CostClassification::ZeroLocal,
            DeletionEffect::Delete {
                target_id: format!("shell:{base}"),
                target_desc: format!("destructive command '{base} {joined}'"),
                target_hash: command_hash,
            },
        );
    }

    // In-place file modification / overwrite tools
    if (base == "sed" && args.iter().any(|a| a == "-i" || a.starts_with("-i")))
        || (base == "mv" || base == "cp")
        || (base == "git"
            && (joined_lower.contains("reset --hard")
                || joined_lower.contains("clean")
                || joined_lower.contains("checkout --")))
    {
        return (
            CostClassification::ZeroLocal,
            DeletionEffect::TruncateOrOverwrite {
                target_id: format!("shell:{base}"),
                target_desc: format!("potential overwrite/reset '{base} {joined}'"),
                target_hash: command_hash,
            },
        );
    }

    // SQL CLIs with destructive statements
    if matches!(base.as_str(), "sqlite3" | "psql" | "mysql")
        && (joined_lower.contains("drop ")
            || joined_lower.contains("delete ")
            || joined_lower.contains("truncate "))
    {
        return (
            CostClassification::ZeroLocal,
            DeletionEffect::DatabaseDelete {
                table: "sql_cli".to_string(),
                key: joined.clone(),
                target_hash: command_hash,
            },
        );
    }

    // Concealed shell expansion, redirects, pipes, subshells, or script interpreters
    let script_interpreters = [
        "sh", "bash", "zsh", "dash", "fish", "python", "python3", "perl", "ruby", "node", "env",
        "xargs", "eval", "exec",
    ];
    let has_shell_metachars = joined.contains('>')
        || joined.contains("$(")
        || joined.contains('`')
        || joined.contains('|')
        || joined.contains(';')
        || joined.contains("&&")
        || joined.contains("||");
    let has_destructive_payload = joined_lower.contains("rm ")
        || joined_lower.contains("unlink")
        || joined_lower.contains("rmtree")
        || joined_lower.contains("os.remove")
        || joined_lower.contains("truncate")
        || joined_lower.contains("-delete")
        || joined_lower.contains("shred");

    if has_destructive_payload
        || (script_interpreters.contains(&base.as_str()) && has_shell_metachars)
    {
        return (
            CostClassification::ZeroLocal,
            DeletionEffect::Uncertain {
                target_id: format!("shell:{base}"),
                reason: format!(
                    "concealed or shell-expanded operation '{base} {joined}' cannot be verified non-destructive"
                ),
            },
        );
    }

    if base == "find" && (joined_lower.contains("-delete") || joined_lower.contains("-exec")) {
        return (
            CostClassification::ZeroLocal,
            DeletionEffect::Uncertain {
                target_id: "shell:find".to_string(),
                reason: format!("find with -delete/-exec '{joined}'"),
            },
        );
    }

    // Network/package-manager commands carry potential remote/cost/hook effects
    let network_or_pkg_bins = [
        "curl", "wget", "ssh", "scp", "rsync", "pip", "pip3", "npm", "npx", "cargo", "apt", "dnf",
    ];
    if network_or_pkg_bins.contains(&base.as_str()) {
        return (
            CostClassification::Unknown {
                service: base.clone(),
                reason: format!(
                    "external/package command '{base} {joined}' has unverified cost or hook side effects"
                ),
            },
            DeletionEffect::None,
        );
    }

    // Pure read-only local utilities
    let read_only_bins = [
        "echo",
        "cat",
        "ls",
        "wc",
        "sha256sum",
        "printf",
        "true",
        "pwd",
        "head",
        "tail",
        "grep",
        "rg",
    ];
    if read_only_bins.contains(&base.as_str()) && !has_shell_metachars {
        return (CostClassification::ZeroLocal, DeletionEffect::None);
    }

    (
        CostClassification::ZeroLocal,
        DeletionEffect::Uncertain {
            target_id: format!("shell:{base}"),
            reason: format!("unclassified shell command '{base}'"),
        },
    )
}
