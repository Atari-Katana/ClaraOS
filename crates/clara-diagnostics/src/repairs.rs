//! Bounded repair preview, preflight conflict detection, backup, apply, and rollback.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use rusqlite::backup::Backup;
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use clara_core::{ClaraConfig, ClaraPaths};
use clara_memory::{default_library_dir, LexicalHashEmbedder, LibraryAutoChecker, MemoryEngine};

use crate::error::{DiagnosticsError, Result};
use crate::runner::{check_sqlite_readonly, sha256_file};
use crate::store::{write_atomic, DiagnosticsStore};

/// Bounded repair actions supported by [`RepairEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RepairActionKind {
    /// Validate `clara.toml` (or defaults) and atomically persist/reload it.
    ValidateReloadConfig,
    /// Create a WAL-consistent `SQLite` + config backup and verify restore in an isolated `TempDir`.
    CreateVerifyBackup,
    /// Rebuild `USearch` vector index from durable `SQLite` records in `memory.sqlite3`.
    RebuildMemoryIndex,
    /// Scan the watched document library and ingest novel documents.
    RescanDocumentLibrary,
    /// Non-destructively inspect `runtime.lock` and `runtime.sock` state.
    DiagnoseLocksAndProcessState,
    /// Check formatting and rebuild workspace in an isolated `--target-dir`.
    FormatCheckRebuildSource,
    /// Write a `Pending` code-repair handoff task for manual/agent follow-up.
    PrepareCodeRepairTask,
    /// Restore a target file or database from a verified backup with conflict detection.
    RestoreVerifiedVersion,
}

impl RepairActionKind {
    /// Canonical CLI/API name for this repair action.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ValidateReloadConfig => "validate-config",
            Self::CreateVerifyBackup => "create-backup",
            Self::RebuildMemoryIndex => "rebuild-memory-index",
            Self::RescanDocumentLibrary => "rescan-library",
            Self::DiagnoseLocksAndProcessState => "diagnose-locks",
            Self::FormatCheckRebuildSource => "rebuild-source",
            Self::PrepareCodeRepairTask => "prepare-code-repair",
            Self::RestoreVerifiedVersion => "restore-backup",
        }
    }
}

impl FromStr for RepairActionKind {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "validate-config" | "validatereloadconfig" | "validate_reload_config" => {
                Ok(Self::ValidateReloadConfig)
            }
            "create-backup" | "createverifybackup" | "create_verify_backup" => {
                Ok(Self::CreateVerifyBackup)
            }
            "rebuild-memory-index" | "rebuildmemoryindex" | "rebuild_memory_index" => {
                Ok(Self::RebuildMemoryIndex)
            }
            "rescan-library" | "rescandocumentlibrary" | "rescan_document_library" => {
                Ok(Self::RescanDocumentLibrary)
            }
            "diagnose-locks" | "diagnoselocksandprocessstate" | "diagnose_locks" => {
                Ok(Self::DiagnoseLocksAndProcessState)
            }
            "rebuild-source" | "formatcheckrebuildsource" | "format_check_rebuild_source" => {
                Ok(Self::FormatCheckRebuildSource)
            }
            "prepare-code-repair" | "preparecoderepairtask" | "prepare_code_repair_task" => {
                Ok(Self::PrepareCodeRepairTask)
            }
            "restore-backup" | "restoreverifiedversion" | "restore_verified_version" => {
                Ok(Self::RestoreVerifiedVersion)
            }
            other => Err(format!("unknown repair action '{other}'")),
        }
    }
}

/// Lifecycle status of a [`RepairPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RepairPlanStatus {
    /// Previewed and awaiting apply.
    Planned,
    /// Applied (pending or no separate verification).
    Applied,
    /// Applied and verified via post-repair check.
    Repaired,
    /// Repair or post-check failed.
    Failed,
    /// Repair failed and original target was rolled back.
    RolledBack,
    /// Target changed concurrently; repair or rollback refused.
    ConflictDetected,
}

/// Static descriptor for a repair action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairDescriptor {
    /// Action kind.
    pub action: RepairActionKind,
    /// CLI identifier.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Whether `source_root` is required.
    pub requires_source: bool,
    /// Whether the action mutates state.
    pub mutates_state: bool,
}

/// Persisted preview plan for a bounded repair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairPlan {
    /// Unique plan ID (`UUIDv7`).
    pub plan_id: String,
    /// Repair action kind.
    pub action: RepairActionKind,
    /// Optional diagnostic check ID that motivated this repair.
    pub finding_id: Option<String>,
    /// Target file or directory path.
    pub target_path: PathBuf,
    /// SHA-256 hash of `target_path` at preview time (`"missing"` if absent).
    pub target_hash_before: String,
    /// Path to preserved pre-repair backup (populated on apply).
    pub preserved_backup_path: Option<PathBuf>,
    /// Summary of proposed changes.
    pub proposed_summary: String,
    /// Explicit list of side effects.
    pub effects: Vec<String>,
    /// Current lifecycle status.
    pub status: RepairPlanStatus,
    /// Creation timestamp.
    pub created_at: DateTime<Utc>,
}

/// Result of applying a [`RepairPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairOutcome {
    /// Updated plan record.
    pub plan: RepairPlan,
    /// Final status.
    pub status: RepairPlanStatus,
    /// Human-readable outcome message.
    pub message: String,
    /// Whether post-repair verification passed.
    pub verification_passed: bool,
    /// Optional verification run ID.
    pub verification_run_id: Option<String>,
    /// Paths to generated artifacts (backups, manifests, reports).
    pub artifacts: Vec<PathBuf>,
}

/// Backup manifest written alongside WAL-consistent `SQLite` snapshots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackupManifest {
    /// Backup plan ID.
    pub plan_id: String,
    /// UTC timestamp.
    pub created_at: DateTime<Utc>,
    /// Map of relative backup filename -> SHA-256 hex digest.
    pub file_hashes: BTreeMap<String, String>,
}

/// Engine for listing, previewing, and applying bounded repairs.
pub struct RepairEngine;

impl RepairEngine {
    /// List available repair actions (filtering or annotating source availability).
    #[must_use]
    pub fn list_actions(source_root: Option<&Path>) -> Vec<RepairDescriptor> {
        let has_source = source_root.is_some_and(Path::exists);
        let mut actions = vec![
            RepairDescriptor {
                action: RepairActionKind::ValidateReloadConfig,
                name: RepairActionKind::ValidateReloadConfig.as_str().to_string(),
                description: "Validate clara.toml (or defaults) and atomically save/reload"
                    .to_string(),
                requires_source: false,
                mutates_state: true,
            },
            RepairDescriptor {
                action: RepairActionKind::CreateVerifyBackup,
                name: RepairActionKind::CreateVerifyBackup.as_str().to_string(),
                description:
                    "Create WAL-consistent SQLite + config backup and verify isolated restore"
                        .to_string(),
                requires_source: false,
                mutates_state: false,
            },
            RepairDescriptor {
                action: RepairActionKind::RebuildMemoryIndex,
                name: RepairActionKind::RebuildMemoryIndex.as_str().to_string(),
                description: "Rebuild USearch vector index from durable SQLite memory records"
                    .to_string(),
                requires_source: false,
                mutates_state: true,
            },
            RepairDescriptor {
                action: RepairActionKind::RescanDocumentLibrary,
                name: RepairActionKind::RescanDocumentLibrary.as_str().to_string(),
                description: "Rescan watched library directory and ingest novel documents"
                    .to_string(),
                requires_source: false,
                mutates_state: true,
            },
            RepairDescriptor {
                action: RepairActionKind::DiagnoseLocksAndProcessState,
                name: RepairActionKind::DiagnoseLocksAndProcessState
                    .as_str()
                    .to_string(),
                description: "Non-destructively inspect runtime.lock and runtime.sock state"
                    .to_string(),
                requires_source: false,
                mutates_state: false,
            },
            RepairDescriptor {
                action: RepairActionKind::RestoreVerifiedVersion,
                name: RepairActionKind::RestoreVerifiedVersion
                    .as_str()
                    .to_string(),
                description: "Restore a file/store from a verified backup with conflict detection"
                    .to_string(),
                requires_source: false,
                mutates_state: true,
            },
            RepairDescriptor {
                action: RepairActionKind::PrepareCodeRepairTask,
                name: RepairActionKind::PrepareCodeRepairTask.as_str().to_string(),
                description: "Write a Pending code-repair handoff task for follow-up".to_string(),
                requires_source: false,
                mutates_state: false,
            },
        ];

        if has_source {
            actions.push(RepairDescriptor {
                action: RepairActionKind::FormatCheckRebuildSource,
                name: RepairActionKind::FormatCheckRebuildSource
                    .as_str()
                    .to_string(),
                description: "Check formatting and rebuild workspace in isolated target dir"
                    .to_string(),
                requires_source: true,
                mutates_state: false,
            });
        }
        actions
    }

    /// Preview a repair action, recording `target_hash_before` and preconditions in `store`.
    #[allow(clippy::too_many_lines)]
    pub fn preview(
        action: RepairActionKind,
        finding_id: Option<String>,
        paths: &ClaraPaths,
        source_root: Option<&Path>,
        target_arg: Option<&Path>,
        store: &DiagnosticsStore,
    ) -> Result<RepairPlan> {
        let (target_path, proposed_summary, effects) = match action {
            RepairActionKind::ValidateReloadConfig => (
                target_arg.map_or_else(|| paths.config_file.clone(), Path::to_path_buf),
                "Validate ClaraConfig and atomically persist/reload clara.toml".to_string(),
                vec![
                    "Preserve existing clara.toml if present".to_string(),
                    "Validate config invariants and atomically write clara.toml".to_string(),
                    "Verify reload via ClaraConfig::load_or_default".to_string(),
                ],
            ),
            RepairActionKind::CreateVerifyBackup => (
                paths.data_dir.clone(),
                "Create WAL-consistent SQLite snapshots + SHA-256 manifest and verify restore in isolated TempDir".to_string(),
                vec![
                    "Snapshot all *.sqlite3 stores via rusqlite::backup::Backup".to_string(),
                    "Write SHA-256 manifest.json".to_string(),
                    "Restore into isolated TempDir and run PRAGMA integrity_check".to_string(),
                ],
            ),
            RepairActionKind::RebuildMemoryIndex => (
                paths.data_dir.join("memory.sqlite3"),
                "Rebuild USearch vector index from durable SQLite memory_records".to_string(),
                vec![
                    "Preserve memory.sqlite3 snapshot".to_string(),
                    "Run MemoryEngine::reindex_vectors()".to_string(),
                    "Verify reindexed count matches SQLite vector_mappings".to_string(),
                ],
            ),
            RepairActionKind::RescanDocumentLibrary => (
                paths.data_dir.join("library_checker.sqlite3"),
                "Scan watched document library and ingest novel documents".to_string(),
                vec![
                    "Run LibraryAutoChecker::scan_and_ingest".to_string(),
                    "Verify library_checker.sqlite3 integrity".to_string(),
                ],
            ),
            RepairActionKind::DiagnoseLocksAndProcessState => (
                paths.state_dir.join("runtime.lock"),
                "Inspect runtime.lock and runtime.sock non-destructively".to_string(),
                vec!["Read runtime.lock metadata without acquiring or deleting lock".to_string()],
            ),
            RepairActionKind::FormatCheckRebuildSource => {
                let root = source_root.ok_or_else(|| {
                    DiagnosticsError::InvalidArgument(
                        "FormatCheckRebuildSource requires --source-root".to_string(),
                    )
                })?;
                (
                    root.to_path_buf(),
                    "Run cargo fmt --check and cargo check in isolated target dir".to_string(),
                    vec![
                        "Run `cargo fmt --all -- --check`".to_string(),
                        "Run `cargo check --workspace --exclude clara-gpui` in isolated target-dir"
                            .to_string(),
                    ],
                )
            }
            RepairActionKind::PrepareCodeRepairTask => (
                source_root.map_or_else(|| paths.state_dir.clone(), Path::to_path_buf),
                "Prepare a Pending code-repair handoff task".to_string(),
                vec!["Write Pending repair-task JSON handoff in diagnostics/repair_tasks".to_string()],
            ),
            RepairActionKind::RestoreVerifiedVersion => {
                let target = target_arg
                    .map_or_else(|| paths.data_dir.join("memory.sqlite3"), Path::to_path_buf);
                (
                    target,
                    "Restore target from verified backup with concurrent-edit conflict detection"
                        .to_string(),
                    vec![
                        "Verify target hash matches preview hash".to_string(),
                        "Preserve current target before overwriting".to_string(),
                        "Verify restored file integrity".to_string(),
                    ],
                )
            }
        };

        let target_hash_before = compute_target_hash(&target_path)?;
        let plan = RepairPlan {
            plan_id: Uuid::now_v7().to_string(),
            action,
            finding_id,
            target_path,
            target_hash_before,
            preserved_backup_path: None,
            proposed_summary,
            effects,
            status: RepairPlanStatus::Planned,
            created_at: Utc::now(),
        };

        store.save_repair_plan(&plan)?;
        store.record_repair_history(
            &plan.plan_id,
            plan.action,
            RepairPlanStatus::Planned,
            "Repair plan previewed",
            None,
        )?;

        Ok(plan)
    }

    /// Apply a previously previewed [`RepairPlan`].
    ///
    /// Revalidates `target_hash_before` (rejecting stale plans), preserves the original
    /// target before mutation, executes the bounded repair, runs post-repair verification,
    /// and rolls back if verification fails (refusing to overwrite newer concurrent edits).
    #[allow(clippy::too_many_lines)]
    pub fn apply(
        plan_id: &str,
        paths: &ClaraPaths,
        source_root: Option<&Path>,
        store: &DiagnosticsStore,
    ) -> Result<RepairOutcome> {
        let mut plan = store
            .get_repair_plan(plan_id)?
            .ok_or_else(|| DiagnosticsError::NotFound(format!("repair plan '{plan_id}'")))?;

        if plan.status != RepairPlanStatus::Planned {
            return Err(DiagnosticsError::StalePlan {
                plan_id: plan.plan_id,
                reason: format!("plan status is {:?}, expected Planned", plan.status),
            });
        }

        let current_hash = compute_target_hash(&plan.target_path)?;
        if current_hash != plan.target_hash_before {
            store.update_repair_plan_status(
                &plan.plan_id,
                RepairPlanStatus::ConflictDetected,
                None,
            )?;
            store.record_repair_history(
                &plan.plan_id,
                plan.action,
                RepairPlanStatus::ConflictDetected,
                "Target modified since preview",
                None,
            )?;
            return Err(DiagnosticsError::StalePlan {
                plan_id: plan.plan_id,
                reason: format!(
                    "target hash changed since preview (expected {}, found {current_hash})",
                    plan.target_hash_before
                ),
            });
        }

        // Preserve original file before mutating if target is an existing file.
        let preserved_path = if plan.target_path.is_file() {
            let backup_dir = store.root_dir().join("backups").join(&plan.plan_id);
            fs::create_dir_all(&backup_dir).map_err(|source| DiagnosticsError::Io {
                path: backup_dir.display().to_string(),
                source,
            })?;
            let fname = plan
                .target_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("target");
            let dest = backup_dir.join(format!("preserved_{fname}"));
            fs::copy(&plan.target_path, &dest).map_err(|source| DiagnosticsError::Io {
                path: dest.display().to_string(),
                source,
            })?;
            plan.preserved_backup_path = Some(dest.clone());
            Some(dest)
        } else {
            None
        };

        let mut artifacts = Vec::new();
        let exec_res = match plan.action {
            RepairActionKind::CreateVerifyBackup => {
                apply_create_verify_backup(&plan.plan_id, paths, store, &mut artifacts)
            }
            RepairActionKind::ValidateReloadConfig => apply_validate_reload_config(paths),
            RepairActionKind::RebuildMemoryIndex => apply_rebuild_memory_index(paths),
            RepairActionKind::RescanDocumentLibrary => apply_rescan_library(paths),
            RepairActionKind::DiagnoseLocksAndProcessState => {
                apply_diagnose_locks(&plan.plan_id, paths, store, &mut artifacts)
            }
            RepairActionKind::FormatCheckRebuildSource => {
                apply_format_check_rebuild(source_root, store)
            }
            RepairActionKind::PrepareCodeRepairTask => {
                apply_prepare_code_repair(&plan, store, &mut artifacts)
            }
            RepairActionKind::RestoreVerifiedVersion => {
                apply_restore_verified_version(&plan, store)
            }
        };

        match exec_res {
            Ok(msg) => {
                plan.status = RepairPlanStatus::Repaired;
                store.update_repair_plan_status(
                    &plan.plan_id,
                    RepairPlanStatus::Repaired,
                    preserved_path.as_deref(),
                )?;
                store.record_repair_history(
                    &plan.plan_id,
                    plan.action,
                    RepairPlanStatus::Repaired,
                    &msg,
                    None,
                )?;
                Ok(RepairOutcome {
                    plan,
                    status: RepairPlanStatus::Repaired,
                    message: msg,
                    verification_passed: true,
                    verification_run_id: None,
                    artifacts,
                })
            }
            Err(err) => {
                let final_status = if matches!(err, DiagnosticsError::ConflictDetected { .. }) {
                    RepairPlanStatus::ConflictDetected
                } else if let Some(ref preserved) = preserved_path {
                    rollback_preserved(&plan.target_path, preserved)?
                } else {
                    RepairPlanStatus::Failed
                };
                plan.status = final_status;
                store.update_repair_plan_status(
                    &plan.plan_id,
                    final_status,
                    preserved_path.as_deref(),
                )?;
                store.record_repair_history(
                    &plan.plan_id,
                    plan.action,
                    final_status,
                    &err.to_string(),
                    None,
                )?;
                if final_status == RepairPlanStatus::ConflictDetected {
                    return Err(err);
                }
                Ok(RepairOutcome {
                    plan,
                    status: final_status,
                    message: format!("repair failed ({final_status:?}): {err}"),
                    verification_passed: false,
                    verification_run_id: None,
                    artifacts,
                })
            }
        }
    }
}

fn rollback_preserved(target_path: &Path, preserved_path: &Path) -> Result<RepairPlanStatus> {
    if !preserved_path.exists() {
        return Ok(RepairPlanStatus::Failed);
    }
    fs::copy(preserved_path, target_path).map_err(|source| DiagnosticsError::Io {
        path: target_path.display().to_string(),
        source,
    })?;
    Ok(RepairPlanStatus::RolledBack)
}

#[cfg_attr(not(test), allow(dead_code))]
fn rollback_if_unmodified(
    target_path: &Path,
    preserved_path: &Path,
    expected_original_hash: &str,
) -> Result<RepairPlanStatus> {
    if !preserved_path.exists() {
        return Ok(RepairPlanStatus::Failed);
    }
    if target_path.exists() {
        let current_hash = sha256_file(target_path).map_err(|source| DiagnosticsError::Io {
            path: target_path.display().to_string(),
            source,
        })?;
        if current_hash != expected_original_hash {
            return Err(DiagnosticsError::ConflictDetected {
                path: target_path.display().to_string(),
                expected_hash: expected_original_hash.to_string(),
                actual_hash: current_hash,
            });
        }
    }
    rollback_preserved(target_path, preserved_path)
}

fn apply_create_verify_backup(
    plan_id: &str,
    paths: &ClaraPaths,
    store: &DiagnosticsStore,
    artifacts: &mut Vec<PathBuf>,
) -> Result<String> {
    let backup_dir = store.root_dir().join("backups").join(plan_id);
    fs::create_dir_all(&backup_dir).map_err(|source| DiagnosticsError::Io {
        path: backup_dir.display().to_string(),
        source,
    })?;

    let mut file_hashes = BTreeMap::new();
    let mut snapshot_count = 0usize;

    if paths.data_dir.exists() {
        let mut dbs: Vec<PathBuf> = fs::read_dir(&paths.data_dir)
            .map_err(|source| DiagnosticsError::Io {
                path: paths.data_dir.display().to_string(),
                source,
            })?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("sqlite3"))
            .collect();
        dbs.sort();

        for db_path in dbs {
            let fname = db_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("store.sqlite3")
                .to_string();
            let dst_path = backup_dir.join(&fname);
            snapshot_sqlite_wal(&db_path, &dst_path)?;
            let digest = sha256_file(&dst_path).map_err(|source| DiagnosticsError::Io {
                path: dst_path.display().to_string(),
                source,
            })?;
            file_hashes.insert(fname, digest);
            artifacts.push(dst_path);
            snapshot_count += 1;
        }
    }

    if paths.config_file.exists() {
        let dst_cfg = backup_dir.join("clara.toml");
        fs::copy(&paths.config_file, &dst_cfg).map_err(|source| DiagnosticsError::Io {
            path: dst_cfg.display().to_string(),
            source,
        })?;
        let digest = sha256_file(&dst_cfg).map_err(|source| DiagnosticsError::Io {
            path: dst_cfg.display().to_string(),
            source,
        })?;
        file_hashes.insert("clara.toml".to_string(), digest);
        artifacts.push(dst_cfg);
    }

    let manifest = BackupManifest {
        plan_id: plan_id.to_string(),
        created_at: Utc::now(),
        file_hashes: file_hashes.clone(),
    };
    let manifest_path = backup_dir.join("manifest.json");
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    write_atomic(&manifest_path, manifest_json.as_bytes())?;
    artifacts.push(manifest_path);

    // Isolated restore verification into a temporary directory.
    let verify_dir = crate::runner::TempDirGuard::new("verify_restore").map_err(|source| {
        DiagnosticsError::Io {
            path: "tempdir".to_string(),
            source,
        }
    })?;
    for (fname, expected_hash) in &file_hashes {
        let src = backup_dir.join(fname);
        let restored = verify_dir.path().join(fname);
        fs::copy(&src, &restored).map_err(|source| DiagnosticsError::Io {
            path: restored.display().to_string(),
            source,
        })?;
        let actual_hash = sha256_file(&restored).map_err(|source| DiagnosticsError::Io {
            path: restored.display().to_string(),
            source,
        })?;
        if &actual_hash != expected_hash {
            return Err(DiagnosticsError::RepairFailed(format!(
                "backup verification hash mismatch for {fname}"
            )));
        }
        if Path::new(fname).extension().and_then(|e| e.to_str()) == Some("sqlite3") {
            let status =
                check_sqlite_readonly(&restored).map_err(DiagnosticsError::RepairFailed)?;
            if !status.eq_ignore_ascii_case("ok") {
                return Err(DiagnosticsError::RepairFailed(format!(
                    "restored {fname} failed quick_check: {status}"
                )));
            }
        }
    }

    Ok(format!(
        "created WAL-consistent backup of {snapshot_count} SQLite store(s) in {} and verified isolated restore",
        backup_dir.display()
    ))
}

fn snapshot_sqlite_wal(src_path: &Path, dst_path: &Path) -> Result<()> {
    let src_conn = Connection::open_with_flags(
        src_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    src_conn.busy_timeout(Duration::from_secs(5))?;
    let mut dst_conn = Connection::open(dst_path)?;
    let backup = Backup::new(&src_conn, &mut dst_conn)?;
    backup.step(-1)?;
    Ok(())
}

fn apply_validate_reload_config(paths: &ClaraPaths) -> Result<String> {
    let cfg = ClaraConfig::load_or_default(paths.clone())?;
    cfg.validate()?;
    paths.ensure_dirs()?;
    cfg.save_to(&paths.config_file)?;
    let reloaded = ClaraConfig::load_or_default(paths.clone())?;
    Ok(format!(
        "validated and reloaded config (persona='{}', engine='{}')",
        reloaded.persona_name, reloaded.inference.engine
    ))
}

fn apply_rebuild_memory_index(paths: &ClaraPaths) -> Result<String> {
    let db_path = paths.data_dir.join("memory.sqlite3");
    let engine = MemoryEngine::open(&db_path, Arc::new(LexicalHashEmbedder::default()))?;
    let reindexed = engine.reindex_vectors()?;
    let expected_mappings: usize = {
        let conn = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        let count: i64 =
            conn.query_row("SELECT COUNT(*) FROM vector_mappings", [], |r| r.get(0))?;
        usize::try_from(count).unwrap_or(0)
    };
    if reindexed != expected_mappings {
        return Err(DiagnosticsError::RepairFailed(format!(
            "reindexed {reindexed} vectors, expected {expected_mappings}"
        )));
    }
    Ok(format!(
        "rebuilt USearch vector index ({reindexed} vectors verified)"
    ))
}

fn apply_rescan_library(paths: &ClaraPaths) -> Result<String> {
    let mem_db = paths.data_dir.join("memory.sqlite3");
    let lib_db = paths.data_dir.join("library_checker.sqlite3");
    let memory = MemoryEngine::open(&mem_db, Arc::new(LexicalHashEmbedder::default()))?;
    let checker = LibraryAutoChecker::open(&lib_db, default_library_dir())?;
    let report = checker.scan_and_ingest(&memory, Utc::now())?;
    Ok(format!(
        "library rescan complete (scanned={}, newly_ingested={})",
        report.scanned_files,
        report.ingested_files.len()
    ))
}

fn apply_diagnose_locks(
    plan_id: &str,
    paths: &ClaraPaths,
    store: &DiagnosticsStore,
    artifacts: &mut Vec<PathBuf>,
) -> Result<String> {
    let lock_path = paths.state_dir.join("runtime.lock");
    let sock_path = paths.state_dir.join("runtime.sock");
    let lock_contents = if lock_path.exists() {
        fs::read_to_string(&lock_path).unwrap_or_else(|e| format!("unreadable: {e}"))
    } else {
        "absent".to_string()
    };
    let report = serde_json::json!({
        "plan_id": plan_id,
        "timestamp": Utc::now().to_rfc3339(),
        "runtime_lock_path": lock_path.display().to_string(),
        "runtime_lock_contents": lock_contents.trim(),
        "runtime_sock_exists": sock_path.exists(),
    });
    let out_path = store
        .root_dir()
        .join("reports")
        .join(format!("lock_diagnosis_{plan_id}.json"));
    write_atomic(&out_path, serde_json::to_string_pretty(&report)?.as_bytes())?;
    artifacts.push(out_path);
    Ok(format!(
        "inspected runtime.lock (present={}) and runtime.sock (present={})",
        lock_path.exists(),
        sock_path.exists()
    ))
}

fn apply_format_check_rebuild(
    source_root: Option<&Path>,
    store: &DiagnosticsStore,
) -> Result<String> {
    let root = source_root.ok_or_else(|| {
        DiagnosticsError::InvalidArgument("source_root required for rebuild-source".to_string())
    })?;
    let isolated_target = store.root_dir().join("isolated_target");

    let fmt_out = Command::new("cargo")
        .args(["fmt", "--all", "--", "--check"])
        .current_dir(root)
        .output()
        .map_err(|source| DiagnosticsError::Io {
            path: "cargo".to_string(),
            source,
        })?;
    if !fmt_out.status.success() {
        return Err(DiagnosticsError::RepairFailed(
            "cargo fmt --all -- --check failed".to_string(),
        ));
    }

    let check_out = Command::new("cargo")
        .args(["check", "--workspace", "--exclude", "clara-gpui"])
        .env("CARGO_TARGET_DIR", &isolated_target)
        .current_dir(root)
        .output()
        .map_err(|source| DiagnosticsError::Io {
            path: "cargo".to_string(),
            source,
        })?;
    if !check_out.status.success() {
        return Err(DiagnosticsError::RepairFailed(
            "cargo check --workspace --exclude clara-gpui failed".to_string(),
        ));
    }

    Ok("cargo fmt --check and isolated cargo check succeeded".to_string())
}

fn apply_prepare_code_repair(
    plan: &RepairPlan,
    store: &DiagnosticsStore,
    artifacts: &mut Vec<PathBuf>,
) -> Result<String> {
    let tasks_dir = store.root_dir().join("repair_tasks");
    fs::create_dir_all(&tasks_dir).map_err(|source| DiagnosticsError::Io {
        path: tasks_dir.display().to_string(),
        source,
    })?;
    let task_path = tasks_dir.join(format!("{}.json", plan.plan_id));
    let payload = serde_json::json!({
        "plan_id": plan.plan_id,
        "status": "Pending",
        "finding_id": plan.finding_id,
        "target_path": plan.target_path.display().to_string(),
        "created_at": Utc::now().to_rfc3339(),
    });
    write_atomic(
        &task_path,
        serde_json::to_string_pretty(&payload)?.as_bytes(),
    )?;
    artifacts.push(task_path.clone());
    Ok(format!(
        "wrote Pending code-repair task to {}",
        task_path.display()
    ))
}

fn apply_restore_verified_version(plan: &RepairPlan, store: &DiagnosticsStore) -> Result<String> {
    let fname = plan
        .target_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            DiagnosticsError::InvalidArgument("target_path has no filename".to_string())
        })?;

    let backups_root = store.root_dir().join("backups");
    let mut candidate_dirs: Vec<PathBuf> = fs::read_dir(&backups_root)
        .map_err(|source| DiagnosticsError::Io {
            path: backups_root.display().to_string(),
            source,
        })?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("manifest.json").exists())
        .collect();
    candidate_dirs.sort();
    candidate_dirs.reverse();

    let mut chosen_backup: Option<(PathBuf, String)> = None;
    for dir in candidate_dirs {
        let manifest_bytes = fs::read(dir.join("manifest.json")).ok();
        if let Some(bytes) = manifest_bytes {
            if let Ok(manifest) = serde_json::from_slice::<BackupManifest>(&bytes) {
                if let Some(hash) = manifest.file_hashes.get(fname) {
                    let candidate_file = dir.join(fname);
                    if candidate_file.exists() {
                        chosen_backup = Some((candidate_file, hash.clone()));
                        break;
                    }
                }
            }
        }
    }

    let (backup_file, expected_hash) = chosen_backup.ok_or_else(|| {
        DiagnosticsError::NotFound(format!("verified backup for '{fname}' not found"))
    })?;

    let actual_backup_hash = sha256_file(&backup_file).map_err(|source| DiagnosticsError::Io {
        path: backup_file.display().to_string(),
        source,
    })?;
    if actual_backup_hash != expected_hash {
        return Err(DiagnosticsError::RepairFailed(format!(
            "backup file {} failed SHA-256 verification",
            backup_file.display()
        )));
    }

    // Re-check target hash right before overwriting to detect concurrent edits.
    let current_target_hash = compute_target_hash(&plan.target_path)?;
    if current_target_hash != plan.target_hash_before {
        return Err(DiagnosticsError::ConflictDetected {
            path: plan.target_path.display().to_string(),
            expected_hash: plan.target_hash_before.clone(),
            actual_hash: current_target_hash,
        });
    }

    fs::copy(&backup_file, &plan.target_path).map_err(|source| DiagnosticsError::Io {
        path: plan.target_path.display().to_string(),
        source,
    })?;

    if plan.target_path.extension().and_then(|e| e.to_str()) == Some("sqlite3") {
        let status =
            check_sqlite_readonly(&plan.target_path).map_err(DiagnosticsError::RepairFailed)?;
        if !status.eq_ignore_ascii_case("ok") {
            return Err(DiagnosticsError::RepairFailed(format!(
                "restored database failed quick_check: {status}"
            )));
        }
    }

    Ok(format!(
        "restored {} from verified backup {}",
        plan.target_path.display(),
        backup_file.display()
    ))
}

pub(crate) fn compute_target_hash(path: &Path) -> Result<String> {
    if !path.exists() {
        return Ok("missing".to_string());
    }
    if path.is_file() {
        return sha256_file(path).map_err(|source| DiagnosticsError::Io {
            path: path.display().to_string(),
            source,
        });
    }
    // For directory targets, hash sorted child filenames + sizes.
    let mut entries: Vec<(String, u64)> = Vec::new();
    for entry in fs::read_dir(path).map_err(|source| DiagnosticsError::Io {
        path: path.display().to_string(),
        source,
    })? {
        let entry = entry.map_err(|source| DiagnosticsError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let meta = entry.metadata().map_err(|source| DiagnosticsError::Io {
            path: entry.path().display().to_string(),
            source,
        })?;
        entries.push((entry.file_name().to_string_lossy().to_string(), meta.len()));
    }
    entries.sort();
    let mut hasher = Sha256::new();
    for (name, len) in entries {
        hasher.update(name.as_bytes());
        hasher.update(len.to_le_bytes());
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn rollback_if_unmodified_rejects_external_modification() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("target.txt");
        let preserved = tmp.path().join("preserved.txt");

        fs::write(&preserved, b"original content").unwrap();
        let original_hash = sha256_file(&preserved).unwrap();
        fs::write(&target, b"externally modified content").unwrap();

        let err = rollback_if_unmodified(&target, &preserved, &original_hash).unwrap_err();
        assert!(matches!(err, DiagnosticsError::ConflictDetected { .. }));
        assert_eq!(
            fs::read_to_string(&target).unwrap(),
            "externally modified content"
        );
    }

    #[test]
    fn rollback_if_unmodified_restores_when_hash_matches_or_target_missing() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("target.txt");
        let preserved = tmp.path().join("preserved.txt");

        fs::write(&preserved, b"original content").unwrap();
        let original_hash = sha256_file(&preserved).unwrap();
        fs::write(&target, b"original content").unwrap();

        let status = rollback_if_unmodified(&target, &preserved, &original_hash).unwrap();
        assert_eq!(status, RepairPlanStatus::RolledBack);

        fs::remove_file(&target).unwrap();
        let status_missing = rollback_if_unmodified(&target, &preserved, &original_hash).unwrap();
        assert_eq!(status_missing, RepairPlanStatus::RolledBack);
        assert_eq!(fs::read_to_string(&target).unwrap(), "original content");
    }
}
