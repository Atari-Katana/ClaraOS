//! Diagnostic runner: executes planned checks with dependency blocking, timeouts,
//! cancellation, isolated fixtures, and strict `libtest` output parsing.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use rusqlite::{Connection, OpenFlags};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::process::Command;
use tokio::sync::{mpsc, watch};
use uuid::Uuid;

use clara_bureau::{AgentResult, BureauExecutor, BureauRuntime, StoredBureauTask};
use clara_conversation::SessionStore;
use clara_core::{
    config::PersonaConfig, decode_json, decode_utf8, encode_json, encode_utf8, guard_status,
    temporal::RecordId, ApprovedStatusSet, ClaraConfig, ClaraPaths, StatusGuardOutcome,
    StatusScope, MAX_STATUS_BYTES, TRUTH_RULES, UNVERIFIED_STATUS,
};
use clara_curiosity::{CuriosityEngine, CuriosityPolicy};
use clara_governor::{
    AutonomyGovernor, DeletionPlan, DeletionPlanItem, GovernorError, GovernorStore, RetentionPolicy,
};
use clara_memory::{default_library_dir, LexicalHashEmbedder, MemoryEngine};
use clara_observatory::ObservatoryStore;
use clara_projects::ProjectManager;
use clara_supervisor::{ResourceQuota, Supervisor, SupervisorStore};
use clara_uto::TemporalStore;

use crate::error::Result;
use crate::registry::select_checks;
use crate::store::{redact_sensitive, DiagnosticsStore};
use crate::types::{
    compute_aggregate, CheckDefinition, CheckOutcome, CheckResult, DiagnosticProgressEvent,
    DiagnosticRunRecord, EvidenceKind, RunProfile, DIAGNOSTICS_SCHEMA_VERSION,
};

const MAX_CAPTURED_OUTPUT_BYTES: usize = 64 * 1024;
const MAX_PIPE_READ_BYTES: usize = 4 * 1024 * 1024;

/// Parsed summary from `cargo test` / `libtest` output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LibtestSummary {
    /// Total tests passed across all test binaries.
    pub passed: usize,
    /// Total tests failed across all test binaries.
    pub failed: usize,
    /// Total tests ignored across all test binaries.
    pub ignored: usize,
    /// Number of `test result:` summary lines parsed.
    pub suites: usize,
}

/// Strictly parse `cargo test` / `libtest` output.
///
/// Rejects non-zero exit codes, unparsed output (no `test result:` line),
/// zero-test invocations (`passed == 0`), and any `failed > 0`.
pub fn parse_libtest_summary(
    output: &str,
    exit_code: Option<i32>,
) -> std::result::Result<LibtestSummary, String> {
    if exit_code != Some(0) {
        return Err(format!(
            "cargo test exited with non-zero status: {exit_code:?}"
        ));
    }

    let mut summary = LibtestSummary {
        passed: 0,
        failed: 0,
        ignored: 0,
        suites: 0,
    };

    for line in output.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("test result:") {
            summary.suites += 1;
            let passed = extract_count(rest, "passed")?;
            let failed = extract_count(rest, "failed")?;
            let ignored = extract_count(rest, "ignored").unwrap_or(0);
            summary.passed += passed;
            summary.failed += failed;
            summary.ignored += ignored;
        }
    }

    if summary.suites == 0 {
        return Err("unparsed libtest output: no 'test result:' summary line found".to_string());
    }
    if summary.failed > 0 {
        return Err(format!("{} test(s) failed", summary.failed));
    }
    if summary.passed == 0 {
        return Err("zero tests executed (0 passed)".to_string());
    }

    Ok(summary)
}

fn extract_count(line: &str, label: &str) -> std::result::Result<usize, String> {
    for part in line.split(';') {
        let tokens: Vec<&str> = part.split_whitespace().collect();
        for window in tokens.windows(2) {
            if window[1].trim_end_matches('.') == label {
                if let Ok(n) = window[0].parse::<usize>() {
                    return Ok(n);
                }
            }
        }
        // Handle "ok. 12 passed" where "ok." precedes "12 passed"
        if tokens.len() >= 3 && tokens[2].trim_end_matches('.') == label {
            if let Ok(n) = tokens[1].parse::<usize>() {
                return Ok(n);
            }
        }
    }
    Err(format!("missing '{label}' count in libtest line: {line}"))
}

/// Configuration for [`DiagnosticsRunner`].
#[derive(Debug, Clone)]
pub struct RunnerConfig {
    /// Target Clara installation paths.
    pub paths: ClaraPaths,
    /// Optional path to the Clara OS Rust workspace checkout.
    pub source_root: Option<PathBuf>,
    /// Cargo binary to invoke for source checks (defaults to `"cargo"`).
    pub cargo_bin: PathBuf,
    /// Optional isolated target directory for source builds/tests.
    pub cargo_target_dir: Option<PathBuf>,
    /// Whether live model/runtime checks are permitted.
    pub allow_live: bool,
    /// Whether graphical display checks are permitted.
    pub allow_display: bool,
    /// Optional parent run ID (for `RerunFailures`).
    pub parent_run_id: Option<String>,
    /// Optional parent repair plan ID (for post-repair verification runs).
    pub parent_repair_id: Option<String>,
}

impl RunnerConfig {
    /// Create a default [`RunnerConfig`] for `paths`.
    #[must_use]
    pub fn new(paths: ClaraPaths) -> Self {
        Self {
            paths,
            source_root: None,
            cargo_bin: PathBuf::from("cargo"),
            cargo_target_dir: None,
            allow_live: false,
            allow_display: false,
            parent_run_id: None,
            parent_repair_id: None,
        }
    }
}

/// Executes diagnostic runs and persists results to [`DiagnosticsStore`].
#[derive(Debug, Clone)]
pub struct DiagnosticsRunner {
    config: RunnerConfig,
}

impl DiagnosticsRunner {
    /// Construct a new [`DiagnosticsRunner`].
    #[must_use]
    pub const fn new(config: RunnerConfig) -> Self {
        Self { config }
    }

    /// Execute a diagnostic run for `profile` (and optional `selected_ids`).
    #[allow(clippy::too_many_lines)]
    pub async fn run(
        &self,
        profile: RunProfile,
        selected_ids: &[String],
        store: &DiagnosticsStore,
        mut cancel_rx: Option<watch::Receiver<bool>>,
        progress_tx: Option<mpsc::Sender<DiagnosticProgressEvent>>,
    ) -> Result<DiagnosticRunRecord> {
        let planned_defs = select_checks(profile, self.config.source_root.as_deref(), selected_ids);
        let planned_checks: Vec<String> = planned_defs.iter().map(|d| d.id.clone()).collect();
        let run_id = Uuid::now_v7().to_string();
        let started_at = Utc::now();
        let run_timer = Instant::now();

        let mut record = DiagnosticRunRecord {
            schema_version: DIAGNOSTICS_SCHEMA_VERSION,
            run_id: run_id.clone(),
            parent_run_id: self.config.parent_run_id.clone(),
            parent_repair_id: self.config.parent_repair_id.clone(),
            profile,
            aggregate: crate::types::RunAggregate::Incomplete,
            started_at,
            ended_at: None,
            elapsed_ms: 0,
            planned_checks: planned_checks.clone(),
            results: Vec::with_capacity(planned_defs.len()),
            source_root: self.config.source_root.clone(),
            source_revision: self.detect_source_revision().await,
            config_hash: hash_config_file(&self.config.paths.config_file),
            hardware_summary: hardware_summary(),
            stale_reason: None,
        };

        store.begin_run(&record)?;
        emit_progress(
            progress_tx.as_ref(),
            DiagnosticProgressEvent::RunStarted {
                run_id: run_id.clone(),
                profile,
                planned_count: planned_defs.len(),
            },
        )
        .await;

        let total = planned_defs.len();
        let mut outcomes: HashMap<String, CheckOutcome> = HashMap::new();
        let mut cancelled = false;

        for (index, def) in planned_defs.iter().enumerate() {
            if is_cancelled(cancel_rx.as_ref()) {
                cancelled = true;
            }

            emit_progress(
                progress_tx.as_ref(),
                DiagnosticProgressEvent::CheckStarted {
                    run_id: run_id.clone(),
                    check_id: def.id.clone(),
                    index,
                    total,
                },
            )
            .await;

            let result = if cancelled {
                cancelled_result(def, "run cancelled before check started")
            } else if let Some(failed_dep) = def
                .depends_on
                .iter()
                .find(|dep| outcomes.get(dep.as_str()) != Some(&CheckOutcome::Pass))
            {
                let dep_outcome = outcomes
                    .get(failed_dep.as_str())
                    .copied()
                    .unwrap_or(CheckOutcome::NotRun);
                CheckResult {
                    check_id: def.id.clone(),
                    attempt: 1,
                    outcome: CheckOutcome::Blocked,
                    evidence_kind: def
                        .evidence_requirements
                        .first()
                        .copied()
                        .unwrap_or(EvidenceKind::Deterministic),
                    observed: format!(
                        "blocked because dependency '{failed_dep}' had outcome {dep_outcome}"
                    ),
                    expected: def.expected_assertions.join("; "),
                    duration_ms: 0,
                    reason_code: Some("dependency_not_passed".to_string()),
                    command_args: Vec::new(),
                    exit_code: None,
                    redacted_output: String::new(),
                    artifact_hashes: BTreeMap::new(),
                    next_action: Some(format!("Resolve '{failed_dep}' and rerun")),
                }
            } else {
                let res = self
                    .execute_check(def, &run_id, cancel_rx.as_mut(), progress_tx.as_ref())
                    .await;
                if res.outcome == CheckOutcome::Cancelled {
                    cancelled = true;
                }
                res
            };

            outcomes.insert(def.id.clone(), result.outcome);
            store.record_check_result(&run_id, &result, index, total)?;
            emit_progress(
                progress_tx.as_ref(),
                DiagnosticProgressEvent::CheckCompleted {
                    run_id: run_id.clone(),
                    result: result.clone(),
                    index,
                    total,
                },
            )
            .await;
            record.results.push(result);
        }

        record.ended_at = Some(Utc::now());
        record.elapsed_ms = u64::try_from(run_timer.elapsed().as_millis()).unwrap_or(u64::MAX);
        record.aggregate = compute_aggregate(&record.planned_checks, &record.results);
        store.finish_run(&record)?;
        emit_progress(
            progress_tx.as_ref(),
            DiagnosticProgressEvent::RunFinished {
                run_id,
                aggregate: record.aggregate,
                elapsed_ms: record.elapsed_ms,
            },
        )
        .await;

        Ok(record)
    }

    async fn detect_source_revision(&self) -> Option<String> {
        let root = self.config.source_root.as_ref()?;
        if !root.exists() {
            return None;
        }
        let output = Command::new("git")
            .args(["rev-parse", "--short", "HEAD"])
            .current_dir(root)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .await
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let rev = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if rev.is_empty() {
            None
        } else {
            Some(rev)
        }
    }

    #[allow(clippy::too_many_lines)]
    async fn execute_check(
        &self,
        def: &CheckDefinition,
        run_id: &str,
        cancel_rx: Option<&mut watch::Receiver<bool>>,
        progress_tx: Option<&mpsc::Sender<DiagnosticProgressEvent>>,
    ) -> CheckResult {
        let timer = Instant::now();
        let expected = def.expected_assertions.join("; ");
        let default_evidence = def
            .evidence_requirements
            .first()
            .copied()
            .unwrap_or(EvidenceKind::Deterministic);

        match def.id.as_str() {
            "CORE-CONFIG" => self.check_core_config(def, expected, timer),
            "CORE-PATHS" => self.check_core_paths(def, expected, timer),
            "CORE-TRUTH-GUARD" => check_truth_guard(def, expected, timer),
            "MEM-STORES" => self.check_mem_stores(def, expected, timer),
            "MEM-CONTEXT-RETENTION" => {
                run_isolated_check(def, expected, timer, check_context_retention_isolated)
            }
            "SCHED-OWNER" => self.check_sched_owner(def, expected, timer),
            "LIB-STATUS" => self.check_lib_status(def, expected, timer),
            "MAINT-STORE" => self.check_maint_store(def, expected, timer),
            "INF-ADAPTER" => self.check_inf_adapter(def, expected, timer).await,
            "SUP-ISOLATED" => run_isolated_check(def, expected, timer, check_supervisor_isolated),
            "GOV-ISOLATED" => run_isolated_check(def, expected, timer, check_governor_isolated),
            "UTO-ISOLATED" => run_isolated_check(def, expected, timer, check_uto_isolated),
            "CUR-ISOLATED" => run_isolated_check(def, expected, timer, check_curiosity_isolated),
            "PROJ-ISOLATED" => run_isolated_check(def, expected, timer, check_projects_isolated),
            "SANDBOX-ISOLATED" => run_isolated_check(def, expected, timer, check_sandbox_isolated),
            "OBS-ISOLATED" => run_isolated_check(def, expected, timer, check_observatory_isolated),
            "TUNE-ISOLATED" => run_isolated_check(def, expected, timer, check_autotuner_isolated),
            "VOICE-STATUS" => check_voice_status(def, expected, timer),
            "BUILD-FMT" => {
                self.run_cargo_check(
                    def,
                    &["+nightly", "fmt", "--all", "--", "--check"],
                    false,
                    run_id,
                    cancel_rx,
                    progress_tx,
                )
                .await
            }
            "BUILD-CLIPPY-STABLE" => {
                self.run_cargo_check(
                    def,
                    &[
                        "clippy",
                        "--workspace",
                        "--exclude",
                        "clara-gpui",
                        "--all-targets",
                        "--locked",
                        "--offline",
                        "--",
                        "-D",
                        "warnings",
                    ],
                    false,
                    run_id,
                    cancel_rx,
                    progress_tx,
                )
                .await
            }
            "BUILD-TEST-STABLE" => {
                self.run_cargo_check(
                    def,
                    &[
                        "test",
                        "--workspace",
                        "--exclude",
                        "clara-gpui",
                        "--locked",
                        "--offline",
                    ],
                    true,
                    run_id,
                    cancel_rx,
                    progress_tx,
                )
                .await
            }
            "BUILD-CLIPPY-GPUI" => {
                self.run_cargo_check(
                    def,
                    &[
                        "+nightly",
                        "clippy",
                        "-p",
                        "clara-gpui",
                        "--all-targets",
                        "--locked",
                        "--offline",
                        "--",
                        "-D",
                        "warnings",
                    ],
                    false,
                    run_id,
                    cancel_rx,
                    progress_tx,
                )
                .await
            }
            "BUILD-TEST-GPUI" => {
                self.run_cargo_check(
                    def,
                    &[
                        "+nightly",
                        "test",
                        "-p",
                        "clara-gpui",
                        "--locked",
                        "--offline",
                    ],
                    true,
                    run_id,
                    cancel_rx,
                    progress_tx,
                )
                .await
            }
            "GUI-HEADLESS" => {
                self.run_cargo_check(
                    def,
                    &["+nightly", "test", "-p", "clara-gpui"],
                    true,
                    run_id,
                    cancel_rx,
                    progress_tx,
                )
                .await
            }
            "GUI-DISPLAY" => {
                let has_display = std::env::var_os("DISPLAY").is_some()
                    || std::env::var_os("WAYLAND_DISPLAY").is_some();
                if !self.config.allow_display || !has_display {
                    return CheckResult {
                        check_id: def.id.clone(),
                        attempt: 1,
                        outcome: CheckOutcome::Blocked,
                        evidence_kind: EvidenceKind::Live,
                        observed:
                            "graphical display session not enabled or DISPLAY/WAYLAND_DISPLAY unset"
                                .to_string(),
                        expected,
                        duration_ms: elapsed_ms(timer),
                        reason_code: Some("display_unavailable".to_string()),
                        command_args: Vec::new(),
                        exit_code: None,
                        redacted_output: String::new(),
                        artifact_hashes: BTreeMap::new(),
                        next_action: Some(
                            "Run inside a graphical session with display checks enabled"
                                .to_string(),
                        ),
                    };
                }
                self.run_cargo_check(
                    def,
                    &[
                        "+nightly",
                        "run",
                        "--release",
                        "--offline",
                        "-p",
                        "clara-gpui",
                        "--",
                        "--headless-check",
                    ],
                    false,
                    run_id,
                    cancel_rx,
                    progress_tx,
                )
                .await
            }
            "CHAT-BENCH-CONV" => CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::NotApplicable,
                evidence_kind: EvidenceKind::Deterministic,
                observed: "benchmark crate removed".to_string(),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: Some("removed".to_string()),
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: String::new(),
                artifact_hashes: BTreeMap::new(),
                next_action: None,
            },
            "INF-LIVE" | "BUR-LIVE" | "COG-LIVE" => {
                if !self.config.allow_live {
                    return CheckResult {
                        check_id: def.id.clone(),
                        attempt: 1,
                        outcome: CheckOutcome::Blocked,
                        evidence_kind: EvidenceKind::Live,
                        observed: "CLARA_TEST_MODEL not set or live checks disabled".to_string(),
                        expected,
                        duration_ms: elapsed_ms(timer),
                        reason_code: Some("live_checks_disabled".to_string()),
                        command_args: Vec::new(),
                        exit_code: None,
                        redacted_output: String::new(),
                        artifact_hashes: BTreeMap::new(),
                        next_action: Some(
                            "Set CLARA_TEST_MODEL to a local GGUF path to run live model tests"
                                .to_string(),
                        ),
                    };
                }
                let args: &[&str] = match def.id.as_str() {
                    "INF-LIVE" => &["test", "-p", "clara-inference", "--", "--ignored"],
                    "BUR-LIVE" => &[
                        "test",
                        "-p",
                        "clara-bureau",
                        "--test",
                        "bureau_live",
                        "--",
                        "--ignored",
                    ],
                    _ => &[
                        "test",
                        "-p",
                        "clara-cognition",
                        "--test",
                        "cognition_live",
                        "--",
                        "--ignored",
                    ],
                };
                self.run_cargo_check(def, args, false, run_id, cancel_rx, progress_tx)
                    .await
            }
            other => CheckResult {
                check_id: other.to_string(),
                attempt: 1,
                outcome: CheckOutcome::Error,
                evidence_kind: default_evidence,
                observed: format!("no executor registered for check '{other}'"),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: Some("unimplemented_check".to_string()),
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: String::new(),
                artifact_hashes: BTreeMap::new(),
                next_action: None,
            },
        }
    }

    fn check_core_config(
        &self,
        def: &CheckDefinition,
        expected: String,
        timer: Instant,
    ) -> CheckResult {
        match ClaraConfig::load_or_default(self.config.paths.clone()) {
            Ok(cfg) => {
                let mut hashes = BTreeMap::new();
                if self.config.paths.config_file.exists() {
                    hashes.insert(
                        self.config.paths.config_file.display().to_string(),
                        hash_config_file(&self.config.paths.config_file),
                    );
                }
                CheckResult {
                    check_id: def.id.clone(),
                    attempt: 1,
                    outcome: CheckOutcome::Pass,
                    evidence_kind: EvidenceKind::Deterministic,
                    observed: format!(
                        "loaded and validated config (persona='{}', engine='{}')",
                        cfg.persona_name, cfg.inference.engine
                    ),
                    expected,
                    duration_ms: elapsed_ms(timer),
                    reason_code: None,
                    command_args: Vec::new(),
                    exit_code: None,
                    redacted_output: String::new(),
                    artifact_hashes: hashes,
                    next_action: None,
                }
            }
            Err(err) => CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::Fail,
                evidence_kind: EvidenceKind::Deterministic,
                observed: format!("config validation failed: {err}"),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: Some("invalid_config".to_string()),
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: redact_sensitive(&err.to_string()),
                artifact_hashes: BTreeMap::new(),
                next_action: Some(
                    "Run `clara-doctor repair preview validate-config` to inspect/repair clara.toml"
                        .to_string(),
                ),
            },
        }
    }

    fn check_core_paths(
        &self,
        def: &CheckDefinition,
        expected: String,
        timer: Instant,
    ) -> CheckResult {
        match self.config.paths.ensure_dirs() {
            Ok(()) => CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::Pass,
                evidence_kind: EvidenceKind::Deterministic,
                observed: format!(
                    "verified config='{}', data='{}', state='{}', cache='{}'",
                    self.config.paths.config_dir.display(),
                    self.config.paths.data_dir.display(),
                    self.config.paths.state_dir.display(),
                    self.config.paths.cache_dir.display()
                ),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: None,
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: String::new(),
                artifact_hashes: BTreeMap::new(),
                next_action: None,
            },
            Err(err) => CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::Fail,
                evidence_kind: EvidenceKind::Deterministic,
                observed: format!("directory verification failed: {err}"),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: Some("paths_inaccessible".to_string()),
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: err.to_string(),
                artifact_hashes: BTreeMap::new(),
                next_action: Some(
                    "Check filesystem permissions for Clara XDG directories".to_string(),
                ),
            },
        }
    }

    fn check_mem_stores(
        &self,
        def: &CheckDefinition,
        expected: String,
        timer: Instant,
    ) -> CheckResult {
        let data_dir = &self.config.paths.data_dir;
        let mut checked = 0usize;
        let mut failures = Vec::new();
        let mut hashes = BTreeMap::new();

        if let Ok(entries) = fs::read_dir(data_dir) {
            let mut paths: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("sqlite3"))
                .collect();
            paths.sort();

            for db_path in paths {
                checked += 1;
                match check_sqlite_readonly(&db_path) {
                    Ok(status) => {
                        if status.eq_ignore_ascii_case("ok") {
                            if let Ok(h) = sha256_file(&db_path) {
                                hashes.insert(db_path.display().to_string(), h);
                            }
                        } else {
                            failures.push(format!("{}: {status}", db_path.display()));
                        }
                    }
                    Err(err) => failures.push(format!("{}: {err}", db_path.display())),
                }
            }
        }

        if !failures.is_empty() {
            return CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::Fail,
                evidence_kind: EvidenceKind::Deterministic,
                observed: format!("SQLite quick_check failed on {} store(s)", failures.len()),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: Some("sqlite_integrity_failed".to_string()),
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: failures.join("\n"),
                artifact_hashes: hashes,
                next_action: Some(
                    "Create a backup and restore from a verified snapshot".to_string(),
                ),
            };
        }

        CheckResult {
            check_id: def.id.clone(),
            attempt: 1,
            outcome: CheckOutcome::Pass,
            evidence_kind: EvidenceKind::Deterministic,
            observed: format!("checked {checked} SQLite store(s) in data_dir (all ok)"),
            expected,
            duration_ms: elapsed_ms(timer),
            reason_code: None,
            command_args: Vec::new(),
            exit_code: None,
            redacted_output: String::new(),
            artifact_hashes: hashes,
            next_action: None,
        }
    }

    fn check_sched_owner(
        &self,
        def: &CheckDefinition,
        expected: String,
        timer: Instant,
    ) -> CheckResult {
        let lock_path = self.config.paths.state_dir.join("runtime.lock");
        let sock_path = self.config.paths.state_dir.join("runtime.sock");

        let lock_info = if lock_path.exists() {
            match fs::read_to_string(&lock_path) {
                Ok(contents) => format!("lock present ({})", contents.trim().replace('\n', ", ")),
                Err(err) => format!("lock unreadable ({err})"),
            }
        } else {
            "no active runtime.lock".to_string()
        };
        let sock_info = if sock_path.exists() {
            "runtime.sock present"
        } else {
            "no runtime.sock"
        };

        CheckResult {
            check_id: def.id.clone(),
            attempt: 1,
            outcome: CheckOutcome::Pass,
            evidence_kind: EvidenceKind::Deterministic,
            observed: format!("{lock_info}; {sock_info}"),
            expected,
            duration_ms: elapsed_ms(timer),
            reason_code: None,
            command_args: Vec::new(),
            exit_code: None,
            redacted_output: String::new(),
            artifact_hashes: BTreeMap::new(),
            next_action: None,
        }
    }

    fn check_lib_status(
        &self,
        def: &CheckDefinition,
        expected: String,
        timer: Instant,
    ) -> CheckResult {
        let lib_db = self.config.paths.data_dir.join("library_checker.sqlite3");
        let lib_dir = default_library_dir();
        if lib_db.exists() {
            match check_sqlite_readonly(&lib_db) {
                Ok(status) if status.eq_ignore_ascii_case("ok") => CheckResult {
                    check_id: def.id.clone(),
                    attempt: 1,
                    outcome: CheckOutcome::Pass,
                    evidence_kind: EvidenceKind::Deterministic,
                    observed: format!(
                        "library_checker.sqlite3 ok; library_dir='{}' (exists={})",
                        lib_dir.display(),
                        lib_dir.exists()
                    ),
                    expected,
                    duration_ms: elapsed_ms(timer),
                    reason_code: None,
                    command_args: Vec::new(),
                    exit_code: None,
                    redacted_output: String::new(),
                    artifact_hashes: BTreeMap::new(),
                    next_action: None,
                },
                Ok(status) => CheckResult {
                    check_id: def.id.clone(),
                    attempt: 1,
                    outcome: CheckOutcome::Fail,
                    evidence_kind: EvidenceKind::Deterministic,
                    observed: format!("library_checker.sqlite3 integrity check returned: {status}"),
                    expected,
                    duration_ms: elapsed_ms(timer),
                    reason_code: Some("library_db_corrupt".to_string()),
                    command_args: Vec::new(),
                    exit_code: None,
                    redacted_output: status,
                    artifact_hashes: BTreeMap::new(),
                    next_action: Some("Restore library_checker.sqlite3 from backup".to_string()),
                },
                Err(err) => CheckResult {
                    check_id: def.id.clone(),
                    attempt: 1,
                    outcome: CheckOutcome::Fail,
                    evidence_kind: EvidenceKind::Deterministic,
                    observed: format!("failed to inspect library_checker.sqlite3: {err}"),
                    expected,
                    duration_ms: elapsed_ms(timer),
                    reason_code: Some("library_db_error".to_string()),
                    command_args: Vec::new(),
                    exit_code: None,
                    redacted_output: err,
                    artifact_hashes: BTreeMap::new(),
                    next_action: None,
                },
            }
        } else {
            CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::Pass,
                evidence_kind: EvidenceKind::Deterministic,
                observed: format!(
                    "library_checker.sqlite3 not yet initialized; library_dir='{}' (exists={})",
                    lib_dir.display(),
                    lib_dir.exists()
                ),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: None,
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: String::new(),
                artifact_hashes: BTreeMap::new(),
                next_action: None,
            }
        }
    }

    fn check_maint_store(
        &self,
        def: &CheckDefinition,
        expected: String,
        timer: Instant,
    ) -> CheckResult {
        let diag_db = self
            .config
            .paths
            .state_dir
            .join("diagnostics")
            .join("diagnostics.sqlite3");
        match check_sqlite_readonly(&diag_db) {
            Ok(status) if status.eq_ignore_ascii_case("ok") => CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::Pass,
                evidence_kind: EvidenceKind::Deterministic,
                observed: "diagnostics.sqlite3 passed PRAGMA quick_check".to_string(),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: None,
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: String::new(),
                artifact_hashes: BTreeMap::new(),
                next_action: None,
            },
            Ok(status) => CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::Fail,
                evidence_kind: EvidenceKind::Deterministic,
                observed: format!("diagnostics.sqlite3 quick_check failed: {status}"),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: Some("diagnostics_db_corrupt".to_string()),
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: status,
                artifact_hashes: BTreeMap::new(),
                next_action: None,
            },
            Err(err) => CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::Error,
                evidence_kind: EvidenceKind::Deterministic,
                observed: format!("failed to open diagnostics.sqlite3: {err}"),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: Some("diagnostics_db_error".to_string()),
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: err,
                artifact_hashes: BTreeMap::new(),
                next_action: None,
            },
        }
    }

    async fn check_inf_adapter(
        &self,
        def: &CheckDefinition,
        expected: String,
        timer: Instant,
    ) -> CheckResult {
        let endpoint = ClaraConfig::load_or_default(self.config.paths.clone())
            .ok()
            .and_then(|c| c.inference.endpoint)
            .unwrap_or_else(|| "http://127.0.0.1:8080".to_string());

        let Some(host_port) = parse_http_host_port(&endpoint) else {
            return CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::Blocked,
                evidence_kind: EvidenceKind::Live,
                observed: format!("unsupported inference endpoint '{endpoint}'"),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: Some("inference_endpoint_invalid".to_string()),
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: String::new(),
                artifact_hashes: BTreeMap::new(),
                next_action: Some(
                    "Configure a valid http://host:port inference.endpoint".to_string(),
                ),
            };
        };

        match probe_http_health(&host_port).await {
            Ok(status_line) => {
                let completion = probe_bounded_generation(&host_port).await;
                match completion {
                    Ok(gen_status) => CheckResult {
                        check_id: def.id.clone(),
                        attempt: 1,
                        outcome: CheckOutcome::Pass,
                        evidence_kind: EvidenceKind::Live,
                        observed: format!(
                            "{endpoint}/health -> {status_line}; bounded generation -> {gen_status}"
                        ),
                        expected,
                        duration_ms: elapsed_ms(timer),
                        reason_code: None,
                        command_args: Vec::new(),
                        exit_code: None,
                        redacted_output: String::new(),
                        artifact_hashes: BTreeMap::new(),
                        next_action: None,
                    },
                    Err(err) => CheckResult {
                        check_id: def.id.clone(),
                        attempt: 1,
                        outcome: CheckOutcome::Warning,
                        evidence_kind: EvidenceKind::Live,
                        observed: format!(
                            "{endpoint}/health -> {status_line}; bounded generation failed: {err}"
                        ),
                        expected,
                        duration_ms: elapsed_ms(timer),
                        reason_code: Some("inference_generation_warning".to_string()),
                        command_args: Vec::new(),
                        exit_code: None,
                        redacted_output: err,
                        artifact_hashes: BTreeMap::new(),
                        next_action: Some(
                            "Verify a model is loaded on the inference server".to_string(),
                        ),
                    },
                }
            }
            Err(err) => CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::Blocked,
                evidence_kind: EvidenceKind::Live,
                observed: format!("inference endpoint {endpoint} unreachable: {err}"),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: Some("inference_endpoint_unreachable".to_string()),
                command_args: Vec::new(),
                exit_code: None,
                redacted_output: String::new(),
                artifact_hashes: BTreeMap::new(),
                next_action: Some(
                    "Start llama-server / mini-vllm or verify inference.endpoint".to_string(),
                ),
            },
        }
    }

    #[allow(clippy::too_many_lines)]
    async fn run_cargo_check(
        &self,
        def: &CheckDefinition,
        args: &[&str],
        parse_libtest: bool,
        run_id: &str,
        cancel_rx: Option<&mut watch::Receiver<bool>>,
        progress_tx: Option<&mpsc::Sender<DiagnosticProgressEvent>>,
    ) -> CheckResult {
        let timer = Instant::now();
        let expected = def.expected_assertions.join("; ");
        let Some(source_root) = self.config.source_root.as_ref().filter(|p| p.exists()) else {
            return CheckResult {
                check_id: def.id.clone(),
                attempt: 1,
                outcome: CheckOutcome::Blocked,
                evidence_kind: EvidenceKind::Deterministic,
                observed: "source_root is unavailable".to_string(),
                expected,
                duration_ms: elapsed_ms(timer),
                reason_code: Some("source_unavailable".to_string()),
                command_args: args.iter().map(|s| (*s).to_string()).collect(),
                exit_code: None,
                redacted_output: String::new(),
                artifact_hashes: BTreeMap::new(),
                next_action: Some("Pass --source-root <path> to run source checks".to_string()),
            };
        };

        let mut cmd = Command::new(&self.config.cargo_bin);
        cmd.args(args)
            .current_dir(source_root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(target_dir) = &self.config.cargo_target_dir {
            cmd.env("CARGO_TARGET_DIR", target_dir);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                return CheckResult {
                    check_id: def.id.clone(),
                    attempt: 1,
                    outcome: CheckOutcome::Blocked,
                    evidence_kind: EvidenceKind::Deterministic,
                    observed: format!(
                        "failed to spawn '{}': {err}",
                        self.config.cargo_bin.display()
                    ),
                    expected,
                    duration_ms: elapsed_ms(timer),
                    reason_code: Some("cargo_unavailable".to_string()),
                    command_args: args.iter().map(|s| (*s).to_string()).collect(),
                    exit_code: None,
                    redacted_output: String::new(),
                    artifact_hashes: BTreeMap::new(),
                    next_action: Some("Ensure cargo is installed and in PATH".to_string()),
                };
            }
        };

        let timeout = Duration::from_secs(def.timeout_secs.max(1));
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let stdout_task =
            tokio::spawn(async move { read_capped_pipe(stdout_pipe, MAX_PIPE_READ_BYTES).await });
        let stderr_task =
            tokio::spawn(async move { read_capped_pipe(stderr_pipe, MAX_PIPE_READ_BYTES).await });

        let outcome = {
            enum WaitOutcome {
                Exited(std::io::Result<std::process::ExitStatus>),
                TimedOut,
                Cancelled,
            }

            let wait_fut = child.wait();
            tokio::pin!(wait_fut);
            let sleep = tokio::time::sleep(timeout);
            tokio::pin!(sleep);
            let res = if let Some(rx) = cancel_rx {
                let mut cancel_closed = false;
                loop {
                    tokio::select! {
                        res = &mut wait_fut => break WaitOutcome::Exited(res),
                        () = &mut sleep => break WaitOutcome::TimedOut,
                        res = rx.changed(), if !cancel_closed => {
                            if res.is_err() {
                                cancel_closed = true;
                            }
                            if *rx.borrow() {
                                break WaitOutcome::Cancelled;
                            }
                        }
                    }
                }
            } else {
                tokio::select! {
                    res = &mut wait_fut => WaitOutcome::Exited(res),
                    () = &mut sleep => WaitOutcome::TimedOut,
                }
            };
            match res {
                WaitOutcome::Exited(r) => Ok(r),
                WaitOutcome::TimedOut => Err(true),
                WaitOutcome::Cancelled => Err(false),
            }
        };

        match outcome {
            Err(true) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                stdout_task.abort();
                stderr_task.abort();
                CheckResult {
                    check_id: def.id.clone(),
                    attempt: 1,
                    outcome: CheckOutcome::TimedOut,
                    evidence_kind: EvidenceKind::Deterministic,
                    observed: format!("check timed out after {}s", def.timeout_secs),
                    expected,
                    duration_ms: elapsed_ms(timer),
                    reason_code: Some("timeout".to_string()),
                    command_args: args.iter().map(|s| (*s).to_string()).collect(),
                    exit_code: None,
                    redacted_output: String::new(),
                    artifact_hashes: BTreeMap::new(),
                    next_action: Some("Investigate slow or hung test/build step".to_string()),
                }
            }
            Err(false) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                stdout_task.abort();
                stderr_task.abort();
                cancelled_result(def, "child process terminated due to cancellation")
            }
            Ok(Err(err)) => {
                stdout_task.abort();
                stderr_task.abort();
                CheckResult {
                    check_id: def.id.clone(),
                    attempt: 1,
                    outcome: CheckOutcome::Error,
                    evidence_kind: EvidenceKind::Deterministic,
                    observed: format!("failed waiting on cargo process: {err}"),
                    expected,
                    duration_ms: elapsed_ms(timer),
                    reason_code: Some("process_wait_error".to_string()),
                    command_args: args.iter().map(|s| (*s).to_string()).collect(),
                    exit_code: None,
                    redacted_output: String::new(),
                    artifact_hashes: BTreeMap::new(),
                    next_action: None,
                }
            }
            Ok(Ok(status)) => {
                let out_bytes = stdout_task.await.unwrap_or_default();
                let err_bytes = stderr_task.await.unwrap_or_default();
                let mut combined = String::from_utf8_lossy(&out_bytes).to_string();
                if !err_bytes.is_empty() {
                    if !combined.is_empty() {
                        combined.push('\n');
                    }
                    combined.push_str(&String::from_utf8_lossy(&err_bytes));
                }
                let redacted = redact_sensitive(&truncate_output(&combined));
                if let Some(last_line) = redacted.lines().last() {
                    emit_progress(
                        progress_tx,
                        DiagnosticProgressEvent::LogLine {
                            run_id: run_id.to_string(),
                            check_id: Some(def.id.clone()),
                            line: last_line.to_string(),
                        },
                    )
                    .await;
                }

                let exit_code = status.code();
                if parse_libtest {
                    match parse_libtest_summary(&combined, exit_code) {
                        Ok(summary) => CheckResult {
                            check_id: def.id.clone(),
                            attempt: 1,
                            outcome: CheckOutcome::Pass,
                            evidence_kind: EvidenceKind::Deterministic,
                            observed: format!(
                                "{} passed, {} failed, {} ignored across {} suite(s)",
                                summary.passed, summary.failed, summary.ignored, summary.suites
                            ),
                            expected,
                            duration_ms: elapsed_ms(timer),
                            reason_code: None,
                            command_args: args.iter().map(|s| (*s).to_string()).collect(),
                            exit_code,
                            redacted_output: redacted,
                            artifact_hashes: BTreeMap::new(),
                            next_action: None,
                        },
                        Err(err) => CheckResult {
                            check_id: def.id.clone(),
                            attempt: 1,
                            outcome: CheckOutcome::Fail,
                            evidence_kind: EvidenceKind::Deterministic,
                            observed: err,
                            expected,
                            duration_ms: elapsed_ms(timer),
                            reason_code: Some("libtest_verification_failed".to_string()),
                            command_args: args.iter().map(|s| (*s).to_string()).collect(),
                            exit_code,
                            redacted_output: redacted,
                            artifact_hashes: BTreeMap::new(),
                            next_action: Some("Inspect failing test output and rerun".to_string()),
                        },
                    }
                } else if status.success() {
                    CheckResult {
                        check_id: def.id.clone(),
                        attempt: 1,
                        outcome: CheckOutcome::Pass,
                        evidence_kind: EvidenceKind::Deterministic,
                        observed: format!(
                            "cargo {} succeeded",
                            args.first().copied().unwrap_or("")
                        ),
                        expected,
                        duration_ms: elapsed_ms(timer),
                        reason_code: None,
                        command_args: args.iter().map(|s| (*s).to_string()).collect(),
                        exit_code,
                        redacted_output: redacted,
                        artifact_hashes: BTreeMap::new(),
                        next_action: None,
                    }
                } else {
                    CheckResult {
                        check_id: def.id.clone(),
                        attempt: 1,
                        outcome: CheckOutcome::Fail,
                        evidence_kind: EvidenceKind::Deterministic,
                        observed: format!(
                            "cargo {} exited with code {exit_code:?}",
                            args.first().copied().unwrap_or("")
                        ),
                        expected,
                        duration_ms: elapsed_ms(timer),
                        reason_code: Some("cargo_nonzero_exit".to_string()),
                        command_args: args.iter().map(|s| (*s).to_string()).collect(),
                        exit_code,
                        redacted_output: redacted,
                        artifact_hashes: BTreeMap::new(),
                        next_action: Some("Fix reported compiler/lint/fmt errors".to_string()),
                    }
                }
            }
        }
    }
}

pub(crate) struct TempDirGuard(PathBuf);

impl TempDirGuard {
    pub(crate) fn new(prefix: &str) -> std::io::Result<Self> {
        let dir = std::env::temp_dir().join(format!("clara_diag_{prefix}_{}", Uuid::now_v7()));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_isolated_check(
    def: &CheckDefinition,
    expected: String,
    timer: Instant,
    f: fn(&Path) -> std::result::Result<String, String>,
) -> CheckResult {
    let Ok(tmp) = TempDirGuard::new("isolated") else {
        return CheckResult {
            check_id: def.id.clone(),
            attempt: 1,
            outcome: CheckOutcome::Error,
            evidence_kind: EvidenceKind::Deterministic,
            observed: "failed to create isolated TempDir".to_string(),
            expected,
            duration_ms: elapsed_ms(timer),
            reason_code: Some("tempdir_error".to_string()),
            command_args: Vec::new(),
            exit_code: None,
            redacted_output: String::new(),
            artifact_hashes: BTreeMap::new(),
            next_action: None,
        };
    };

    match f(tmp.path()) {
        Ok(observed) => CheckResult {
            check_id: def.id.clone(),
            attempt: 1,
            outcome: CheckOutcome::Pass,
            evidence_kind: EvidenceKind::Deterministic,
            observed,
            expected,
            duration_ms: elapsed_ms(timer),
            reason_code: None,
            command_args: Vec::new(),
            exit_code: None,
            redacted_output: String::new(),
            artifact_hashes: BTreeMap::new(),
            next_action: None,
        },
        Err(err) => CheckResult {
            check_id: def.id.clone(),
            attempt: 1,
            outcome: CheckOutcome::Fail,
            evidence_kind: EvidenceKind::Deterministic,
            observed: err,
            expected,
            duration_ms: elapsed_ms(timer),
            reason_code: Some("isolated_check_failed".to_string()),
            command_args: Vec::new(),
            exit_code: None,
            redacted_output: String::new(),
            artifact_hashes: BTreeMap::new(),
            next_action: None,
        },
    }
}

fn check_supervisor_isolated(dir: &Path) -> std::result::Result<String, String> {
    let store = Arc::new(
        SupervisorStore::open(&dir.join("supervisor.sqlite3")).map_err(|e| e.to_string())?,
    );
    let (_sup, _rec) =
        Supervisor::start(store, ResourceQuota::default()).map_err(|e| e.to_string())?;
    Ok("Supervisor started cleanly in isolated TempDir".to_string())
}

fn check_governor_isolated(dir: &Path) -> std::result::Result<String, String> {
    let store =
        Arc::new(GovernorStore::open(&dir.join("governor.sqlite3")).map_err(|e| e.to_string())?);
    let _gov = AutonomyGovernor::new(store);
    Ok("AutonomyGovernor initialized cleanly in isolated TempDir".to_string())
}

fn check_context_retention_isolated(dir: &Path) -> std::result::Result<String, String> {
    let encoded_bytes = verify_codec_roundtrip()?;
    let governor_db = dir.join("governor.sqlite3");
    verify_default_retention_zero_deletion(&governor_db)?;
    let (sess_ver, mem_ver) = verify_sqlite_full_sync_and_schema(dir, &governor_db)?;

    Ok(format!(
        "codec round-trip ok (encoded={encoded_bytes}B), RetentionPolicy::default() zero-deletion enforced, SQLite synchronous=FULL & schema_version (sessions=v{sess_ver}, memory=v{mem_ver}) verified"
    ))
}

fn verify_codec_roundtrip() -> std::result::Result<usize, String> {
    let rec_id = RecordId::new();
    let sample = "clara context persistence & retention diagnostic payload — UTF-8 ✓";
    let (encoded_utf8, enc_metrics) =
        encode_utf8(sample, rec_id, 1).map_err(|e| format!("encode_utf8 failed: {e}"))?;
    let (decoded_utf8, utf8_hdr, _) = decode_utf8(&encoded_utf8, Some(rec_id), Some(1))
        .map_err(|e| format!("decode_utf8 failed: {e}"))?;
    if decoded_utf8 != sample || utf8_hdr.record_id != rec_id || utf8_hdr.seq != 1 {
        return Err("UTF-8 codec round-trip mismatch".to_string());
    }

    let json_val = serde_json::json!({"ok": true, "seq": 2});
    let (encoded_json, _) =
        encode_json(&json_val, rec_id, 2).map_err(|e| format!("encode_json failed: {e}"))?;
    let (decoded_json, json_hdr, _): (serde_json::Value, _, _) =
        decode_json(&encoded_json, Some(rec_id), Some(2))
            .map_err(|e| format!("decode_json failed: {e}"))?;
    if decoded_json != json_val || json_hdr.record_id != rec_id || json_hdr.seq != 2 {
        return Err("JSON codec round-trip mismatch".to_string());
    }

    Ok(enc_metrics.encoded_bytes)
}

fn verify_default_retention_zero_deletion(governor_db: &Path) -> std::result::Result<(), String> {
    let default_policy = RetentionPolicy::default();
    default_policy
        .validate()
        .map_err(|e| format!("default RetentionPolicy failed validation: {e}"))?;
    if default_policy.enabled
        || default_policy.max_records_per_sweep != 0
        || default_policy.max_uncompressed_bytes_per_sweep != 0
        || default_policy.max_fraction_bps_per_sweep != 0
        || default_policy.max_uncompressed_bytes_per_24h != 0
        || default_policy.allow_pinned
    {
        return Err("RetentionPolicy::default() violated zero-deletion invariant".to_string());
    }

    let gov_store = GovernorStore::open(governor_db).map_err(|e| e.to_string())?;
    let persisted_policy = gov_store.retention_policy().map_err(|e| e.to_string())?;
    if persisted_policy != default_policy {
        return Err("fresh GovernorStore retention_policy does not match default".to_string());
    }
    let test_plan = DeletionPlan {
        plan_id: "diag-zero-delete-check".to_string(),
        policy_version: default_policy.policy_version,
        eligible_snapshot_count: 1,
        items: vec![DeletionPlanItem {
            record_id: "rec-1".to_string(),
            store_kind: "memory".to_string(),
            revision: 1,
            uncompressed_bytes: 64,
            content_sha256: "0".repeat(64),
            pinned: false,
            age_secs: 999_999,
            dependencies: Vec::new(),
        }],
        excluded_ids: Vec::new(),
        total_uncompressed_bytes: 64,
        explicit_forget: false,
        reason: "diagnostic zero-deletion invariant check".to_string(),
        created_at: Utc::now(),
    };
    match gov_store.authorize_retention_plan(&test_plan, Utc::now()) {
        Err(GovernorError::RetentionDenied(_)) => Ok(()),
        other => Err(format!(
            "expected RetentionDenied under default policy, got {other:?}"
        )),
    }
}

fn verify_sqlite_full_sync_and_schema(
    dir: &Path,
    governor_db: &Path,
) -> std::result::Result<(u32, u32), String> {
    let sessions_db = dir.join("sessions.sqlite3");
    let sessions = SessionStore::open(&sessions_db).map_err(|e| e.to_string())?;
    let sess_ver = sessions.schema_version().map_err(|e| e.to_string())?;
    if sess_ver < 2 {
        return Err(format!(
            "sessions.sqlite3 schema_version expected >= 2, got {sess_ver}"
        ));
    }

    let memory_db = dir.join("memory.sqlite3");
    let memory = MemoryEngine::open(&memory_db, Arc::new(LexicalHashEmbedder::default()))
        .map_err(|e| e.to_string())?;
    if !memory.integrity_check().map_err(|e| e.to_string())? {
        return Err("memory.sqlite3 integrity_check failed".to_string());
    }

    let mut mem_ver = 0u32;
    for (name, db_path) in [
        ("sessions.sqlite3", sessions_db.as_path()),
        ("memory.sqlite3", memory_db.as_path()),
        ("governor.sqlite3", governor_db),
    ] {
        let conn = Connection::open_with_flags(db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
            .map_err(|e| format!("failed to open {name} read-only: {e}"))?;
        let sync_mode: i64 = conn
            .query_row("PRAGMA synchronous", [], |r| r.get(0))
            .map_err(|e| format!("failed to query PRAGMA synchronous on {name}: {e}"))?;
        if sync_mode != 2 {
            return Err(format!(
                "{name} PRAGMA synchronous expected 2 (FULL), got {sync_mode}"
            ));
        }
        if name == "memory.sqlite3" {
            mem_ver = conn
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .map_err(|e| format!("failed to query PRAGMA user_version on {name}: {e}"))?;
            if mem_ver < 2 {
                return Err(format!(
                    "memory.sqlite3 PRAGMA user_version expected >= 2, got {mem_ver}"
                ));
            }
        }
    }

    Ok((sess_ver, mem_ver))
}

fn check_uto_isolated(dir: &Path) -> std::result::Result<String, String> {
    let db = dir.join("uto.sqlite3");
    let _store = TemporalStore::open(&db).map_err(|e| e.to_string())?;
    let integrity = check_sqlite_readonly(&db)?;
    Ok(format!(
        "TemporalStore initialized (quick_check={integrity})"
    ))
}

fn check_curiosity_isolated(_dir: &Path) -> std::result::Result<String, String> {
    let mem = Arc::new(
        MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default()))
            .map_err(|e| e.to_string())?,
    );
    let _cur = CuriosityEngine::open_in_memory(mem, CuriosityPolicy::default())
        .map_err(|e| e.to_string())?;
    Ok("CuriosityEngine initialized in memory".to_string())
}

struct NoopBureauExecutor;

impl BureauExecutor for NoopBureauExecutor {
    fn execute_task<'a>(
        &'a self,
        _task: &'a StoredBureauTask,
        _tool_context: String,
        _cancel_rx: watch::Receiver<bool>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = clara_bureau::Result<AgentResult>> + Send + 'a>,
    > {
        Box::pin(async {
            Err(clara_bureau::BureauError::PolicyViolation(
                "diagnostic noop executor".to_string(),
            ))
        })
    }

    fn verify_result<'a>(
        &'a self,
        _task: &'a StoredBureauTask,
        _result: &'a AgentResult,
        _cancel_rx: watch::Receiver<bool>,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = clara_bureau::Result<(bool, Option<String>)>>
                + Send
                + 'a,
        >,
    > {
        Box::pin(async { Ok((true, None)) })
    }
}

fn check_projects_isolated(dir: &Path) -> std::result::Result<String, String> {
    let temporal =
        Arc::new(TemporalStore::open(&dir.join("uto.sqlite3")).map_err(|e| e.to_string())?);
    let mem = Arc::new(
        MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default()))
            .map_err(|e| e.to_string())?,
    );
    let bureau_store = Arc::new(
        clara_bureau::BureauStore::open(&dir.join("bureau.sqlite3")).map_err(|e| e.to_string())?,
    );
    let executor = Arc::new(NoopBureauExecutor);
    let bureau = Arc::new(BureauRuntime::new(bureau_store, mem, executor));
    let _pm = ProjectManager::open(
        &dir.join("projects.sqlite3"),
        dir.join("artifacts"),
        temporal,
        bureau,
    )
    .map_err(|e| e.to_string())?;
    Ok("ProjectManager initialized cleanly in isolated TempDir".to_string())
}

fn check_sandbox_isolated(dir: &Path) -> std::result::Result<String, String> {
    let canonical = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    let policy = clara_sandbox::SandboxPolicy::strict(canonical);
    if policy
        .resolve_workspace_path(Path::new("../outside_escape"))
        .is_ok()
    {
        return Err("path traversal check failed: escape was permitted".to_string());
    }
    Ok("Sandbox boundary path invariant verified".to_string())
}

fn check_observatory_isolated(dir: &Path) -> std::result::Result<String, String> {
    let db = dir.join("observatory.sqlite3");
    let _obs = ObservatoryStore::open(&db).map_err(|e| e.to_string())?;
    let integrity = check_sqlite_readonly(&db)?;
    Ok(format!(
        "ObservatoryStore initialized (quick_check={integrity})"
    ))
}

#[allow(clippy::unnecessary_wraps)]
fn check_autotuner_isolated(_dir: &Path) -> std::result::Result<String, String> {
    let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let defaults = ClaraConfig::default();
    Ok(format!(
        "Host telemetry probe ok (cpus={cpus}, max_ram_mib={})",
        defaults.limits.max_ram_mib
    ))
}

fn check_voice_status(def: &CheckDefinition, expected: String, timer: Instant) -> CheckResult {
    let has_audio = Path::new("/dev/snd").exists();
    let outcome = if has_audio {
        CheckOutcome::Pass
    } else {
        CheckOutcome::NotApplicable
    };
    CheckResult {
        check_id: def.id.clone(),
        attempt: 1,
        outcome,
        evidence_kind: EvidenceKind::Deterministic,
        observed: if has_audio {
            "/dev/snd audio devices present".to_string()
        } else {
            "no /dev/snd audio device detected (headless environment)".to_string()
        },
        expected,
        duration_ms: elapsed_ms(timer),
        reason_code: if has_audio {
            None
        } else {
            Some("no_audio_hardware".to_string())
        },
        command_args: Vec::new(),
        exit_code: None,
        redacted_output: String::new(),
        artifact_hashes: BTreeMap::new(),
        next_action: None,
    }
}

fn verify_truth_guard() -> std::result::Result<(), String> {
    let persona = PersonaConfig::default();
    let truth_rules = TRUTH_RULES.trim();

    let chat_prompt = persona.assemble_chat_system_prompt("Clara");
    let chat_count = chat_prompt.matches(truth_rules).count();
    if chat_count != 1 {
        return Err(format!(
            "TRUTH_RULES appeared {chat_count} times in chat system prompt (expected 1)"
        ));
    }

    let cog_prompt = persona.assemble_cognitive_system_prompt("Clara", "OUTPUT JSON");
    let cog_count = cog_prompt.matches(truth_rules).count();
    if cog_count != 1 {
        return Err(format!(
            "TRUTH_RULES appeared {cog_count} times in cognitive system prompt (expected 1)"
        ));
    }

    let canonical = "File written to /workspace/out.txt (12 bytes).";
    let mutated = "File written to /workspace/out.txt (13 bytes).";
    let unknown = "Unknown operational status.";
    let oversized = "x".repeat(MAX_STATUS_BYTES + 1);

    let mut allowed = HashSet::new();
    allowed.insert(canonical.to_string());

    if guard_status(canonical, &allowed) != canonical {
        return Err("guard_status rejected exact canonical match".to_string());
    }
    if guard_status("", &allowed) != UNVERIFIED_STATUS {
        return Err("guard_status did not reject empty candidate".to_string());
    }
    if guard_status(mutated, &allowed) != UNVERIFIED_STATUS {
        return Err("guard_status did not reject mutated candidate".to_string());
    }
    if guard_status(&oversized, &allowed) != UNVERIFIED_STATUS {
        return Err("guard_status did not reject oversized (4097-byte) candidate".to_string());
    }
    if guard_status(unknown, &allowed) != UNVERIFIED_STATUS {
        return Err("guard_status did not reject unknown candidate".to_string());
    }

    let scope = StatusScope {
        session_id: Some("diag-session".to_string()),
        request_id: "req-1".to_string(),
        operation: "file:write".to_string(),
        target: "/workspace/out.txt".to_string(),
        attempt: 1,
    };
    let mut scoped_set = ApprovedStatusSet::new(scope.clone());
    scoped_set.insert_canonical(canonical).map_err(|err| {
        format!("failed to insert canonical status into ApprovedStatusSet: {err}")
    })?;

    let ok_decision = scoped_set.guard_scoped(canonical, &scope, None);
    if !ok_decision.allowed
        || ok_decision.outcome != StatusGuardOutcome::Allowed
        || ok_decision.text != canonical
    {
        return Err(format!(
            "ApprovedStatusSet::guard_scoped rejected matching scope: {:?}",
            ok_decision.outcome
        ));
    }

    let cross_request_scope = StatusScope {
        request_id: "req-2".to_string(),
        ..scope.clone()
    };
    let cross_request_decision = scoped_set.guard_scoped(canonical, &cross_request_scope, None);
    if cross_request_decision.allowed
        || cross_request_decision.outcome != StatusGuardOutcome::BlockedScopeMismatch
        || cross_request_decision.text != UNVERIFIED_STATUS
    {
        return Err(format!(
            "ApprovedStatusSet::guard_scoped did not reject cross-request reuse: {:?}",
            cross_request_decision.outcome
        ));
    }

    let cross_attempt_scope = StatusScope {
        attempt: 2,
        ..scope
    };
    let cross_attempt_decision = scoped_set.guard_scoped(canonical, &cross_attempt_scope, None);
    if cross_attempt_decision.allowed
        || cross_attempt_decision.outcome != StatusGuardOutcome::BlockedScopeMismatch
        || cross_attempt_decision.text != UNVERIFIED_STATUS
    {
        return Err(format!(
            "ApprovedStatusSet::guard_scoped did not reject cross-attempt reuse: {:?}",
            cross_attempt_decision.outcome
        ));
    }

    Ok(())
}

fn check_truth_guard(def: &CheckDefinition, expected: String, timer: Instant) -> CheckResult {
    match verify_truth_guard() {
        Ok(()) => CheckResult {
            check_id: def.id.clone(),
            attempt: 1,
            outcome: CheckOutcome::Pass,
            evidence_kind: EvidenceKind::Deterministic,
            observed: "TRUTH_RULES prompt injection (1x chat/cognitive, prompt-level mitigation only), guard_status exact/bounds checks, and ApprovedStatusSet::guard_scoped scope isolation passed; free-form chat prose is not post-filtered".to_string(),
            expected,
            duration_ms: elapsed_ms(timer),
            reason_code: None,
            command_args: Vec::new(),
            exit_code: None,
            redacted_output: String::new(),
            artifact_hashes: BTreeMap::new(),
            next_action: None,
        },
        Err(err) => CheckResult {
            check_id: def.id.clone(),
            attempt: 1,
            outcome: CheckOutcome::Fail,
            evidence_kind: EvidenceKind::Deterministic,
            observed: err.clone(),
            expected,
            duration_ms: elapsed_ms(timer),
            reason_code: Some("truth_guard_invariant_failed".to_string()),
            command_args: Vec::new(),
            exit_code: None,
            redacted_output: err,
            artifact_hashes: BTreeMap::new(),
            next_action: Some(
                "Inspect clara_core::truth_guard and PersonaConfig prompt assembly".to_string(),
            ),
        },
    }
}

pub(crate) fn check_sqlite_readonly(path: &Path) -> std::result::Result<String, String> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(|e| e.to_string())?;
    conn.busy_timeout(Duration::from_secs(5))
        .map_err(|e| e.to_string())?;
    let res: String = conn
        .query_row("PRAGMA quick_check;", [], |r| r.get(0))
        .map_err(|e| e.to_string())?;
    Ok(res)
}

pub(crate) fn sha256_file(path: &Path) -> std::io::Result<String> {
    let bytes = fs::read(path)?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(format!("{:x}", hasher.finalize()))
}

fn hash_config_file(path: &Path) -> String {
    sha256_file(path).unwrap_or_else(|_| "default".to_string())
}

fn hardware_summary() -> String {
    let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    format!(
        "os={}, arch={}, cpus={cpus}",
        std::env::consts::OS,
        std::env::consts::ARCH
    )
}

fn elapsed_ms(timer: Instant) -> u64 {
    u64::try_from(timer.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn is_cancelled(cancel_rx: Option<&watch::Receiver<bool>>) -> bool {
    cancel_rx.is_some_and(|rx| *rx.borrow())
}

fn cancelled_result(def: &CheckDefinition, reason: &str) -> CheckResult {
    CheckResult {
        check_id: def.id.clone(),
        attempt: 1,
        outcome: CheckOutcome::Cancelled,
        evidence_kind: def
            .evidence_requirements
            .first()
            .copied()
            .unwrap_or(EvidenceKind::Deterministic),
        observed: reason.to_string(),
        expected: def.expected_assertions.join("; "),
        duration_ms: 0,
        reason_code: Some("cancelled".to_string()),
        command_args: Vec::new(),
        exit_code: None,
        redacted_output: String::new(),
        artifact_hashes: BTreeMap::new(),
        next_action: None,
    }
}

fn truncate_output(s: &str) -> String {
    if s.len() <= MAX_CAPTURED_OUTPUT_BYTES {
        return s.to_string();
    }
    let mut boundary = s.len() - MAX_CAPTURED_OUTPUT_BYTES;
    while boundary < s.len() && !s.is_char_boundary(boundary) {
        boundary += 1;
    }
    format!("...[truncated]...\n{}", &s[boundary..])
}

async fn emit_progress(
    tx: Option<&mpsc::Sender<DiagnosticProgressEvent>>,
    event: DiagnosticProgressEvent,
) {
    if let Some(sender) = tx {
        let _ = sender.send(event).await;
    }
}

fn parse_http_host_port(endpoint: &str) -> Option<String> {
    let rest = endpoint
        .strip_prefix("http://")
        .or_else(|| endpoint.strip_prefix("https://"))?;
    let host_port = rest.split('/').next()?.trim();
    if host_port.is_empty() {
        return None;
    }
    if host_port.contains(':') {
        Some(host_port.to_string())
    } else {
        Some(format!("{host_port}:80"))
    }
}

async fn probe_http_health(host_port: &str) -> std::result::Result<String, String> {
    let mut stream = tokio::time::timeout(Duration::from_secs(2), TcpStream::connect(host_port))
        .await
        .map_err(|_| "connect timed out".to_string())?
        .map_err(|e| e.to_string())?;
    let req = format!("GET /health HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; 1024];
    let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf))
        .await
        .map_err(|_| "read timed out".to_string())?
        .map_err(|e| e.to_string())?;
    let resp = String::from_utf8_lossy(&buf[..n]);
    let status = resp.lines().next().unwrap_or("empty response").to_string();
    if status.contains("200") {
        Ok(status)
    } else {
        Err(status)
    }
}

async fn probe_bounded_generation(host_port: &str) -> std::result::Result<String, String> {
    let mut stream = tokio::time::timeout(Duration::from_secs(3), TcpStream::connect(host_port))
        .await
        .map_err(|_| "connect timed out".to_string())?
        .map_err(|e| e.to_string())?;
    let body = r#"{"messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":4}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; 2048];
    let n = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf))
        .await
        .map_err(|_| "generation timed out".to_string())?
        .map_err(|e| e.to_string())?;
    let resp = String::from_utf8_lossy(&buf[..n]);
    let status = resp.lines().next().unwrap_or("empty response").to_string();
    if status.contains("200") {
        Ok(status)
    } else {
        Err(status)
    }
}

async fn read_capped_pipe<R: AsyncReadExt + Unpin>(pipe: Option<R>, max_bytes: usize) -> Vec<u8> {
    let Some(mut reader) = pipe else {
        return Vec::new();
    };
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if buf.len() < max_bytes {
                    let remaining = max_bytes - buf.len();
                    buf.extend_from_slice(&chunk[..n.min(remaining)]);
                }
                // Drain remaining output beyond max_bytes so the child process does not block.
            }
        }
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn read_capped_pipe_truncates_at_max_bytes() {
        let data = vec![b'a'; 1024];
        let mut cursor = std::io::Cursor::new(data);
        let captured = read_capped_pipe(Some(&mut cursor), 256).await;
        assert_eq!(captured.len(), 256);
        assert!(captured.iter().all(|&b| b == b'a'));
        assert_eq!(cursor.position(), 1024);
    }
}
