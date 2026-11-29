//! Core diagnostic types, outcomes, profiles, and conservative aggregation.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Schema version for persisted [`DiagnosticRunRecord`] payloads.
pub const DIAGNOSTICS_SCHEMA_VERSION: u32 = 1;

/// Outcome of an individual diagnostic check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CheckOutcome {
    /// Check passed all assertions.
    Pass,
    /// Check failed one or more assertions.
    Fail,
    /// Check passed with non-fatal warnings.
    Warning,
    /// Check could not execute due to missing prerequisite or failed dependency.
    Blocked,
    /// Check was planned but not yet executed.
    NotRun,
    /// Check does not apply in the current environment.
    NotApplicable,
    /// Check execution was cancelled.
    Cancelled,
    /// Check exceeded its timeout budget.
    TimedOut,
    /// Check harness encountered an internal error.
    Error,
}

impl CheckOutcome {
    /// Machine-readable string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "Pass",
            Self::Fail => "Fail",
            Self::Warning => "Warning",
            Self::Blocked => "Blocked",
            Self::NotRun => "NotRun",
            Self::NotApplicable => "NotApplicable",
            Self::Cancelled => "Cancelled",
            Self::TimedOut => "TimedOut",
            Self::Error => "Error",
        }
    }
}

impl fmt::Display for CheckOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Conservative aggregate outcome for an entire diagnostic run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RunAggregate {
    /// All planned checks passed (or were `NotApplicable`).
    Passed,
    /// All planned checks passed, with at least one `Warning`.
    PassedWithWarnings,
    /// At least one check returned `Fail`, `Error`, or `TimedOut`.
    Failed,
    /// No failures, but at least one check was `Blocked`, `NotRun`, or missing.
    Incomplete,
    /// Run was cancelled before completion.
    Cancelled,
}

impl RunAggregate {
    /// Machine-readable string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "Passed",
            Self::PassedWithWarnings => "PassedWithWarnings",
            Self::Failed => "Failed",
            Self::Incomplete => "Incomplete",
            Self::Cancelled => "Cancelled",
        }
    }

    /// Exit code mapping for `clara-doctor`:
    /// `0` = `Passed` / `PassedWithWarnings`, `1` = `Failed`, `2` = `Incomplete`, `3` = `Cancelled`.
    #[must_use]
    pub const fn exit_code(self) -> i32 {
        match self {
            Self::Passed | Self::PassedWithWarnings => 0,
            Self::Failed => 1,
            Self::Incomplete => 2,
            Self::Cancelled => 3,
        }
    }
}

impl fmt::Display for RunAggregate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Diagnostic execution profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RunProfile {
    /// Fast sanity checks for installed systems (plus `BUILD-FMT` when source is present).
    QuickCheck,
    /// Offline checks and workspace unit/integration tests.
    OfflineTests,
    /// Comprehensive verification across all subsystems.
    FullTest,
    /// Performance and benchmark checks.
    Performance,
    /// Extended endurance/soak checks.
    Endurance,
    /// Explicit user-selected check IDs.
    Selected,
    /// Rerun only non-passing checks from a previous run.
    RerunFailures,
}

impl RunProfile {
    /// Machine-readable string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::QuickCheck => "QuickCheck",
            Self::OfflineTests => "OfflineTests",
            Self::FullTest => "FullTest",
            Self::Performance => "Performance",
            Self::Endurance => "Endurance",
            Self::Selected => "Selected",
            Self::RerunFailures => "RerunFailures",
        }
    }
}

impl fmt::Display for RunProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RunProfile {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "quick" | "quickcheck" | "quick_check" | "quick-check" => Ok(Self::QuickCheck),
            "offline" | "offlinetests" | "offline_tests" | "offline-tests" => {
                Ok(Self::OfflineTests)
            }
            "full" | "fulltest" | "full_test" | "full-test" => Ok(Self::FullTest),
            "perf" | "performance" => Ok(Self::Performance),
            "endurance" | "soak" => Ok(Self::Endurance),
            "selected" => Ok(Self::Selected),
            "rerun" | "rerunfailures" | "rerun_failures" | "rerun-failures" => {
                Ok(Self::RerunFailures)
            }
            other => Err(format!("unknown run profile '{other}'")),
        }
    }
}

/// Classification of the evidence backing a check result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EvidenceKind {
    /// Deterministic offline check or test.
    Deterministic,
    /// Simulated/fixture-based check.
    Simulated,
    /// Live runtime/model/hardware probe.
    Live,
    /// Manual verification step.
    Manual,
}

/// Subsystem prefix for diagnostic check IDs.
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SubsystemPrefix {
    /// Core config and paths (`clara-core`).
    CORE,
    /// Workspace build, formatting, clippy, and test suites.
    BUILD,
    /// Inference engine and adapter (`clara-inference`).
    INF,
    /// Scheduler and runtime ownership (`clara-runtime`).
    SCHED,
    /// Supervisor (`clara-supervisor`).
    SUP,
    /// Autonomy governor (`clara-governor`).
    GOV,
    /// Memory engine and `SQLite` stores (`clara-memory`).
    MEM,
    /// Document library auto-checker.
    LIB,
    /// Conversation engine (`clara-conversation`).
    CHAT,
    /// Cognitive loop (`clara-cognition`).
    COG,
    /// Bureau (`clara-bureau`).
    BUR,
    /// Unified Temporal Organizer (`clara-uto`).
    UTO,
    /// Curiosity engine (`clara-curiosity`).
    CUR,
    /// Projects (`clara-projects`).
    PROJ,
    /// Sandbox (`clara-sandbox`).
    SANDBOX,
    /// Observatory (`clara-observatory`).
    OBS,
    /// Autotuner (`clara-autotuner`).
    TUNE,
    /// Voice pipeline (`clara-voice`).
    VOICE,
    /// Graphical UI (`clara-gpui` / `clara-ui`).
    GUI,
    /// Maintenance and diagnostics self-checks.
    MAINT,
}

impl SubsystemPrefix {
    /// All 20 subsystem prefixes in canonical order.
    pub const ALL: [Self; 20] = [
        Self::CORE,
        Self::BUILD,
        Self::INF,
        Self::SCHED,
        Self::SUP,
        Self::GOV,
        Self::MEM,
        Self::LIB,
        Self::CHAT,
        Self::COG,
        Self::BUR,
        Self::UTO,
        Self::CUR,
        Self::PROJ,
        Self::SANDBOX,
        Self::OBS,
        Self::TUNE,
        Self::VOICE,
        Self::GUI,
        Self::MAINT,
    ];

    /// Machine-readable prefix string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CORE => "CORE",
            Self::BUILD => "BUILD",
            Self::INF => "INF",
            Self::SCHED => "SCHED",
            Self::SUP => "SUP",
            Self::GOV => "GOV",
            Self::MEM => "MEM",
            Self::LIB => "LIB",
            Self::CHAT => "CHAT",
            Self::COG => "COG",
            Self::BUR => "BUR",
            Self::UTO => "UTO",
            Self::CUR => "CUR",
            Self::PROJ => "PROJ",
            Self::SANDBOX => "SANDBOX",
            Self::OBS => "OBS",
            Self::TUNE => "TUNE",
            Self::VOICE => "VOICE",
            Self::GUI => "GUI",
            Self::MAINT => "MAINT",
        }
    }
}

impl fmt::Display for SubsystemPrefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Static definition of a diagnostic check in the registry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckDefinition {
    /// Unique check identifier (e.g. `CORE-CONFIG`).
    pub id: String,
    /// Owning subsystem prefix.
    pub subsystem: SubsystemPrefix,
    /// Human-readable description.
    pub description: String,
    /// Profiles in which this check is included.
    pub profiles: Vec<RunProfile>,
    /// Whether this check requires a Rust source checkout (`source_root`).
    pub requires_source: bool,
    /// Whether this check requires a live inference model/endpoint.
    pub requires_model: bool,
    /// Whether this check requires a graphical display server.
    pub requires_display: bool,
    /// Check IDs that must `Pass` before this check can run.
    pub depends_on: Vec<String>,
    /// Maximum execution time in seconds.
    pub timeout_secs: u64,
    /// Expected assertions verified by this check.
    pub expected_assertions: Vec<String>,
    /// Evidence kinds expected from this check.
    pub evidence_requirements: Vec<EvidenceKind>,
}

/// Recorded result for a single execution attempt of a check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckResult {
    /// Check identifier.
    pub check_id: String,
    /// 1-based attempt number.
    pub attempt: u32,
    /// Check outcome.
    pub outcome: CheckOutcome,
    /// Evidence classification.
    pub evidence_kind: EvidenceKind,
    /// Observed summary.
    pub observed: String,
    /// Expected summary.
    pub expected: String,
    /// Duration in milliseconds.
    pub duration_ms: u64,
    /// Optional structured reason code (e.g. `dependency_not_passed`).
    pub reason_code: Option<String>,
    /// Command arguments if an external process was invoked.
    pub command_args: Vec<String>,
    /// Process exit code if applicable.
    pub exit_code: Option<i32>,
    /// Bounded, redacted output snippet.
    pub redacted_output: String,
    /// SHA-256 hashes of produced/verified artifacts.
    pub artifact_hashes: BTreeMap<String, String>,
    /// Suggested next action if non-passing.
    pub next_action: Option<String>,
}

/// Complete persisted record of a diagnostic run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticRunRecord {
    /// Schema version (`DIAGNOSTICS_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Unique run identifier (`UUIDv7`).
    pub run_id: String,
    /// Optional parent run ID (for `RerunFailures`).
    pub parent_run_id: Option<String>,
    /// Optional parent repair plan ID (for post-repair verification runs).
    pub parent_repair_id: Option<String>,
    /// Profile used for this run.
    pub profile: RunProfile,
    /// Conservative aggregate outcome.
    pub aggregate: RunAggregate,
    /// UTC start timestamp.
    pub started_at: DateTime<Utc>,
    /// UTC end timestamp (`None` while running).
    pub ended_at: Option<DateTime<Utc>>,
    /// Total elapsed wall-clock milliseconds.
    pub elapsed_ms: u64,
    /// Frozen list of planned check IDs.
    pub planned_checks: Vec<String>,
    /// Recorded check results.
    pub results: Vec<CheckResult>,
    /// Optional source checkout root.
    pub source_root: Option<PathBuf>,
    /// Optional git revision of `source_root`.
    pub source_revision: Option<String>,
    /// SHA-256 hash of effective `clara.toml` (or `"default"`).
    pub config_hash: String,
    /// Summary of host OS/arch/CPUs.
    pub hardware_summary: String,
    /// Reason if the run was marked stale/interrupted.
    pub stale_reason: Option<String>,
}

/// Real-time progress events emitted during a diagnostic run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiagnosticProgressEvent {
    /// Run has begun with a frozen plan.
    RunStarted {
        /// Run identifier.
        run_id: String,
        /// Active profile.
        profile: RunProfile,
        /// Number of planned checks.
        planned_count: usize,
    },
    /// Individual check is starting.
    CheckStarted {
        /// Run identifier.
        run_id: String,
        /// Check identifier.
        check_id: String,
        /// 0-based index in the planned list.
        index: usize,
        /// Total planned checks.
        total: usize,
    },
    /// Individual check completed.
    CheckCompleted {
        /// Run identifier.
        run_id: String,
        /// Recorded result.
        result: CheckResult,
        /// 0-based index in the planned list.
        index: usize,
        /// Total planned checks.
        total: usize,
    },
    /// Streamed log line from a running check.
    LogLine {
        /// Run identifier.
        run_id: String,
        /// Optional check identifier.
        check_id: Option<String>,
        /// Redacted log line.
        line: String,
    },
    /// Run has finished.
    RunFinished {
        /// Run identifier.
        run_id: String,
        /// Final conservative aggregate.
        aggregate: RunAggregate,
        /// Total elapsed milliseconds.
        elapsed_ms: u64,
    },
}

/// Conservatively aggregate `planned` check IDs and `results` into a [`RunAggregate`].
///
/// Rules (in strict priority order):
/// 1. Any `Cancelled` -> `Cancelled`
/// 2. Any `Fail` | `Error` | `TimedOut` -> `Failed`
/// 3. Any `Blocked` | `NotRun`, or any planned check missing from `results` -> `Incomplete`
/// 4. Any `Warning` -> `PassedWithWarnings`
/// 5. Otherwise -> `Passed`
#[must_use]
pub fn compute_aggregate(planned: &[String], results: &[CheckResult]) -> RunAggregate {
    let mut latest: HashMap<&str, &CheckResult> = HashMap::new();
    for res in results {
        latest
            .entry(res.check_id.as_str())
            .and_modify(|existing| {
                if res.attempt >= existing.attempt {
                    *existing = res;
                }
            })
            .or_insert(res);
    }

    if latest
        .values()
        .any(|r| r.outcome == CheckOutcome::Cancelled)
    {
        return RunAggregate::Cancelled;
    }

    if latest.values().any(|r| {
        matches!(
            r.outcome,
            CheckOutcome::Fail | CheckOutcome::Error | CheckOutcome::TimedOut
        )
    }) {
        return RunAggregate::Failed;
    }

    let has_missing = planned.iter().any(|id| !latest.contains_key(id.as_str()));
    let has_incomplete_outcome = latest
        .values()
        .any(|r| matches!(r.outcome, CheckOutcome::Blocked | CheckOutcome::NotRun));

    if has_missing || has_incomplete_outcome {
        return RunAggregate::Incomplete;
    }

    if latest.values().any(|r| r.outcome == CheckOutcome::Warning) {
        return RunAggregate::PassedWithWarnings;
    }

    RunAggregate::Passed
}
