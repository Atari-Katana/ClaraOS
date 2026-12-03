//! Diagnostic check registry and profile-based check selection.

use std::collections::HashSet;
use std::path::Path;

use crate::types::{CheckDefinition, EvidenceKind, RunProfile, SubsystemPrefix};

/// Helper to construct a [`CheckDefinition`] concisely.
#[allow(clippy::too_many_arguments)]
fn def(
    id: &str,
    subsystem: SubsystemPrefix,
    description: &str,
    profiles: &[RunProfile],
    requires_source: bool,
    requires_model: bool,
    requires_display: bool,
    depends_on: &[&str],
    timeout_secs: u64,
    expected_assertions: &[&str],
    evidence_requirements: &[EvidenceKind],
) -> CheckDefinition {
    CheckDefinition {
        id: id.to_string(),
        subsystem,
        description: description.to_string(),
        profiles: profiles.to_vec(),
        requires_source,
        requires_model,
        requires_display,
        depends_on: depends_on.iter().map(|s| (*s).to_string()).collect(),
        timeout_secs,
        expected_assertions: expected_assertions
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        evidence_requirements: evidence_requirements.to_vec(),
    }
}

/// Complete coverage manifest across all 20 Clara OS subsystem prefixes.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn coverage_manifest() -> Vec<CheckDefinition> {
    vec![
        // 1. CORE
        def(
            "CORE-CONFIG",
            SubsystemPrefix::CORE,
            "Load and validate ClaraConfig from clara.toml (rejects malformed TOML or invalid invariants)",
            &[
                RunProfile::QuickCheck,
                RunProfile::OfflineTests,
                RunProfile::FullTest,
            ],
            false,
            false,
            false,
            &[],
            10,
            &["Config parses cleanly and passes ClaraConfig::validate()"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "CORE-PATHS",
            SubsystemPrefix::CORE,
            "Verify ClaraPaths directories exist or can be created and are writable",
            &[
                RunProfile::QuickCheck,
                RunProfile::OfflineTests,
                RunProfile::FullTest,
            ],
            false,
            false,
            false,
            &["CORE-CONFIG"],
            10,
            &["config_dir, data_dir, state_dir, and cache_dir are accessible"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "CORE-TRUTH-GUARD",
            SubsystemPrefix::CORE,
            "Verify TRUTH_RULES prompt-rule injection (prompt-level mitigation only) and structured status-guard exact-match, length, and scope isolation; free-form chat prose is not post-filtered",
            &[
                RunProfile::QuickCheck,
                RunProfile::OfflineTests,
                RunProfile::FullTest,
            ],
            false,
            false,
            false,
            &[],
            10,
            &[
                "TRUTH_RULES appears once in chat and cognitive prompts as prompt-level mitigation; guard_status and guard_scoped enforce exact-match, length, and scope bounds on structured status channels; free-form chat prose is not post-filtered",
            ],
            &[EvidenceKind::Deterministic],
        ),
        // 2. MEM
        def(
            "MEM-STORES",
            SubsystemPrefix::MEM,
            "Run read-only SQLite integrity/quick_check across existing data_dir stores",
            &[
                RunProfile::QuickCheck,
                RunProfile::OfflineTests,
                RunProfile::FullTest,
            ],
            false,
            false,
            false,
            &["CORE-PATHS"],
            30,
            &["All existing SQLite databases pass PRAGMA quick_check"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "MEM-CONTEXT-RETENTION",
            SubsystemPrefix::MEM,
            "Validate persistent context codec round-trip, RetentionPolicy::default() zero-deletion invariant, and SQLite synchronous=FULL & schema version",
            &[
                RunProfile::QuickCheck,
                RunProfile::OfflineTests,
                RunProfile::FullTest,
            ],
            false,
            false,
            false,
            &[],
            15,
            &["Codec round-trip, RetentionPolicy::default() zero-deletion invariant, and SQLite synchronous=FULL + schema version pass"],
            &[EvidenceKind::Deterministic],
        ),
        // 3. SCHED
        def(
            "SCHED-OWNER",
            SubsystemPrefix::SCHED,
            "Non-destructively inspect runtime.lock and runtime.sock ownership state",
            &[
                RunProfile::QuickCheck,
                RunProfile::OfflineTests,
                RunProfile::FullTest,
            ],
            false,
            false,
            false,
            &["CORE-PATHS"],
            10,
            &["Namespace lock metadata and socket state are readable without mutation"],
            &[EvidenceKind::Deterministic],
        ),
        // 4. LIB
        def(
            "LIB-STATUS",
            SubsystemPrefix::LIB,
            "Inspect LibraryAutoChecker database and watched library directory",
            &[
                RunProfile::QuickCheck,
                RunProfile::OfflineTests,
                RunProfile::FullTest,
            ],
            false,
            false,
            false,
            &["CORE-PATHS"],
            15,
            &["Library store is intact (if present) and library directory status is reported"],
            &[EvidenceKind::Deterministic],
        ),
        // 5. MAINT
        def(
            "MAINT-STORE",
            SubsystemPrefix::MAINT,
            "Verify diagnostics store integrity and schema readiness",
            &[
                RunProfile::QuickCheck,
                RunProfile::OfflineTests,
                RunProfile::FullTest,
            ],
            false,
            false,
            false,
            &["CORE-PATHS"],
            10,
            &["diagnostics.sqlite3 passes integrity check and schema tables exist"],
            &[EvidenceKind::Deterministic],
        ),
        // 6. INF (installed probe)
        def(
            "INF-ADAPTER",
            SubsystemPrefix::INF,
            "Probe configured inference endpoint /health and bounded generation",
            &[RunProfile::QuickCheck, RunProfile::FullTest],
            false,
            true,
            false,
            &["CORE-CONFIG"],
            20,
            &["Inference endpoint /health responds 200 OK and bounded completion succeeds"],
            &[EvidenceKind::Live],
        ),
        // 7-15. Isolated subsystem checks (no live state mutation)
        def(
            "SUP-ISOLATED",
            SubsystemPrefix::SUP,
            "Exercise Supervisor store and policy invariants in an isolated fixture",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            false,
            false,
            false,
            &[],
            15,
            &["Supervisor store opens and records state cleanly in isolated TempDir"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "GOV-ISOLATED",
            SubsystemPrefix::GOV,
            "Exercise Autonomy Governor policy evaluation in an isolated fixture",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            false,
            false,
            false,
            &[],
            15,
            &["Governor store opens and enforces resource limits in isolated TempDir"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "UTO-ISOLATED",
            SubsystemPrefix::UTO,
            "Exercise TemporalStore (clara-uto) in an isolated fixture",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            false,
            false,
            false,
            &[],
            15,
            &["TemporalStore opens and passes integrity check in isolated TempDir"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "CUR-ISOLATED",
            SubsystemPrefix::CUR,
            "Exercise CuriosityEngine policy and store in an isolated fixture",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            false,
            false,
            false,
            &[],
            15,
            &["CuriosityEngine initializes with in-memory MemoryEngine"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "PROJ-ISOLATED",
            SubsystemPrefix::PROJ,
            "Exercise ProjectManager store in an isolated fixture",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            false,
            false,
            false,
            &[],
            15,
            &["ProjectManager opens and lists projects in isolated TempDir"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "SANDBOX-ISOLATED",
            SubsystemPrefix::SANDBOX,
            "Verify sandbox workspace boundary enforcement invariants",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            false,
            false,
            false,
            &[],
            15,
            &["Sandbox policy rejects path traversal outside workspace"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "OBS-ISOLATED",
            SubsystemPrefix::OBS,
            "Exercise ObservatoryStore telemetry persistence in an isolated fixture",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            false,
            false,
            false,
            &[],
            15,
            &["ObservatoryStore opens and records events in isolated TempDir"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "TUNE-ISOLATED",
            SubsystemPrefix::TUNE,
            "Verify autotuner hardware/configuration snapshot availability",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            false,
            false,
            false,
            &[],
            15,
            &["Autotuner host telemetry probe completes without error"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "VOICE-STATUS",
            SubsystemPrefix::VOICE,
            "Check voice subsystem readiness and audio device/feature status",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            false,
            false,
            false,
            &[],
            15,
            &["Voice subsystem status reported (NotApplicable if headless/no audio hardware)"],
            &[EvidenceKind::Deterministic],
        ),
        // Source-gated checks
        def(
            "BUILD-FMT",
            SubsystemPrefix::BUILD,
            "Run `cargo fmt --all -- --check` in source_root",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            true,
            false,
            false,
            &[],
            120,
            &["Workspace formatting matches rustfmt rules (exit code 0)"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "BUILD-CLIPPY-STABLE",
            SubsystemPrefix::BUILD,
            "Run `cargo clippy --workspace --exclude clara-gpui --all-targets -- -D warnings`",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            true,
            false,
            false,
            &["BUILD-FMT"],
            300,
            &["Stable workspace compiles with zero clippy warnings"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "BUILD-TEST-STABLE",
            SubsystemPrefix::BUILD,
            "Run `cargo test --workspace --exclude clara-gpui` with strict libtest parsing",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            true,
            false,
            false,
            &["BUILD-CLIPPY-STABLE"],
            600,
            &["All stable workspace tests pass and passed > 0"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "BUILD-CLIPPY-GPUI",
            SubsystemPrefix::BUILD,
            "Run `cargo clippy -p clara-gpui --all-targets -- -D warnings`",
            &[RunProfile::FullTest],
            true,
            false,
            false,
            &["BUILD-FMT"],
            300,
            &["clara-gpui compiles with zero clippy warnings"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "BUILD-TEST-GPUI",
            SubsystemPrefix::BUILD,
            "Run `cargo test -p clara-gpui` with strict libtest parsing",
            &[RunProfile::FullTest],
            true,
            false,
            false,
            &["BUILD-CLIPPY-GPUI"],
            300,
            &["clara-gpui tests pass and passed > 0"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "CHAT-BENCH-CONV",
            SubsystemPrefix::CHAT,
            "Run deterministic conversation runtime benchmark suite",
            &[RunProfile::Performance, RunProfile::FullTest],
            true,
            false,
            false,
            &[],
            300,
            &["Conversation benchmark completes all 8 checks with failure_rate=0"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "INF-LIVE",
            SubsystemPrefix::INF,
            "Run live inference integration verification",
            &[RunProfile::FullTest, RunProfile::Endurance],
            true,
            true,
            false,
            &["INF-ADAPTER"],
            300,
            &["Live inference test suite passes"],
            &[EvidenceKind::Live],
        ),
        def(
            "BUR-LIVE",
            SubsystemPrefix::BUR,
            "Run bureau live integration tests",
            &[RunProfile::FullTest],
            true,
            true,
            false,
            &["INF-ADAPTER"],
            300,
            &["Bureau live tests pass"],
            &[EvidenceKind::Live],
        ),
        def(
            "COG-LIVE",
            SubsystemPrefix::COG,
            "Run cognition cycle live integration tests",
            &[RunProfile::FullTest],
            true,
            true,
            false,
            &["INF-ADAPTER"],
            300,
            &["Cognition live tests pass"],
            &[EvidenceKind::Live],
        ),
        def(
            "GUI-HEADLESS",
            SubsystemPrefix::GUI,
            "Run headless UI/state tests in clara-gpui",
            &[RunProfile::OfflineTests, RunProfile::FullTest],
            true,
            false,
            false,
            &[],
            180,
            &["Headless UI tests pass and passed > 0"],
            &[EvidenceKind::Deterministic],
        ),
        def(
            "GUI-DISPLAY",
            SubsystemPrefix::GUI,
            "Verify graphical display session readiness for clara-gpui",
            &[RunProfile::FullTest],
            true,
            false,
            true,
            &["BUILD-TEST-GPUI"],
            60,
            &["Display server (DISPLAY/WAYLAND_DISPLAY) is available and GPUI smoke test passes"],
            &[EvidenceKind::Live],
        ),
    ]
}

/// Freeze the planned list of [`CheckDefinition`]s for a run before execution starts.
///
/// Note: source-gated checks remain in the plan when selected by profile so that
/// missing `source_root` or `cargo` surfaces cleanly as [`crate::types::CheckOutcome::Blocked`]
/// in the denominator rather than being silently omitted.
#[must_use]
pub fn select_checks(
    profile: RunProfile,
    source_root: Option<&Path>,
    selected_ids: &[String],
) -> Vec<CheckDefinition> {
    let manifest = coverage_manifest();

    match profile {
        RunProfile::Selected | RunProfile::RerunFailures => {
            let wanted: HashSet<&str> = selected_ids.iter().map(String::as_str).collect();
            manifest
                .into_iter()
                .filter(|d| wanted.contains(d.id.as_str()))
                .collect()
        }
        RunProfile::QuickCheck => {
            let has_source = source_root.is_some_and(Path::exists);
            manifest
                .into_iter()
                .filter(|d| {
                    d.profiles.contains(&RunProfile::QuickCheck)
                        || (has_source && d.id == "BUILD-FMT")
                })
                .collect()
        }
        _ => manifest
            .into_iter()
            .filter(|d| d.profiles.contains(&profile))
            .collect(),
    }
}
