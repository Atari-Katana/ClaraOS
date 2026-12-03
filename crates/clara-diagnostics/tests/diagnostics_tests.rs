//! Unit and integration tests for `clara-diagnostics`.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::process::Command;

use chrono::Utc;
use rusqlite::{params, Connection};
use tempfile::TempDir;

use clara_core::{ClaraConfig, ClaraPaths};
use clara_diagnostics::{
    compute_aggregate, coverage_manifest, parse_libtest_summary, redact_sensitive, select_checks,
    CheckOutcome, CheckResult, DiagnosticRunRecord, DiagnosticsRunner, DiagnosticsStore,
    EvidenceKind, ExportFormat, RepairActionKind, RepairEngine, RepairPlanStatus, RunAggregate,
    RunProfile, RunnerConfig, SubsystemPrefix, DIAGNOSTICS_SCHEMA_VERSION,
};

fn make_paths(base: &std::path::Path) -> ClaraPaths {
    let mut env = BTreeMap::new();
    env.insert(
        "CLARA_CONFIG_HOME".to_string(),
        base.join("cfg").display().to_string(),
    );
    env.insert(
        "CLARA_DATA_HOME".to_string(),
        base.join("data").display().to_string(),
    );
    env.insert(
        "CLARA_STATE_HOME".to_string(),
        base.join("state").display().to_string(),
    );
    env.insert(
        "CLARA_CACHE_HOME".to_string(),
        base.join("cache").display().to_string(),
    );
    let paths = ClaraPaths::resolve_with_env(&env).unwrap();
    paths.ensure_dirs().unwrap();
    paths
}

fn dummy_result(id: &str, outcome: CheckOutcome) -> CheckResult {
    CheckResult {
        check_id: id.to_string(),
        attempt: 1,
        outcome,
        evidence_kind: EvidenceKind::Deterministic,
        observed: format!("{outcome}"),
        expected: "Pass".to_string(),
        duration_ms: 1,
        reason_code: None,
        command_args: Vec::new(),
        exit_code: None,
        redacted_output: String::new(),
        artifact_hashes: BTreeMap::new(),
        next_action: None,
    }
}

#[test]
fn coverage_manifest_covers_all_20_subsystems() {
    let manifest = coverage_manifest();
    let seen: HashSet<SubsystemPrefix> = manifest.iter().map(|d| d.subsystem).collect();
    for prefix in SubsystemPrefix::ALL {
        assert!(
            seen.contains(&prefix),
            "missing subsystem prefix {prefix} in coverage_manifest()"
        );
    }
}

#[test]
fn conservative_aggregate_covers_all_9_outcomes() {
    let planned = vec!["A".to_string(), "B".to_string()];

    // Pass + NotApplicable -> Passed
    assert_eq!(
        compute_aggregate(
            &planned,
            &[
                dummy_result("A", CheckOutcome::Pass),
                dummy_result("B", CheckOutcome::NotApplicable),
            ]
        ),
        RunAggregate::Passed
    );

    // Warning -> PassedWithWarnings
    assert_eq!(
        compute_aggregate(
            &planned,
            &[
                dummy_result("A", CheckOutcome::Pass),
                dummy_result("B", CheckOutcome::Warning),
            ]
        ),
        RunAggregate::PassedWithWarnings
    );

    // Blocked / NotRun / missing -> Incomplete
    assert_eq!(
        compute_aggregate(
            &planned,
            &[
                dummy_result("A", CheckOutcome::Pass),
                dummy_result("B", CheckOutcome::Blocked),
            ]
        ),
        RunAggregate::Incomplete
    );
    assert_eq!(
        compute_aggregate(
            &planned,
            &[
                dummy_result("A", CheckOutcome::Pass),
                dummy_result("B", CheckOutcome::NotRun),
            ]
        ),
        RunAggregate::Incomplete
    );
    assert_eq!(
        compute_aggregate(&planned, &[dummy_result("A", CheckOutcome::Pass)]),
        RunAggregate::Incomplete
    );

    // Fail / Error / TimedOut -> Failed (even if another is Blocked)
    for outcome in [
        CheckOutcome::Fail,
        CheckOutcome::Error,
        CheckOutcome::TimedOut,
    ] {
        assert_eq!(
            compute_aggregate(
                &planned,
                &[
                    dummy_result("A", outcome),
                    dummy_result("B", CheckOutcome::Blocked),
                ]
            ),
            RunAggregate::Failed
        );
    }

    // Cancelled -> Cancelled (highest precedence)
    assert_eq!(
        compute_aggregate(
            &planned,
            &[
                dummy_result("A", CheckOutcome::Fail),
                dummy_result("B", CheckOutcome::Cancelled),
            ]
        ),
        RunAggregate::Cancelled
    );
}

#[test]
fn libtest_parser_rejects_zero_tests_unparsed_and_nonzero_exit() {
    assert!(parse_libtest_summary("compiling foo...\n", Some(0)).is_err());
    assert!(parse_libtest_summary(
        "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        Some(0)
    )
    .is_err());
    assert!(parse_libtest_summary(
        "test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        Some(101)
    )
    .is_err());
    let ok = parse_libtest_summary(
        "test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out\n\
         test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        Some(0),
    )
    .unwrap();
    assert_eq!(ok.passed, 7);
    assert_eq!(ok.ignored, 1);
    assert_eq!(ok.suites, 2);
}

#[tokio::test]
async fn dependency_blocking_keeps_blocked_in_denominator() {
    let tmp = TempDir::new().unwrap();
    let paths = make_paths(tmp.path());
    // Write malformed clara.toml so CORE-CONFIG fails; CORE-PATHS depends on CORE-CONFIG.
    fs::write(&paths.config_file, "this is not valid toml [[[").unwrap();

    let store = DiagnosticsStore::open(&paths.state_dir.join("diagnostics")).unwrap();
    let runner = DiagnosticsRunner::new(RunnerConfig::new(paths.clone()));

    let selected = vec!["CORE-CONFIG".to_string(), "CORE-PATHS".to_string()];
    let rec = runner
        .run(RunProfile::Selected, &selected, &store, None, None)
        .await
        .unwrap();

    assert_eq!(rec.planned_checks.len(), 2);
    assert_eq!(rec.results[0].check_id, "CORE-CONFIG");
    assert_eq!(rec.results[0].outcome, CheckOutcome::Fail);
    assert_eq!(rec.results[1].check_id, "CORE-PATHS");
    assert_eq!(rec.results[1].outcome, CheckOutcome::Blocked);
    assert_eq!(
        rec.results[1].reason_code.as_deref(),
        Some("dependency_not_passed")
    );
    assert_eq!(rec.aggregate, RunAggregate::Failed);

    // Also test missing source_root causes BUILD-FMT and dependent BUILD-CLIPPY-STABLE to be Blocked -> Incomplete
    let rec_blocked = runner
        .run(
            RunProfile::Selected,
            &["BUILD-FMT".to_string(), "BUILD-CLIPPY-STABLE".to_string()],
            &store,
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(rec_blocked.results[0].outcome, CheckOutcome::Blocked);
    assert_eq!(rec_blocked.results[1].outcome, CheckOutcome::Blocked);
    assert_eq!(rec_blocked.aggregate, RunAggregate::Incomplete);
}

#[test]
fn create_verify_backup_wal_snapshot_and_isolated_restore() {
    let tmp = TempDir::new().unwrap();
    let paths = make_paths(tmp.path());
    let db_path = paths.data_dir.join("memory.sqlite3");

    let conn = Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL);
         INSERT INTO notes (body) VALUES ('hello clara');",
    )
    .unwrap();
    // Leave an uncommitted/uncheckpointed WAL frame by keeping conn open while backing up.
    let store = DiagnosticsStore::open(&paths.state_dir.join("diagnostics")).unwrap();
    let plan = RepairEngine::preview(
        RepairActionKind::CreateVerifyBackup,
        Some("MEM-STORES".to_string()),
        &paths,
        None,
        None,
        &store,
    )
    .unwrap();

    let outcome = RepairEngine::apply(&plan.plan_id, &paths, None, &store).unwrap();
    assert!(outcome.verification_passed);
    assert_eq!(outcome.status, RepairPlanStatus::Repaired);
    assert!(outcome
        .artifacts
        .iter()
        .any(|p| p.ends_with("manifest.json")));
    assert!(outcome
        .artifacts
        .iter()
        .any(|p| p.ends_with("memory.sqlite3")));
}

#[test]
fn repair_stale_plan_conflict_and_rollback() {
    let tmp = TempDir::new().unwrap();
    let paths = make_paths(tmp.path());
    let cfg = ClaraConfig::default();
    cfg.save_to(&paths.config_file).unwrap();

    let store = DiagnosticsStore::open(&paths.state_dir.join("diagnostics")).unwrap();

    // 1. Stale plan rejection when target changes between preview and apply
    let plan = RepairEngine::preview(
        RepairActionKind::ValidateReloadConfig,
        Some("CORE-CONFIG".to_string()),
        &paths,
        None,
        None,
        &store,
    )
    .unwrap();

    fs::write(
        &paths.config_file,
        "# concurrent edit\npersona_name = 'Clara Pennington'\n",
    )
    .unwrap();
    let err = RepairEngine::apply(&plan.plan_id, &paths, None, &store).unwrap_err();
    assert!(err.to_string().contains("stale repair plan"));
    let updated = store.get_repair_plan(&plan.plan_id).unwrap().unwrap();
    assert_eq!(updated.status, RepairPlanStatus::ConflictDetected);

    // 2. Rollback when post-check / repair fails (corrupt TOML cannot validate -> rolled back)
    let bad_toml = "invalid_toml = [[[";
    fs::write(&paths.config_file, bad_toml).unwrap();
    let plan2 = RepairEngine::preview(
        RepairActionKind::ValidateReloadConfig,
        Some("CORE-CONFIG".to_string()),
        &paths,
        None,
        None,
        &store,
    )
    .unwrap();
    let outcome2 = RepairEngine::apply(&plan2.plan_id, &paths, None, &store).unwrap();
    assert!(!outcome2.verification_passed);
    assert_eq!(outcome2.status, RepairPlanStatus::RolledBack);
    assert_eq!(fs::read_to_string(&paths.config_file).unwrap(), bad_toml);
}

#[test]
fn orphaned_running_run_reconciled_on_reopen() {
    let tmp = TempDir::new().unwrap();
    let diag_dir = tmp.path().join("diagnostics");
    let run_id = "01900000-0000-7000-8000-000000000001".to_string();

    {
        let store = DiagnosticsStore::open(&diag_dir).unwrap();
        let rec = DiagnosticRunRecord {
            schema_version: DIAGNOSTICS_SCHEMA_VERSION,
            run_id: run_id.clone(),
            parent_run_id: None,
            parent_repair_id: None,
            profile: RunProfile::QuickCheck,
            aggregate: RunAggregate::Incomplete,
            started_at: Utc::now(),
            ended_at: None,
            elapsed_ms: 0,
            planned_checks: vec!["CORE-CONFIG".to_string()],
            results: Vec::new(),
            source_root: None,
            source_revision: None,
            config_hash: "default".to_string(),
            hardware_summary: "test".to_string(),
            stale_reason: None,
        };
        store.begin_run(&rec).unwrap();
    }

    // Reopen store -> orphaned running run must be reconciled
    let reopened = DiagnosticsStore::open(&diag_dir).unwrap();
    let loaded = reopened.get_run(&run_id).unwrap().unwrap();
    assert_eq!(loaded.aggregate, RunAggregate::Incomplete);
    assert_eq!(
        loaded.stale_reason.as_deref(),
        Some("interrupted_by_restart")
    );
    assert!(loaded.ended_at.is_some());

    // Also verify export formats
    let md = reopened
        .export_report(&run_id, ExportFormat::Markdown, None)
        .unwrap();
    assert!(md.contains("interrupted_by_restart"));
    let xml = reopened
        .export_report(&run_id, ExportFormat::JunitXml, None)
        .unwrap();
    assert!(xml.contains("<testsuite"));
}

#[test]
fn redact_sensitive_masks_tokens_and_env_secrets() {
    let raw =
        "Authorization: Bearer supersecret123\nOPENAI_API_KEY=sk-abcdef1234567890\nnormal line\n";
    let redacted = redact_sensitive(raw);
    assert!(!redacted.contains("supersecret123"));
    assert!(!redacted.contains("sk-abcdef1234567890"));
    assert!(redacted.contains("[REDACTED]"));
    assert!(redacted.contains("normal line"));
}

#[test]
fn clara_doctor_exit_code_mapping_and_cli_smoke() {
    assert_eq!(RunAggregate::Passed.exit_code(), 0);
    assert_eq!(RunAggregate::PassedWithWarnings.exit_code(), 0);
    assert_eq!(RunAggregate::Failed.exit_code(), 1);
    assert_eq!(RunAggregate::Incomplete.exit_code(), 2);
    assert_eq!(RunAggregate::Cancelled.exit_code(), 3);

    // Invoke compiled clara-doctor binary with isolated XDG env
    let tmp = TempDir::new().unwrap();
    let bin = env!("CARGO_BIN_EXE_clara-doctor");

    // 1. Installed-system selected check (CORE-CONFIG + CORE-PATHS) -> exit 0
    let ok_out = Command::new(bin)
        .args(["run", "--checks", "CORE-CONFIG,CORE-PATHS"])
        .env("CLARA_CONFIG_HOME", tmp.path().join("cfg"))
        .env("CLARA_DATA_HOME", tmp.path().join("data"))
        .env("CLARA_STATE_HOME", tmp.path().join("state"))
        .env("CLARA_CACHE_HOME", tmp.path().join("cache"))
        .output()
        .unwrap();
    assert_eq!(ok_out.status.code(), Some(0));

    // 2. Missing source_root for BUILD-FMT -> Blocked -> Incomplete -> exit 2
    let inc_out = Command::new(bin)
        .args(["run", "--checks", "BUILD-FMT"])
        .env("CLARA_CONFIG_HOME", tmp.path().join("cfg"))
        .env("CLARA_DATA_HOME", tmp.path().join("data"))
        .env("CLARA_STATE_HOME", tmp.path().join("state"))
        .env("CLARA_CACHE_HOME", tmp.path().join("cache"))
        .output()
        .unwrap();
    assert_eq!(inc_out.status.code(), Some(2));

    // 3. Malformed config for CORE-CONFIG -> Fail -> exit 1
    let cfg_dir = tmp.path().join("cfg");
    fs::create_dir_all(&cfg_dir).unwrap();
    fs::write(cfg_dir.join("clara.toml"), "broken = [[[").unwrap();
    let fail_out = Command::new(bin)
        .args(["run", "--checks", "CORE-CONFIG"])
        .env("CLARA_CONFIG_HOME", &cfg_dir)
        .env("CLARA_DATA_HOME", tmp.path().join("data"))
        .env("CLARA_STATE_HOME", tmp.path().join("state"))
        .env("CLARA_CACHE_HOME", tmp.path().join("cache"))
        .output()
        .unwrap();
    assert_eq!(fail_out.status.code(), Some(1));

    // Verify select_checks returns non-empty for QuickCheck
    assert!(!select_checks(RunProfile::QuickCheck, None, &[]).is_empty());
    let _ = params![1];
}

#[tokio::test]
async fn context_retention_diagnostic_check_passes() {
    let tmp = TempDir::new().unwrap();
    let paths = make_paths(tmp.path());
    let store = DiagnosticsStore::open(&paths.state_dir.join("diagnostics")).unwrap();
    let runner = DiagnosticsRunner::new(RunnerConfig::new(paths));

    let record = runner
        .run(
            RunProfile::Selected,
            &["MEM-CONTEXT-RETENTION".to_string()],
            &store,
            None,
            None,
        )
        .await
        .unwrap();

    assert_eq!(record.aggregate, RunAggregate::Passed);
    assert_eq!(record.results.len(), 1);
    let res = &record.results[0];
    assert_eq!(res.check_id, "MEM-CONTEXT-RETENTION");
    assert_eq!(res.outcome, CheckOutcome::Pass, "{}", res.observed);
    assert!(res.observed.contains("codec round-trip ok"));
    assert!(res.observed.contains("zero-deletion enforced"));
    assert!(res.observed.contains("synchronous=FULL"));
}

#[tokio::test]
async fn truth_guard_diagnostic_check_passes() {
    for profile in [
        RunProfile::QuickCheck,
        RunProfile::OfflineTests,
        RunProfile::FullTest,
    ] {
        let selected = select_checks(profile, None, &[]);
        assert!(
            selected.iter().any(|c| c.id == "CORE-TRUTH-GUARD"),
            "CORE-TRUTH-GUARD missing from {profile:?}"
        );
    }

    let tmp = TempDir::new().unwrap();
    let paths = make_paths(tmp.path());
    let store = DiagnosticsStore::open(&paths.state_dir.join("diagnostics")).unwrap();
    let runner = DiagnosticsRunner::new(RunnerConfig::new(paths));

    let record = runner
        .run(
            RunProfile::Selected,
            &["CORE-TRUTH-GUARD".to_string()],
            &store,
            None,
            None,
        )
        .await
        .unwrap();

    assert_eq!(record.aggregate, RunAggregate::Passed);
    assert_eq!(record.results.len(), 1);
    let res = &record.results[0];
    assert_eq!(res.check_id, "CORE-TRUTH-GUARD");
    assert_eq!(res.outcome, CheckOutcome::Pass, "{}", res.observed);

    // The manifest and observed text must scope the guarantee: prompt rules are
    // mitigation, and only structured status channels are guarded.
    let def = coverage_manifest()
        .into_iter()
        .find(|d| d.id == "CORE-TRUTH-GUARD")
        .expect("CORE-TRUTH-GUARD must be in coverage_manifest");
    assert_eq!(res.expected, def.expected_assertions.join("; "));
    assert!(
        res.expected.contains("prompt-level mitigation"),
        "expected text must scope TRUTH_RULES to prompt-level mitigation: {}",
        res.expected
    );
    assert!(
        res.expected
            .contains("free-form chat prose is not post-filtered"),
        "expected text must state the non-enforced chat boundary: {}",
        res.expected
    );
    assert!(
        def.description
            .contains("free-form chat prose is not post-filtered"),
        "description must state the non-enforced chat boundary: {}",
        def.description
    );
    assert!(
        res.observed.contains("prompt-level mitigation only"),
        "observed text must not overclaim the chat guarantee: {}",
        res.observed
    );
}
