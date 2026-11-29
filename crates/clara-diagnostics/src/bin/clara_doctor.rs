//! `clara-doctor` CLI binary for Clara OS self-diagnostics and bounded repairs.

use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

use clara_core::ClaraPaths;
use clara_diagnostics::{
    coverage_manifest, select_checks, CheckOutcome, DiagnosticsRunner, DiagnosticsStore,
    ExportFormat, RepairActionKind, RepairEngine, RunAggregate, RunProfile, RunnerConfig,
};

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    match dispatch(&args).await {
        Ok(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        Err(err) => {
            eprintln!("clara-doctor error: {err}");
            ExitCode::from(1)
        }
    }
}

fn print_usage() {
    println!(
        "clara-doctor — Clara OS diagnostics & bounded repair CLI\n\n\
         USAGE:\n\
           clara-doctor list [--profile <quick|offline|full|perf|endurance>]\n\
           clara-doctor run [--profile <profile>] [--checks <id1,id2,...>] [--source-root <path>] [--allow-live] [--allow-display] [--format <json|markdown|junit>] [--out <path>]\n\
           clara-doctor rerun <run_id> [--source-root <path>]\n\
           clara-doctor repair list [--source-root <path>]\n\
           clara-doctor repair preview <action> [--finding <id>] [--target <path>] [--source-root <path>]\n\
           clara-doctor repair apply <plan_id> [--source-root <path>]\n\
           clara-doctor export <run_id> [--format <json|markdown|junit>] [--out <path>]"
    );
}

fn flag_value(args: &[String], flag: &str) -> Result<Option<String>, String> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == flag {
            let val = iter
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            return Ok(Some(val.clone()));
        }
    }
    Ok(None)
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

async fn dispatch(args: &[String]) -> Result<i32, String> {
    let subcmd = args[0].as_str();
    let rest = &args[1..];

    match subcmd {
        "list" => cmd_list(rest),
        "run" => cmd_run(rest).await,
        "rerun" => cmd_rerun(rest).await,
        "repair" => cmd_repair(rest),
        "export" => cmd_export(rest),
        other => Err(format!("unknown subcommand '{other}'")),
    }
}

fn cmd_list(args: &[String]) -> Result<i32, String> {
    if let Some(profile_str) = flag_value(args, "--profile")? {
        let profile = RunProfile::from_str(&profile_str)?;
        let source_root = flag_value(args, "--source-root")?.map(PathBuf::from);
        let checks = select_checks(profile, source_root.as_deref(), &[]);
        for def in checks {
            println!("{:<20} [{}] {}", def.id, def.subsystem, def.description);
        }
    } else {
        for def in coverage_manifest() {
            println!("{:<20} [{}] {}", def.id, def.subsystem, def.description);
        }
    }
    Ok(0)
}

async fn cmd_run(args: &[String]) -> Result<i32, String> {
    let paths = ClaraPaths::resolve().map_err(|e| e.to_string())?;
    let store =
        DiagnosticsStore::open(&paths.state_dir.join("diagnostics")).map_err(|e| e.to_string())?;

    let source_root = flag_value(args, "--source-root")?.map(PathBuf::from);
    let selected_ids: Vec<String> = flag_value(args, "--checks")?
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let profile = if !selected_ids.is_empty() {
        RunProfile::Selected
    } else if let Some(p) = flag_value(args, "--profile")? {
        RunProfile::from_str(&p)?
    } else {
        RunProfile::QuickCheck
    };

    let mut cfg = RunnerConfig::new(paths);
    cfg.source_root = source_root;
    cfg.allow_live = has_flag(args, "--allow-live");
    cfg.allow_display = has_flag(args, "--allow-display");

    let runner = DiagnosticsRunner::new(cfg);
    let record = runner
        .run(profile, &selected_ids, &store, None, None)
        .await
        .map_err(|e| e.to_string())?;

    let format = flag_value(args, "--format")?
        .map(|f| ExportFormat::from_str(&f))
        .transpose()?
        .unwrap_or(ExportFormat::Markdown);
    let out_path = flag_value(args, "--out")?.map(PathBuf::from);

    let rendered = store
        .export_report(&record.run_id, format, out_path.as_deref())
        .map_err(|e| e.to_string())?;
    println!("{rendered}");

    Ok(exit_code_for_aggregate(record.aggregate, &record.results))
}

async fn cmd_rerun(args: &[String]) -> Result<i32, String> {
    let run_id = args
        .first()
        .filter(|a| !a.starts_with('-'))
        .ok_or_else(|| "usage: clara-doctor rerun <run_id>".to_string())?;

    let paths = ClaraPaths::resolve().map_err(|e| e.to_string())?;
    let store =
        DiagnosticsStore::open(&paths.state_dir.join("diagnostics")).map_err(|e| e.to_string())?;

    let prev = store
        .get_run(run_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("run '{run_id}' not found"))?;

    let failed_ids: Vec<String> = prev
        .results
        .iter()
        .filter(|r| !matches!(r.outcome, CheckOutcome::Pass | CheckOutcome::NotApplicable))
        .map(|r| r.check_id.clone())
        .collect();

    let mut cfg = RunnerConfig::new(paths);
    cfg.source_root = flag_value(&args[1..], "--source-root")?
        .map(PathBuf::from)
        .or(prev.source_root);
    cfg.parent_run_id = Some(prev.run_id);

    let runner = DiagnosticsRunner::new(cfg);
    let record = runner
        .run(RunProfile::RerunFailures, &failed_ids, &store, None, None)
        .await
        .map_err(|e| e.to_string())?;

    let rendered = store
        .export_report(&record.run_id, ExportFormat::Markdown, None)
        .map_err(|e| e.to_string())?;
    println!("{rendered}");

    Ok(exit_code_for_aggregate(record.aggregate, &record.results))
}

fn cmd_repair(args: &[String]) -> Result<i32, String> {
    let sub = args
        .first()
        .map(String::as_str)
        .ok_or_else(|| "usage: clara-doctor repair <list|preview|apply>".to_string())?;
    let rest = &args[1..];
    let paths = ClaraPaths::resolve().map_err(|e| e.to_string())?;
    let store =
        DiagnosticsStore::open(&paths.state_dir.join("diagnostics")).map_err(|e| e.to_string())?;

    match sub {
        "list" => {
            let source_root = flag_value(rest, "--source-root")?.map(PathBuf::from);
            for desc in RepairEngine::list_actions(source_root.as_deref()) {
                println!(
                    "{:<24} (source={}, mutates={}) {}",
                    desc.name, desc.requires_source, desc.mutates_state, desc.description
                );
            }
            Ok(0)
        }
        "preview" => {
            let action_str = rest
                .first()
                .filter(|a| !a.starts_with('-'))
                .ok_or_else(|| "usage: clara-doctor repair preview <action>".to_string())?;
            let action = RepairActionKind::from_str(action_str)?;
            let finding = flag_value(&rest[1..], "--finding")?;
            let target = flag_value(&rest[1..], "--target")?.map(PathBuf::from);
            let source_root = flag_value(&rest[1..], "--source-root")?.map(PathBuf::from);
            let plan = RepairEngine::preview(
                action,
                finding,
                &paths,
                source_root.as_deref(),
                target.as_deref(),
                &store,
            )
            .map_err(|e| e.to_string())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())?
            );
            Ok(0)
        }
        "apply" => {
            let plan_id = rest
                .first()
                .filter(|a| !a.starts_with('-'))
                .ok_or_else(|| "usage: clara-doctor repair apply <plan_id>".to_string())?;
            let source_root = flag_value(&rest[1..], "--source-root")?.map(PathBuf::from);
            let outcome = RepairEngine::apply(plan_id, &paths, source_root.as_deref(), &store)
                .map_err(|e| e.to_string())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&outcome).map_err(|e| e.to_string())?
            );
            if outcome.verification_passed {
                Ok(0)
            } else {
                Ok(1)
            }
        }
        other => Err(format!("unknown repair subcommand '{other}'")),
    }
}

fn cmd_export(args: &[String]) -> Result<i32, String> {
    let run_id = args
        .first()
        .filter(|a| !a.starts_with('-'))
        .ok_or_else(|| "usage: clara-doctor export <run_id>".to_string())?;
    let paths = ClaraPaths::resolve().map_err(|e| e.to_string())?;
    let store =
        DiagnosticsStore::open(&paths.state_dir.join("diagnostics")).map_err(|e| e.to_string())?;

    let format = flag_value(&args[1..], "--format")?
        .map(|f| ExportFormat::from_str(&f))
        .transpose()?
        .unwrap_or(ExportFormat::Json);
    let out_path = flag_value(&args[1..], "--out")?.map(PathBuf::from);

    let rendered = store
        .export_report(run_id, format, out_path.as_deref())
        .map_err(|e| e.to_string())?;
    println!("{rendered}");
    Ok(0)
}

fn exit_code_for_aggregate(
    aggregate: RunAggregate,
    results: &[clara_diagnostics::CheckResult],
) -> i32 {
    if results.iter().any(|r| r.outcome == CheckOutcome::TimedOut) {
        return 3;
    }
    aggregate.exit_code()
}
