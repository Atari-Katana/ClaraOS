//! `clara-diagnostics`: Clara OS self-diagnostics, verification harness, and bounded repair engine.

pub mod error;
pub mod registry;
pub mod repairs;
pub mod runner;
pub mod store;
pub mod types;

pub use error::{DiagnosticsError, Result};
pub use registry::{coverage_manifest, select_checks};
pub use repairs::{
    BackupManifest, RepairActionKind, RepairDescriptor, RepairEngine, RepairOutcome, RepairPlan,
    RepairPlanStatus,
};
pub use runner::{parse_libtest_summary, DiagnosticsRunner, LibtestSummary, RunnerConfig};
pub use store::{redact_sensitive, DiagnosticsStore, ExportFormat};
pub use types::{
    compute_aggregate, CheckDefinition, CheckOutcome, CheckResult, DiagnosticProgressEvent,
    DiagnosticRunRecord, EvidenceKind, RunAggregate, RunProfile, SubsystemPrefix,
    DIAGNOSTICS_SCHEMA_VERSION,
};
