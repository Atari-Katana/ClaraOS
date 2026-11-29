//! Unified Clara OS Autotuner (`clara-autotuner`).
//!
//! Addresses every tunable setting across `clara-core`, `clara-inference`,
//! `clara-cognition`, `clara-sandbox`, `clara-governor`, and sampling defaults.

pub mod engine;
pub mod error;
pub mod registry;
pub mod store;

pub use engine::{
    AutotuneConfig, AutotunerEngine, LlamaCppTrialEvaluator, ObjectiveWeights, TrialEvaluator,
};
pub use error::{AutotunerError, Result};
pub use registry::{
    SamplingDefaults, SettingDomain, SettingRegistry, SettingValue, TunableSetting, TunableSnapshot,
};
pub use store::{AutotunerStore, TrialMetrics, TrialRecord, TrialStatus};
