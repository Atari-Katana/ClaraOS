//! Autonomous interest formation (`clara-curiosity`, Stage 7).

pub mod engine;
pub mod error;
pub mod types;

pub use engine::CuriosityEngine;
pub use error::{CuriosityError, Result};
pub use types::{CuriosityMetrics, CuriosityPolicy, InterestRecord, InterestStatus};
