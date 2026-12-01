//! Autonomous project execution (`clara-projects`, Stage 8).

pub mod error;
pub mod goals;
pub mod manager;

pub use error::{ProjectError, Result};
pub use goals::{GoalGenerator, GoalPolicy, GoalRecord, GoalState};
pub use manager::{ManagedProject, ProjectManager, ProjectStatus, ProjectTaskNode};
