//! Autonomous project execution (`clara-projects`, Stage 8).

pub mod error;
pub mod manager;

pub use error::{ProjectError, Result};
pub use manager::{ManagedProject, ProjectManager, ProjectStatus, ProjectTaskNode};
