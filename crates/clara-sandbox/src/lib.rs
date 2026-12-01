//! Secure computer autonomy (`clara-sandbox`, Stage 9).

pub mod error;
pub mod policy;
pub mod runner;

pub use error::{Result, SandboxError};
pub use policy::SandboxPolicy;
pub use runner::{SandboxCapabilities, SandboxOutput, SandboxRunner};
