//! Emergence Observatory (`clara-observatory`, Stage 10).

pub mod error;
pub mod store;
pub mod types;

pub use error::{ObservatoryError, Result};
pub use store::ObservatoryStore;
pub use types::{
    BehaviorOrigin, LongitudinalSummary, NewObservation, ObservationCategory, ObservationRecord,
};
