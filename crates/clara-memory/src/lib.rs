//! Clara Memory Engine (`clara-memory`, Amendment 002).
//!
//! `SQLite` + `rusqlite` (source of truth) + `USearch` (rebuildable vector index)
//! + `petgraph` (relationship traversal) + local `EmbeddingProvider`.

pub mod embedder;
pub mod engine;
pub mod error;
pub mod graph;
pub mod types;
pub mod vector;

pub use embedder::{EmbeddingProvider, LexicalHashEmbedder};
pub use engine::MemoryEngine;
pub use error::{MemoryError, Result};
pub use graph::MemoryGraph;
pub use types::{
    AccessClass, EdgeKind, MemoryClass, MemoryRecord, MemorySearchHit, MemorySignal, NewMemory,
    SignalKind, VerificationStatus,
};
pub use vector::VectorIndex;
