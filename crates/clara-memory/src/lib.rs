//! Clara Memory Engine (`clara-memory`, Amendment 002).
//!
//! `SQLite` + `rusqlite` (source of truth) + `USearch` (rebuildable vector index)
//! + `petgraph` (relationship traversal) + local `EmbeddingProvider`.

pub mod embedder;
pub mod engine;
pub mod error;
pub mod graph;
pub mod library;
pub mod types;
pub mod vector;

pub use embedder::{EmbedderDevice, EmbeddingProvider, LexicalHashEmbedder};
pub use engine::MemoryEngine;
pub use error::{MemoryError, Result};
pub use graph::MemoryGraph;
pub use library::{default_library_dir, IngestedDocument, LibraryAutoChecker, LibraryCheckReport};
pub use types::{
    AccessClass, CompactionReport, EdgeKind, MemoryClass, MemoryRecord, MemorySearchHit,
    MemorySignal, NewMemory, RetrievalDiagnostics, SignalKind, VerificationStatus,
    MEMORY_SCHEMA_VERSION,
};
pub use vector::VectorIndex;
