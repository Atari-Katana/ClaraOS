//! Rebuildable `USearch` local vector similarity index.
//!
//! Never treated as authoritative storage; `SQLite` holds the durable records
//! and `vector_mappings` table so this index can be rebuilt at any time.

use std::path::Path;

use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

use crate::error::{MemoryError, Result};

/// Wrapper around `usearch::Index` with automatic capacity growth.
pub struct VectorIndex {
    index: Index,
    dimensions: usize,
}

impl VectorIndex {
    /// Create a new cosine-similarity `F32` `USearch` index.
    pub fn new(dimensions: usize, initial_capacity: usize) -> Result<Self> {
        let options = IndexOptions {
            dimensions,
            metric: MetricKind::Cos,
            quantization: ScalarKind::F32,
            connectivity: 16,
            expansion_add: 128,
            expansion_search: 64,
            multi: false,
        };
        let index = Index::new(&options).map_err(|e| MemoryError::VectorIndex(e.to_string()))?;
        index
            .reserve(initial_capacity.max(64))
            .map_err(|e| MemoryError::VectorIndex(e.to_string()))?;
        Ok(Self { index, dimensions })
    }

    /// Add or replace `key` with `vector`.
    pub fn upsert(&self, key: u64, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dimensions {
            return Err(MemoryError::Validation(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.dimensions,
                vector.len()
            )));
        }
        if self.index.size() >= self.index.capacity() {
            let next_cap = (self.index.capacity() * 2).max(128);
            self.index
                .reserve(next_cap)
                .map_err(|e| MemoryError::VectorIndex(e.to_string()))?;
        }
        // Remove if already present so upsert is idempotent.
        let _ = self.index.remove(key);
        self.index
            .add(key, vector)
            .map_err(|e| MemoryError::VectorIndex(e.to_string()))
    }

    /// Remove `key` from the index.
    pub fn remove(&self, key: u64) -> Result<()> {
        let _ = self
            .index
            .remove(key)
            .map_err(|e| MemoryError::VectorIndex(e.to_string()))?;
        Ok(())
    }

    /// Search for the `limit` nearest neighbors, returning `(vector_key, cosine_similarity)`.
    pub fn search(&self, query: &[f32], limit: usize) -> Result<Vec<(u64, f32)>> {
        if self.index.size() == 0 {
            return Ok(Vec::new());
        }
        let matches = self
            .index
            .search(query, limit)
            .map_err(|e| MemoryError::VectorIndex(e.to_string()))?;
        Ok(matches
            .keys
            .into_iter()
            .zip(matches.distances)
            .map(|(k, dist)| (k, 1.0 - dist))
            .collect())
    }

    /// Persist the index to disk.
    pub fn save(&self, path: &Path) -> Result<()> {
        let s = path
            .to_str()
            .ok_or_else(|| MemoryError::VectorIndex("non-UTF-8 vector index path".to_string()))?;
        self.index
            .save(s)
            .map_err(|e| MemoryError::VectorIndex(e.to_string()))
    }

    /// Load a persisted index from disk.
    pub fn load(&self, path: &Path) -> Result<()> {
        let s = path
            .to_str()
            .ok_or_else(|| MemoryError::VectorIndex("non-UTF-8 vector index path".to_string()))?;
        self.index
            .load(s)
            .map_err(|e| MemoryError::VectorIndex(e.to_string()))
    }

    /// Number of indexed vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.size()
    }

    /// Whether the index is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.size() == 0
    }
}
