//! Rebuildable `USearch` local vector similarity index.
//!
//! Never treated as authoritative storage; `SQLite` holds the durable records
//! and `vector_mappings` table so this index can be rebuilt at any time.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

use crate::error::{MemoryError, Result};

static TEMP_SAVE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Wrapper around `usearch::Index` with automatic capacity growth.
pub struct VectorIndex {
    index: Index,
    dimensions: usize,
}

impl VectorIndex {
    fn default_options(dimensions: usize) -> IndexOptions {
        IndexOptions {
            dimensions,
            metric: MetricKind::Cos,
            quantization: ScalarKind::F32,
            connectivity: 16,
            expansion_add: 128,
            expansion_search: 64,
            multi: false,
        }
    }

    /// Create a new cosine-similarity `F32` `USearch` index.
    pub fn new(dimensions: usize, initial_capacity: usize) -> Result<Self> {
        let options = Self::default_options(dimensions);
        let index = Index::new(&options).map_err(|e| MemoryError::VectorIndex(e.to_string()))?;
        index
            .reserve(initial_capacity.max(64))
            .map_err(|e| MemoryError::VectorIndex(e.to_string()))?;
        Ok(Self { index, dimensions })
    }

    fn validate_vector(&self, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dimensions {
            return Err(MemoryError::Validation(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.dimensions,
                vector.len()
            )));
        }
        if vector.iter().any(|v| !v.is_finite()) {
            return Err(MemoryError::Validation(
                "vector contains non-finite values".to_string(),
            ));
        }
        Ok(())
    }

    /// Add or replace `key` with `vector`.
    pub fn upsert(&self, key: u64, vector: &[f32]) -> Result<()> {
        self.validate_vector(vector)?;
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
        self.validate_vector(query)?;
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

    /// Persist the index to disk atomically via a temporary sibling file.
    pub fn save(&self, path: &Path) -> Result<()> {
        let file_name = path.file_name().ok_or_else(|| {
            MemoryError::VectorIndex("vector index path has no file name".to_string())
        })?;
        let pid = std::process::id();
        let seq = TEMP_SAVE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!("{}.tmp.{pid}.{seq}", file_name.to_string_lossy());
        let tmp_path = path.with_file_name(tmp_name);
        let tmp_str = tmp_path
            .to_str()
            .ok_or_else(|| MemoryError::VectorIndex("non-UTF-8 vector index path".to_string()))?;

        if let Err(e) = self.index.save(tmp_str) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(MemoryError::VectorIndex(e.to_string()));
        }

        if let Err(e) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(MemoryError::VectorIndex(format!(
                "failed to rename vector index temp file to {}: {e}",
                path.display()
            )));
        }

        Ok(())
    }

    /// Load a persisted index from disk, leaving `self` untouched on error or dimension mismatch.
    pub fn load(&mut self, path: &Path) -> Result<()> {
        let s = path
            .to_str()
            .ok_or_else(|| MemoryError::VectorIndex("non-UTF-8 vector index path".to_string()))?;
        let loaded = Index::new(&Self::default_options(self.dimensions))
            .map_err(|e| MemoryError::VectorIndex(e.to_string()))?;
        loaded
            .load(s)
            .map_err(|e| MemoryError::VectorIndex(e.to_string()))?;
        if loaded.dimensions() != self.dimensions {
            return Err(MemoryError::VectorIndex(format!(
                "vector index dimension mismatch: expected {}, got {}",
                self.dimensions,
                loaded.dimensions()
            )));
        }
        self.index = loaded;
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsert_rejects_non_finite_values() {
        let index = VectorIndex::new(4, 16).expect("create index");
        for bad in [
            [1.0, f32::NAN, 0.0, 0.0],
            [1.0, f32::INFINITY, 0.0, 0.0],
            [1.0, f32::NEG_INFINITY, 0.0, 0.0],
        ] {
            let err = index.upsert(1, &bad).unwrap_err();
            assert!(matches!(err, MemoryError::Validation(_)));
        }
    }

    #[test]
    fn search_validates_dimensions_and_finiteness() {
        let index = VectorIndex::new(4, 16).expect("create index");

        // Even on an empty index, dimension mismatch and non-finite queries must fail.
        let dim_err = index.search(&[1.0, 0.0], 5).unwrap_err();
        assert!(matches!(dim_err, MemoryError::Validation(_)));

        let nan_err = index.search(&[1.0, f32::NAN, 0.0, 0.0], 5).unwrap_err();
        assert!(matches!(nan_err, MemoryError::Validation(_)));

        index.upsert(1, &[1.0, 0.0, 0.0, 0.0]).expect("upsert");
        let inf_err = index
            .search(&[1.0, f32::INFINITY, 0.0, 0.0], 5)
            .unwrap_err();
        assert!(matches!(inf_err, MemoryError::Validation(_)));

        let hits = index.search(&[1.0, 0.0, 0.0, 0.0], 5).expect("search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 1);
    }

    #[test]
    fn save_and_load_round_trip_and_dimension_check() {
        let dir = tempfile::TempDir::new().expect("temp dir");
        let path = dir.path().join("vectors.usearch");

        let index = VectorIndex::new(4, 16).expect("create index");
        index.upsert(42, &[1.0, 0.0, 0.0, 0.0]).expect("upsert");
        index.save(&path).expect("save");

        let mut loaded = VectorIndex::new(4, 16).expect("create loaded index");
        loaded.load(&path).expect("load");
        assert_eq!(loaded.len(), 1);
        let hits = loaded.search(&[1.0, 0.0, 0.0, 0.0], 5).expect("search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 42);

        // Verify no temporary sibling files remain after save.
        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .expect("read temp dir")
            .filter_map(std::result::Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["vectors.usearch"]);

        // On dimension mismatch, existing index data must remain untouched.
        let mut wrong_dims = VectorIndex::new(8, 16).expect("create mismatched index");
        wrong_dims
            .upsert(99, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .expect("upsert");
        let err = wrong_dims.load(&path).unwrap_err();
        assert!(matches!(err, MemoryError::VectorIndex(_)));
        assert_eq!(wrong_dims.len(), 1);
        let existing = wrong_dims
            .search(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 5)
            .expect("search untouched");
        assert_eq!(existing.len(), 1);
        assert_eq!(existing[0].0, 99);

        // On load error (missing file), existing index data must also remain untouched.
        let missing = dir.path().join("does-not-exist.usearch");
        let err = wrong_dims.load(&missing).unwrap_err();
        assert!(matches!(err, MemoryError::VectorIndex(_)));
        assert_eq!(wrong_dims.len(), 1);
    }
}
