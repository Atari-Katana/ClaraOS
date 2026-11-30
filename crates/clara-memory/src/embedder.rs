//! Local embedding provider abstraction.
//!
//! Includes a deterministic pure-Rust `LexicalHashEmbedder` (explicitly
//! identified as a lexical feature-hash embedder for tests/baselines) and
//! supports plugging in neural embedding models (e.g. Candle BERT) with
//! explicit versioned reindexing.

use crate::error::Result;

/// Execution device for an [`EmbeddingProvider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedderDevice {
    Cpu,
    Gpu,
}

/// Trait for local embedding generation.
pub trait EmbeddingProvider: Send + Sync {
    /// Output vector dimensionality.
    fn dimensions(&self) -> usize;

    /// Version identifier stored on every memory record (`embedding_version`).
    fn version(&self) -> &str;

    /// Embed `text` into an L2-normalized `f32` vector of length `dimensions()`.
    fn embed(&self, text: &str) -> Result<Vec<f32>>;

    /// Current execution device (defaults to `Cpu`).
    fn device(&self) -> EmbedderDevice {
        EmbedderDevice::Cpu
    }

    /// Approximate VRAM footprint in MiB when resident on GPU (`0` for CPU-only).
    fn vram_footprint_mib(&self) -> u64 {
        0
    }

    /// Offload model weights from GPU VRAM to host CPU RAM.
    fn offload_to_cpu(&self) -> Result<()> {
        Ok(())
    }

    /// Reload model weights onto GPU VRAM if previously offloaded.
    fn reload_to_gpu(&self) -> Result<()> {
        Ok(())
    }
}

/// Deterministic, zero-dependency pure-Rust feature-hash embedder (384-dim).
///
/// Useful for reproducible unit, property, contradiction, and scale benchmarks
/// without requiring GPU/neural weights. Not a neural semantic model.
#[derive(Debug, Clone)]
pub struct LexicalHashEmbedder {
    dims: usize,
    version: String,
}

impl Default for LexicalHashEmbedder {
    fn default() -> Self {
        Self {
            dims: 384,
            version: "lexical-hash-v1".to_string(),
        }
    }
}

impl LexicalHashEmbedder {
    /// Create a new lexical hash embedder with custom version tag (for reindex tests).
    #[must_use]
    pub fn with_version(version: impl Into<String>) -> Self {
        Self {
            dims: 384,
            version: version.into(),
        }
    }
}

impl EmbeddingProvider for LexicalHashEmbedder {
    fn dimensions(&self) -> usize {
        self.dims
    }

    fn version(&self) -> &str {
        &self.version
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut vec = vec![0.0f32; self.dims];
        for raw in text.split(|c: char| !c.is_alphanumeric()) {
            let token = raw.to_lowercase();
            if token.is_empty() {
                continue;
            }
            let h = fnv1a_64(token.as_bytes());
            #[allow(clippy::cast_possible_truncation)]
            let idx = (h as usize) % self.dims;
            let sign = if (h >> 63) == 0 { 2.0f32 } else { -2.0f32 };
            vec[idx] += sign;

            // Add character trigram features for morphological robustness
            let bytes = token.as_bytes();
            if bytes.len() >= 3 {
                for w in bytes.windows(3) {
                    let th = fnv1a_64(w);
                    #[allow(clippy::cast_possible_truncation)]
                    let tidx = (th as usize) % self.dims;
                    let tsign = if (th >> 63) == 0 { 0.25f32 } else { -0.25f32 };
                    vec[tidx] += tsign;
                }
            }
        }

        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut vec {
                *v /= norm;
            }
        } else if !vec.is_empty() {
            vec[0] = 1.0;
        }
        Ok(vec)
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_punctuation_return_unit_fallback() {
        let embedder = LexicalHashEmbedder::default();
        for input in ["", "   ", "...---!!!"] {
            let v = embedder.embed(input).expect("embed");
            assert_eq!(v.len(), embedder.dimensions());
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "norm={norm} for {input:?}");
            assert!((v[0] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn unicode_case_folding_matches() {
        let embedder = LexicalHashEmbedder::default();
        let upper = embedder.embed("ÜBER CAFÉ").expect("embed upper");
        let lower = embedder.embed("über café").expect("embed lower");
        assert_eq!(upper, lower);
    }

    #[test]
    fn signed_trigrams_include_negative_components() {
        let embedder = LexicalHashEmbedder::default();
        let v = embedder
            .embed("internationalization morphological robustness")
            .expect("embed");
        assert!(v.iter().any(|&x| x < 0.0), "expected negative components");
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }
}
