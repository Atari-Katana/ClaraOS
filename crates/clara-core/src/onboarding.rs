//! Hardware-aware onboarding, model recommendation, and resumable SHA-256 verification.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{ClaraError, Result};

/// Detected host RAM and GPU VRAM capabilities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub total_ram_mib: u64,
    pub available_ram_mib: u64,
    pub gpu_vram_total_mib: Option<u64>,
    pub gpu_name: Option<String>,
}

/// Recommended quantized model tier for the detected hardware.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRecommendation {
    pub model_id: String,
    pub quant: String,
    pub estimated_vram_mib: u64,
    pub context_tokens: usize,
}

/// Resumable local model download state with expected SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResumableDownloadPlan {
    pub url: String,
    pub dest_path: PathBuf,
    pub part_path: PathBuf,
    pub expected_sha256_hex: String,
    pub resume_from_bytes: u64,
}

impl ResumableDownloadPlan {
    /// Prepare a resumable download plan, inspecting any existing `.part` file.
    #[must_use]
    pub fn new(
        url: impl Into<String>,
        dest_path: impl Into<PathBuf>,
        expected_sha256_hex: impl Into<String>,
    ) -> Self {
        let dest_path = dest_path.into();
        let mut part_os = dest_path.as_os_str().to_os_string();
        part_os.push(".part");
        let part_path = PathBuf::from(part_os);
        let resume_from_bytes = fs::metadata(&part_path).map_or(0, |m| m.len());
        Self {
            url: url.into(),
            dest_path,
            part_path,
            expected_sha256_hex: expected_sha256_hex.into(),
            resume_from_bytes,
        }
    }

    /// Verify the `.part` file against `expected_sha256_hex` and atomically promote it to `dest_path`.
    pub fn finalize_verified(&self) -> Result<bool> {
        if !verify_sha256_file(&self.part_path, &self.expected_sha256_hex)? {
            return Ok(false);
        }
        fs::rename(&self.part_path, &self.dest_path).map_err(|source| ClaraError::Io {
            path: self.dest_path.display().to_string(),
            source,
        })?;
        Ok(true)
    }
}

impl ModelRecommendation {
    /// Build a [`ResumableDownloadPlan`] for this recommended model inside `models_dir`.
    #[must_use]
    pub fn to_download_plan(
        &self,
        models_dir: &Path,
        url: impl Into<String>,
        expected_sha256_hex: impl Into<String>,
    ) -> ResumableDownloadPlan {
        ResumableDownloadPlan::new(url, models_dir.join(&self.model_id), expected_sha256_hex)
    }
}

/// Probe host RAM (`/proc/meminfo`) and GPU VRAM (`sysfs` DRM, fast < 5 ms).
#[must_use]
pub fn probe_hardware() -> HardwareProfile {
    let (total_ram_mib, available_ram_mib) = read_proc_meminfo();
    let gpu_vram_total_mib = read_drm_vram_mib();
    let gpu_name = read_gpu_name();
    HardwareProfile {
        total_ram_mib,
        available_ram_mib,
        gpu_vram_total_mib,
        gpu_name,
    }
}

fn read_gpu_name() -> Option<String> {
    if let Ok(entries) = fs::read_dir("/proc/driver/nvidia/gpus") {
        for entry in entries.flatten() {
            let info_path = entry.path().join("information");
            if let Ok(raw) = fs::read_to_string(&info_path) {
                for line in raw.lines() {
                    if let Some(rest) = line.strip_prefix("Model:") {
                        let name = rest.trim();
                        if !name.is_empty() {
                            return Some(name.to_string());
                        }
                    }
                }
            }
        }
    }
    if let Ok(entries) = fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let prod_path = entry.path().join("device/product_name");
            if let Ok(raw) = fs::read_to_string(&prod_path) {
                let name = raw.trim();
                if !name.is_empty() {
                    return Some(name.to_string());
                }
            }
        }
    }
    None
}

/// Recommend a quantized local model tier based on available VRAM / RAM.
#[must_use]
pub fn recommend_model(profile: &HardwareProfile) -> ModelRecommendation {
    let vram = profile.gpu_vram_total_mib.unwrap_or(0);
    if vram >= 16_000 {
        ModelRecommendation {
            model_id: "Qwen3.8-27B-IQ3_XXS.gguf".to_string(),
            quant: "IQ3_XXS".to_string(),
            estimated_vram_mib: 12_800,
            context_tokens: 16_384,
        }
    } else if vram >= 8_000 {
        ModelRecommendation {
            model_id: "Qwen3-8B-Q4_K_M.gguf".to_string(),
            quant: "Q4_K_M".to_string(),
            estimated_vram_mib: 5_800,
            context_tokens: 8_192,
        }
    } else {
        ModelRecommendation {
            model_id: "Qwen3-4B-Q4_K_M.gguf".to_string(),
            quant: "Q4_K_M".to_string(),
            estimated_vram_mib: 3_100,
            context_tokens: 4_096,
        }
    }
}

/// Compute SHA-256 of `path` and compare against `expected_hex` (case-insensitive).
pub fn verify_sha256_file(path: &Path, expected_hex: &str) -> Result<bool> {
    let mut file = fs::File::open(path).map_err(|source| ClaraError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 65_536];
    loop {
        let n = file.read(&mut buf).map_err(|source| ClaraError::Io {
            path: path.display().to_string(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut actual_hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(actual_hex, "{byte:02x}");
    }
    Ok(actual_hex.eq_ignore_ascii_case(expected_hex.trim()))
}

fn read_proc_meminfo() -> (u64, u64) {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total_kib = 0_u64;
    let mut avail_kib = 0_u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    (total_kib / 1024, avail_kib / 1024)
}

fn read_drm_vram_mib() -> Option<u64> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    let mut best_mib = None;
    for entry in entries.flatten() {
        let vram_path = entry.path().join("device/mem_info_vram_total");
        if let Ok(raw) = fs::read_to_string(&vram_path) {
            if let Ok(bytes) = raw.trim().parse::<u64>() {
                let mib = bytes / (1024 * 1024);
                best_mib = Some(best_mib.map_or(mib, |prev: u64| prev.max(mib)));
            }
        }
    }
    best_mib
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn probe_and_recommend_model_tiers() {
        let profile = probe_hardware();
        assert!(profile.total_ram_mib > 0);
        let low = recommend_model(&HardwareProfile {
            total_ram_mib: 16_384,
            available_ram_mib: 8_192,
            gpu_vram_total_mib: Some(6_144),
            gpu_name: None,
        });
        assert_eq!(low.quant, "Q4_K_M");
        let high = recommend_model(&HardwareProfile {
            total_ram_mib: 65_536,
            available_ram_mib: 32_768,
            gpu_vram_total_mib: Some(24_576),
            gpu_name: None,
        });
        assert_eq!(high.quant, "IQ3_XXS");
    }

    #[test]
    fn resumable_download_verifies_sha256_and_promotes() {
        let tmp = TempDir::new().expect("tempdir");
        let dest = tmp.path().join("model.gguf");
        let expected_sha256 = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";
        let plan =
            ResumableDownloadPlan::new("https://local.invalid/model.gguf", &dest, expected_sha256);
        fs::write(&plan.part_path, b"hello world").expect("write part");
        assert!(plan.finalize_verified().expect("finalize"));
        assert!(dest.exists());
        assert!(!plan.part_path.exists());
    }
}
