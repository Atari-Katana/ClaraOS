//! Location-agnostic, XDG-compliant configuration for Clara OS.
//!
//! All paths are resolved dynamically from environment variables or XDG base
//! directories. No usernames, home paths, checkout directories, or GPU
//! identifiers are hardcoded.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

use crate::error::{ClaraError, Result};

const QUALIFIER: &str = "org";
const ORGANIZATION: &str = "clara-os";
const APPLICATION: &str = "clara-os";

/// Resolved XDG-compliant directory layout for Clara OS.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaraPaths {
    /// Configuration directory (e.g., `$XDG_CONFIG_HOME/clara-os`).
    pub config_dir: PathBuf,
    /// Durable data directory (`SQLite`, memory, artifacts).
    pub data_dir: PathBuf,
    /// Runtime/ephemeral state directory (checkpoints, logs).
    pub state_dir: PathBuf,
    /// Cache directory (rebuildable indexes, model caches).
    pub cache_dir: PathBuf,
    /// Path to the primary configuration file (`clara.toml`).
    pub config_file: PathBuf,
}

impl ClaraPaths {
    /// Resolve paths from explicit `CLARA_*` overrides, XDG environment
    /// variables, or OS project directory defaults.
    pub fn resolve() -> Result<Self> {
        let env_map: BTreeMap<String, String> = std::env::vars().collect();
        Self::resolve_with_env(&env_map)
    }

    /// Resolve paths using an explicit environment map (useful for portable
    /// multi-location testing without mutating process-global env).
    pub fn resolve_with_env(env: &BTreeMap<String, String>) -> Result<Self> {
        let proj = ProjectDirs::from(QUALIFIER, ORGANIZATION, APPLICATION);

        let config_dir = non_empty_path(env, "CLARA_CONFIG_HOME")
            .or_else(|| non_empty_path(env, "XDG_CONFIG_HOME").map(|p| p.join(APPLICATION)))
            .or_else(|| proj.as_ref().map(|p| p.config_dir().to_path_buf()))
            .ok_or_else(|| ClaraError::DirectoryResolution {
                app_name: APPLICATION.to_string(),
            })?;

        let data_dir = non_empty_path(env, "CLARA_DATA_HOME")
            .or_else(|| non_empty_path(env, "XDG_DATA_HOME").map(|p| p.join(APPLICATION)))
            .or_else(|| proj.as_ref().map(|p| p.data_dir().to_path_buf()))
            .ok_or_else(|| ClaraError::DirectoryResolution {
                app_name: APPLICATION.to_string(),
            })?;

        let state_dir = non_empty_path(env, "CLARA_STATE_HOME")
            .or_else(|| non_empty_path(env, "XDG_STATE_HOME").map(|p| p.join(APPLICATION)))
            .or_else(|| {
                proj.as_ref()
                    .and_then(|p| p.state_dir().map(Path::to_path_buf))
            })
            .unwrap_or_else(|| data_dir.join("state"));

        let cache_dir = non_empty_path(env, "CLARA_CACHE_HOME")
            .or_else(|| non_empty_path(env, "XDG_CACHE_HOME").map(|p| p.join(APPLICATION)))
            .or_else(|| proj.as_ref().map(|p| p.cache_dir().to_path_buf()))
            .ok_or_else(|| ClaraError::DirectoryResolution {
                app_name: APPLICATION.to_string(),
            })?;

        let config_file = non_empty_path(env, "CLARA_CONFIG_FILE")
            .unwrap_or_else(|| config_dir.join("clara.toml"));

        Ok(Self {
            config_dir,
            data_dir,
            state_dir,
            cache_dir,
            config_file,
        })
    }

    /// Create all configured directories if they do not exist.
    pub fn ensure_dirs(&self) -> Result<()> {
        for dir in [
            &self.config_dir,
            &self.data_dir,
            &self.state_dir,
            &self.cache_dir,
        ] {
            fs::create_dir_all(dir).map_err(|source| ClaraError::Io {
                path: dir.display().to_string(),
                source,
            })?;
        }
        if let Some(parent) = self.config_file.parent() {
            fs::create_dir_all(parent).map_err(|source| ClaraError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        Ok(())
    }
}

fn non_empty_path(env: &BTreeMap<String, String>, key: &str) -> Option<PathBuf> {
    env.get(key)
        .map(|v| v.trim())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Inference backend configuration.
///
/// Per Amendment 003, **Dreadnought** is the mandatory production generative
/// inference engine. No GPU device IDs or model paths are hardcoded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceConfig {
    /// Mandatory inference engine identifier (`"dreadnought"`).
    pub engine: String,
    /// Optional path to Dreadnought workspace or socket/binary, resolved at runtime.
    pub dreadnought_endpoint: Option<String>,
    /// Optional model identifier or relative path within `$CLARA_DATA_HOME/models`.
    pub default_model: Option<String>,
    /// Optional draft model for speculative decoding (when supported by target & engine).
    #[serde(default)]
    pub draft_model: Option<String>,
    /// Enable speculative decoding when `draft_model` is configured.
    #[serde(default)]
    pub spec_enabled: bool,
    /// Speculative draft tree depth (`1..=7`, default `2`).
    #[serde(default = "default_spec_depth")]
    pub spec_depth: usize,
    /// Maximum concurrent inference requests queued by the supervisor.
    pub max_queued_requests: usize,
}

const fn default_spec_depth() -> usize {
    2
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            engine: "dreadnought".to_string(),
            dreadnought_endpoint: None,
            default_model: Some("Qwen3.8-27B-UD-IQ3_XXS.gguf".to_string()),
            draft_model: None,
            spec_enabled: false,
            spec_depth: default_spec_depth(),
            max_queued_requests: 16,
        }
    }
}

/// Hard technical resource and safety limits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceLimits {
    /// Maximum idle tick interval in milliseconds when no work is queued.
    pub idle_tick_ms: u64,
    /// Whether paid external APIs are permitted (must remain `false` unless explicitly approved).
    pub allow_paid_apis: bool,
    /// Maximum memory budget in MiB for the supervisor process (0 = advisory/unbounded).
    pub max_ram_mib: u64,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            idle_tick_ms: 1000,
            allow_paid_apis: false,
            max_ram_mib: 4096,
        }
    }
}

/// Top-level Clara OS configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaraConfig {
    /// Executive persona name (single persona: Clara Pennington).
    pub persona_name: String,
    /// Inference configuration (Dreadnought mandatory).
    pub inference: InferenceConfig,
    /// Resource and safety limits.
    pub limits: ResourceLimits,
    /// Resolved paths (populated at load time, not required in TOML).
    #[serde(skip)]
    pub paths: Option<ClaraPaths>,
}

impl Default for ClaraConfig {
    fn default() -> Self {
        Self {
            persona_name: "Clara Pennington".to_string(),
            inference: InferenceConfig::default(),
            limits: ResourceLimits::default(),
            paths: None,
        }
    }
}

impl ClaraConfig {
    /// Load configuration from `paths.config_file` if present, or return defaults.
    pub fn load_or_default(paths: ClaraPaths) -> Result<Self> {
        let mut cfg = if paths.config_file.exists() {
            let raw = fs::read_to_string(&paths.config_file).map_err(|source| ClaraError::Io {
                path: paths.config_file.display().to_string(),
                source,
            })?;
            toml::from_str::<Self>(&raw)?
        } else {
            Self::default()
        };
        cfg.validate()?;
        cfg.paths = Some(paths);
        Ok(cfg)
    }

    /// Persist the configuration to `path` as TOML.
    pub fn save_to(&self, path: &Path) -> Result<()> {
        let serialized = toml::to_string_pretty(self)?;
        fs::write(path, serialized).map_err(|source| ClaraError::Io {
            path: path.display().to_string(),
            source,
        })
    }

    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.persona_name.trim().is_empty() {
            return Err(ClaraError::InvalidConfig(
                "persona_name cannot be empty".to_string(),
            ));
        }
        if self.inference.engine != "dreadnought" {
            return Err(ClaraError::InvalidConfig(format!(
                "inference.engine must be 'dreadnought' per Amendment 003, got '{}'",
                self.inference.engine
            )));
        }
        if self.limits.allow_paid_apis {
            return Err(ClaraError::InvalidConfig(
                "limits.allow_paid_apis cannot be enabled without explicit authorization"
                    .to_string(),
            ));
        }
        if self.limits.idle_tick_ms == 0 {
            return Err(ClaraError::InvalidConfig(
                "limits.idle_tick_ms must be > 0".to_string(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn resolves_three_portable_locations_including_spaces_and_unicode() {
        let locations = [
            "plain-install",
            "install with spaces",
            "install-üñîçødé-日本語",
        ];

        for loc in locations {
            let tmp = TempDir::new().unwrap();
            let base = tmp.path().join(loc);
            let mut env = BTreeMap::new();
            env.insert(
                "CLARA_CONFIG_HOME".to_string(),
                base.join("cfg").display().to_string(),
            );
            env.insert(
                "CLARA_DATA_HOME".to_string(),
                base.join("data").display().to_string(),
            );
            env.insert(
                "CLARA_STATE_HOME".to_string(),
                base.join("state").display().to_string(),
            );
            env.insert(
                "CLARA_CACHE_HOME".to_string(),
                base.join("cache").display().to_string(),
            );

            let paths = ClaraPaths::resolve_with_env(&env).unwrap();
            paths.ensure_dirs().unwrap();
            assert!(paths.config_dir.exists());
            assert!(paths.data_dir.exists());
            assert!(paths.state_dir.exists());
            assert!(paths.cache_dir.exists());

            let cfg = ClaraConfig::load_or_default(paths.clone()).unwrap();
            cfg.save_to(&paths.config_file).unwrap();
            let reloaded = ClaraConfig::load_or_default(paths).unwrap();
            assert_eq!(reloaded.persona_name, "Clara Pennington");
            assert_eq!(reloaded.inference.engine, "dreadnought");
        }
    }

    #[test]
    fn rejects_non_dreadnought_engine() {
        let mut cfg = ClaraConfig::default();
        cfg.inference.engine = "llama.cpp".to_string();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_paid_apis_by_default() {
        let mut cfg = ClaraConfig::default();
        cfg.limits.allow_paid_apis = true;
        assert!(cfg.validate().is_err());
    }
}
