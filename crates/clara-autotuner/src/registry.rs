//! Registry of every tunable setting across Clara OS.

use std::collections::BTreeMap;

use clara_cognition::CognitiveBudget;
use clara_core::{AutonomyConfig, ClaraConfig, InferenceConfig, ResourceLimits};
use clara_inference::{DreadnoughtConfig, LlamaCppConfig, MiniVllmConfig};
use clara_sandbox::SandboxPolicy;
use serde::{Deserialize, Serialize};

use crate::error::{AutotunerError, Result};

/// Concrete typed value for a tunable setting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SettingValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    OptionalInt(Option<i64>),
}

impl SettingValue {
    /// Parse a string into a value matching `domain`.
    pub fn parse_for_domain(key: &str, raw: &str, domain: &SettingDomain) -> Result<Self> {
        let trimmed = raw.trim();
        let val = match domain {
            SettingDomain::Bool => {
                let b = trimmed
                    .parse::<bool>()
                    .map_err(|_| AutotunerError::InvalidValue {
                        key: key.to_string(),
                        reason: format!("expected true/false, got '{trimmed}'"),
                    })?;
                Self::Bool(b)
            }
            SettingDomain::IntRange { .. } => {
                let n = trimmed
                    .parse::<i64>()
                    .map_err(|_| AutotunerError::InvalidValue {
                        key: key.to_string(),
                        reason: format!("expected integer, got '{trimmed}'"),
                    })?;
                Self::Int(n)
            }
            SettingDomain::FloatRange { .. } => {
                let f = trimmed
                    .parse::<f64>()
                    .map_err(|_| AutotunerError::InvalidValue {
                        key: key.to_string(),
                        reason: format!("expected float, got '{trimmed}'"),
                    })?;
                Self::Float(f)
            }
            SettingDomain::Enum { .. } => Self::Str(trimmed.to_string()),
            SettingDomain::OptionalInt { .. } => {
                if trimmed.eq_ignore_ascii_case("none") || trimmed.is_empty() {
                    Self::OptionalInt(None)
                } else {
                    let n = trimmed
                        .parse::<i64>()
                        .map_err(|_| AutotunerError::InvalidValue {
                            key: key.to_string(),
                            reason: format!("expected integer or 'none', got '{trimmed}'"),
                        })?;
                    Self::OptionalInt(Some(n))
                }
            }
        };
        domain.validate(key, &val)?;
        Ok(val)
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) | Self::OptionalInt(Some(n)) => Some(*n),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_i64().and_then(|n| usize::try_from(n).ok())
    }

    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        self.as_i64().and_then(|n| u64::try_from(n).ok())
    }

    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            #[allow(clippy::cast_precision_loss)]
            Self::Int(n) => Some(*n as f64),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Valid domain / search space for a tunable setting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SettingDomain {
    Bool,
    IntRange { min: i64, max: i64, step: i64 },
    FloatRange { min: f64, max: f64, step: f64 },
    Enum { options: Vec<String> },
    OptionalInt { min: i64, max: i64, step: i64 },
}

impl SettingDomain {
    /// Validate that `val` conforms to this domain.
    pub fn validate(&self, key: &str, val: &SettingValue) -> Result<()> {
        match (self, val) {
            (Self::Bool, SettingValue::Bool(_))
            | (Self::OptionalInt { .. }, SettingValue::OptionalInt(None)) => Ok(()),
            (Self::IntRange { min, max, .. }, SettingValue::Int(n))
            | (
                Self::OptionalInt { min, max, .. },
                SettingValue::OptionalInt(Some(n)) | SettingValue::Int(n),
            ) => {
                if (*min..=*max).contains(n) {
                    Ok(())
                } else {
                    Err(AutotunerError::InvalidValue {
                        key: key.to_string(),
                        reason: format!("{n} out of range [{min}, {max}]"),
                    })
                }
            }
            (Self::FloatRange { min, max, .. }, SettingValue::Float(f)) => {
                if f.is_finite() && *f >= *min && *f <= *max {
                    Ok(())
                } else {
                    Err(AutotunerError::InvalidValue {
                        key: key.to_string(),
                        reason: format!("{f} out of range [{min}, {max}]"),
                    })
                }
            }
            (Self::Enum { options: allowed }, SettingValue::Str(s)) => {
                if allowed.iter().any(|a| a == s) {
                    Ok(())
                } else {
                    Err(AutotunerError::InvalidValue {
                        key: key.to_string(),
                        reason: format!("'{s}' not in {allowed:?}"),
                    })
                }
            }
            _ => Err(AutotunerError::InvalidValue {
                key: key.to_string(),
                reason: "type mismatch for setting domain".to_string(),
            }),
        }
    }

    /// Generate candidate neighbor values for coordinate search.
    #[must_use]
    pub fn neighbors(&self, current: &SettingValue) -> Vec<SettingValue> {
        match (self, current) {
            (Self::Bool, SettingValue::Bool(b)) => vec![SettingValue::Bool(!b)],
            (Self::IntRange { min, max, step }, SettingValue::Int(n)) => {
                let mut out = Vec::new();
                if *n - *step >= *min {
                    out.push(SettingValue::Int(*n - *step));
                }
                if *n + *step <= *max {
                    out.push(SettingValue::Int(*n + *step));
                }
                out
            }
            (Self::FloatRange { min, max, step }, SettingValue::Float(f)) => {
                let mut out = Vec::new();
                if *f - *step >= *min - 1e-9 {
                    out.push(SettingValue::Float((*f - *step).max(*min)));
                }
                if *f + *step <= *max + 1e-9 {
                    out.push(SettingValue::Float((*f + *step).min(*max)));
                }
                out
            }
            (Self::Enum { options: opts }, SettingValue::Str(cur)) => opts
                .iter()
                .filter(|o| *o != cur)
                .cloned()
                .map(SettingValue::Str)
                .collect(),
            (Self::OptionalInt { min, max, .. }, SettingValue::OptionalInt(None)) => vec![
                SettingValue::OptionalInt(Some(*min)),
                SettingValue::OptionalInt(Some((*min + *max) / 2)),
            ],
            (
                Self::OptionalInt { min, max, step },
                SettingValue::OptionalInt(Some(n)) | SettingValue::Int(n),
            ) => {
                let mut out = vec![SettingValue::OptionalInt(None)];
                if *n - *step >= *min {
                    out.push(SettingValue::OptionalInt(Some(*n - *step)));
                }
                if *n + *step <= *max {
                    out.push(SettingValue::OptionalInt(Some(*n + *step)));
                }
                out
            }
            _ => Vec::new(),
        }
    }
}

/// Descriptor for a single addressable tunable setting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TunableSetting {
    pub key: String,
    pub subsystem: String,
    pub description: String,
    pub domain: SettingDomain,
    pub default_value: SettingValue,
}

/// Generation/sampling defaults addressable by the autotuner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingDefaults {
    pub chat_temperature: f32,
    pub chat_max_tokens: usize,
}

impl Default for SamplingDefaults {
    fn default() -> Self {
        Self {
            chat_temperature: 0.4,
            chat_max_tokens: 512,
        }
    }
}

/// Complete registry of all tunable settings across Clara OS.
#[derive(Debug, Clone)]
pub struct SettingRegistry {
    settings: BTreeMap<String, TunableSetting>,
}

impl Default for SettingRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl SettingRegistry {
    /// Build the canonical registry covering every tunable setting in Clara OS.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn new() -> Self {
        let mut settings = BTreeMap::new();
        let mut add = |key: &str,
                       subsystem: &str,
                       description: &str,
                       domain: SettingDomain,
                       default_value: SettingValue| {
            settings.insert(
                key.to_string(),
                TunableSetting {
                    key: key.to_string(),
                    subsystem: subsystem.to_string(),
                    description: description.to_string(),
                    domain,
                    default_value,
                },
            );
        };

        // 1. InferenceConfig (clara-core)
        add(
            "inference.engine",
            "inference",
            "Active inference backend identifier",
            SettingDomain::Enum {
                options: vec!["llama.cpp".into(), "mini-vllm".into(), "dreadnought".into()],
            },
            SettingValue::Str("llama.cpp".into()),
        );
        add(
            "inference.max_context_tokens",
            "inference",
            "Maximum context window (prompt + completion tokens)",
            SettingDomain::IntRange {
                min: 512,
                max: 65536,
                step: 1024,
            },
            SettingValue::Int(4096),
        );
        add(
            "inference.spec_enabled",
            "inference",
            "Enable speculative decoding with draft model",
            SettingDomain::Bool,
            SettingValue::Bool(true),
        );
        add(
            "inference.spec_depth",
            "inference",
            "Maximum speculative draft tokens per step",
            SettingDomain::IntRange {
                min: 1,
                max: 16,
                step: 1,
            },
            SettingValue::Int(2),
        );
        add(
            "inference.max_queued_requests",
            "inference",
            "Bounded InferenceScheduler queue capacity",
            SettingDomain::IntRange {
                min: 1,
                max: 256,
                step: 4,
            },
            SettingValue::Int(16),
        );

        // 2. LlamaCppConfig (clara-inference)
        add(
            "inference.llamacpp.n_gpu_layers",
            "llamacpp",
            "Number of layers offloaded to GPU (--n-gpu-layers)",
            SettingDomain::IntRange {
                min: 0,
                max: 99,
                step: 8,
            },
            SettingValue::Int(99),
        );
        add(
            "inference.llamacpp.parallel",
            "llamacpp",
            "Number of concurrent llama-server slots (--parallel)",
            SettingDomain::IntRange {
                min: 1,
                max: 8,
                step: 1,
            },
            SettingValue::Int(1),
        );
        add(
            "inference.llamacpp.flash_attention",
            "llamacpp",
            "Enable Flash Attention (-fa on/off)",
            SettingDomain::Bool,
            SettingValue::Bool(true),
        );
        add(
            "inference.llamacpp.kv_unified",
            "llamacpp",
            "Enable unified KV cache across slots (--kv-unified)",
            SettingDomain::Bool,
            SettingValue::Bool(false),
        );
        add(
            "inference.llamacpp.cache_type_k",
            "llamacpp",
            "KV cache key quantization (-ctk)",
            SettingDomain::Enum {
                options: vec!["f16".into(), "q8_0".into(), "q4_0".into()],
            },
            SettingValue::Str("q8_0".into()),
        );
        add(
            "inference.llamacpp.cache_type_v",
            "llamacpp",
            "KV cache value quantization (-ctv)",
            SettingDomain::Enum {
                options: vec!["f16".into(), "q8_0".into(), "q4_0".into()],
            },
            SettingValue::Str("q8_0".into()),
        );
        add(
            "inference.llamacpp.cuda_graph_opt",
            "llamacpp",
            "Enable GGML_CUDA_GRAPH_OPT=1",
            SettingDomain::Bool,
            SettingValue::Bool(true),
        );
        add(
            "inference.llamacpp.threads",
            "llamacpp",
            "Optional CPU thread count (--threads)",
            SettingDomain::OptionalInt {
                min: 1,
                max: 64,
                step: 2,
            },
            SettingValue::OptionalInt(None),
        );
        add(
            "inference.llamacpp.batch_size",
            "llamacpp",
            "Optional logical prompt batch size (--batch-size)",
            SettingDomain::OptionalInt {
                min: 128,
                max: 4096,
                step: 256,
            },
            SettingValue::OptionalInt(None),
        );
        add(
            "inference.llamacpp.ubatch_size",
            "llamacpp",
            "Optional physical micro-batch size (--ubatch-size)",
            SettingDomain::OptionalInt {
                min: 64,
                max: 2048,
                step: 128,
            },
            SettingValue::OptionalInt(None),
        );

        // 3. MiniVllmConfig (clara-inference)
        add(
            "inference.minivllm.gpu_memory_utilization",
            "minivllm",
            "mini-vLLM GPU memory utilization fraction",
            SettingDomain::FloatRange {
                min: 0.1,
                max: 0.95,
                step: 0.05,
            },
            SettingValue::Float(0.75),
        );
        add(
            "inference.minivllm.enforce_eager",
            "minivllm",
            "mini-vLLM eager execution (disable CUDA graph capture)",
            SettingDomain::Bool,
            SettingValue::Bool(true),
        );

        // 4. AutonomyConfig (clara-core / clara-governor)
        add(
            "autonomy.max_active_projects",
            "autonomy",
            "Maximum concurrently active autonomous projects",
            SettingDomain::IntRange {
                min: 1,
                max: 10,
                step: 1,
            },
            SettingValue::Int(3),
        );
        add(
            "autonomy.max_concurrent_background_inference",
            "autonomy",
            "Maximum concurrent background inference jobs",
            SettingDomain::IntRange {
                min: 1,
                max: 4,
                step: 1,
            },
            SettingValue::Int(1),
        );
        add(
            "autonomy.inactivity_eligibility_secs",
            "autonomy",
            "User inactivity seconds before background inference starts",
            SettingDomain::IntRange {
                min: 10,
                max: 3600,
                step: 30,
            },
            SettingValue::Int(60),
        );
        add(
            "autonomy.background_cycle_interval_secs",
            "autonomy",
            "Cooldown seconds between background inference cycles",
            SettingDomain::IntRange {
                min: 30,
                max: 3600,
                step: 60,
            },
            SettingValue::Int(300),
        );
        add(
            "autonomy.per_item_max_tokens",
            "autonomy",
            "Token budget per autonomous work item",
            SettingDomain::IntRange {
                min: 64,
                max: 4096,
                step: 128,
            },
            SettingValue::Int(512),
        );
        add(
            "autonomy.per_item_timeout_secs",
            "autonomy",
            "Time budget in seconds per autonomous work item",
            SettingDomain::IntRange {
                min: 15,
                max: 600,
                step: 30,
            },
            SettingValue::Int(120),
        );
        add(
            "autonomy.per_item_max_tools",
            "autonomy",
            "Tool-call budget per autonomous work item",
            SettingDomain::IntRange {
                min: 1,
                max: 32,
                step: 2,
            },
            SettingValue::Int(8),
        );

        // 5. ResourceLimits (clara-core / clara-supervisor)
        add(
            "limits.idle_tick_ms",
            "limits",
            "Supervisor idle tick interval in milliseconds",
            SettingDomain::IntRange {
                min: 100,
                max: 10000,
                step: 250,
            },
            SettingValue::Int(1000),
        );
        add(
            "limits.max_ram_mib",
            "limits",
            "Advisory maximum RAM budget in MiB",
            SettingDomain::IntRange {
                min: 512,
                max: 65536,
                step: 512,
            },
            SettingValue::Int(4096),
        );

        // 6. CognitiveBudget (clara-cognition)
        add(
            "cognition.max_cycles_per_hour",
            "cognition",
            "Maximum cognitive reasoning cycles per hour",
            SettingDomain::IntRange {
                min: 1,
                max: 120,
                step: 5,
            },
            SettingValue::Int(12),
        );
        add(
            "cognition.max_tokens_per_hour",
            "cognition",
            "Maximum cognitive tokens per hour",
            SettingDomain::IntRange {
                min: 512,
                max: 100_000,
                step: 1024,
            },
            SettingValue::Int(8192),
        );
        add(
            "cognition.max_consecutive_noops",
            "cognition",
            "Consecutive no-op decisions before idle backoff",
            SettingDomain::IntRange {
                min: 1,
                max: 16,
                step: 1,
            },
            SettingValue::Int(3),
        );

        // 7. SandboxPolicy (clara-sandbox)
        add(
            "sandbox.max_wall_time_ms",
            "sandbox",
            "Maximum wall-clock runtime per sandbox invocation (ms)",
            SettingDomain::IntRange {
                min: 1000,
                max: 120_000,
                step: 5000,
            },
            SettingValue::Int(10_000),
        );
        add(
            "sandbox.max_output_bytes",
            "sandbox",
            "Maximum captured stdout/stderr bytes per sandbox invocation",
            SettingDomain::IntRange {
                min: 4096,
                max: 1_048_576,
                step: 16384,
            },
            SettingValue::Int(65_536),
        );
        add(
            "sandbox.max_memory_bytes",
            "sandbox",
            "Optional virtual memory cap for sandboxed commands (bytes)",
            SettingDomain::OptionalInt {
                min: 64 * 1024 * 1024,
                max: 4 * 1024 * 1024 * 1024,
                step: 128 * 1024 * 1024,
            },
            SettingValue::OptionalInt(Some(512 * 1024 * 1024)),
        );
        add(
            "sandbox.max_cpu_seconds",
            "sandbox",
            "Optional CPU time cap for sandboxed commands (seconds)",
            SettingDomain::OptionalInt {
                min: 1,
                max: 300,
                step: 10,
            },
            SettingValue::OptionalInt(Some(30)),
        );
        add(
            "sandbox.max_pids",
            "sandbox",
            "Optional process/thread cap for sandboxed commands",
            SettingDomain::OptionalInt {
                min: 8,
                max: 512,
                step: 16,
            },
            SettingValue::OptionalInt(Some(64)),
        );

        // 8. SamplingDefaults
        add(
            "sampling.chat_temperature",
            "sampling",
            "Default chat sampling temperature",
            SettingDomain::FloatRange {
                min: 0.0,
                max: 1.5,
                step: 0.1,
            },
            SettingValue::Float(0.4),
        );
        add(
            "sampling.chat_max_tokens",
            "sampling",
            "Default chat max completion tokens",
            SettingDomain::IntRange {
                min: 64,
                max: 4096,
                step: 128,
            },
            SettingValue::Int(512),
        );

        Self { settings }
    }

    /// List all registered tunable settings in deterministic key order.
    #[must_use]
    pub fn list(&self) -> Vec<&TunableSetting> {
        self.settings.values().collect()
    }

    /// Look up a setting descriptor by canonical dotted key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&TunableSetting> {
        self.settings.get(key)
    }

    /// Validate a key and value against the registry domain.
    pub fn validate(&self, key: &str, value: &SettingValue) -> Result<()> {
        let def = self
            .settings
            .get(key)
            .ok_or_else(|| AutotunerError::UnknownSetting(key.to_string()))?;
        def.domain.validate(key, value)
    }

    /// Parse a string `"key=value"` or `(key, raw_value)` into a validated `(String, SettingValue)`.
    pub fn parse_assignment(&self, key: &str, raw_val: &str) -> Result<SettingValue> {
        let def = self
            .settings
            .get(key)
            .ok_or_else(|| AutotunerError::UnknownSetting(key.to_string()))?;
        SettingValue::parse_for_domain(key, raw_val, &def.domain)
    }
}

/// Snapshot of all addressable settings, convertible to/from live Clara OS configs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunableSnapshot {
    pub values: BTreeMap<String, SettingValue>,
}

impl TunableSnapshot {
    /// Capture current values from `ClaraConfig`, `LlamaCppConfig`, `CognitiveBudget`, `SandboxPolicy`, and `SamplingDefaults`.
    #[must_use]
    #[allow(clippy::cast_possible_wrap, clippy::too_many_lines)]
    pub fn from_configs(
        core: &ClaraConfig,
        llamacpp: &LlamaCppConfig,
        minivllm: Option<&MiniVllmConfig>,
        budget: &CognitiveBudget,
        sandbox: &SandboxPolicy,
        sampling: &SamplingDefaults,
    ) -> Self {
        let registry = SettingRegistry::new();
        let mut values: BTreeMap<String, SettingValue> = registry
            .list()
            .into_iter()
            .map(|s| (s.key.clone(), s.default_value.clone()))
            .collect();

        // InferenceConfig
        values.insert(
            "inference.engine".into(),
            SettingValue::Str(core.inference.engine.clone()),
        );
        values.insert(
            "inference.max_context_tokens".into(),
            SettingValue::Int(core.inference.max_context_tokens as i64),
        );
        values.insert(
            "inference.spec_enabled".into(),
            SettingValue::Bool(core.inference.spec_enabled),
        );
        values.insert(
            "inference.spec_depth".into(),
            SettingValue::Int(core.inference.spec_depth as i64),
        );
        values.insert(
            "inference.max_queued_requests".into(),
            SettingValue::Int(core.inference.max_queued_requests as i64),
        );

        // LlamaCppConfig
        values.insert(
            "inference.llamacpp.n_gpu_layers".into(),
            SettingValue::Int(i64::from(llamacpp.n_gpu_layers)),
        );
        values.insert(
            "inference.llamacpp.parallel".into(),
            SettingValue::Int(llamacpp.parallel as i64),
        );
        values.insert(
            "inference.llamacpp.flash_attention".into(),
            SettingValue::Bool(llamacpp.flash_attention),
        );
        values.insert(
            "inference.llamacpp.kv_unified".into(),
            SettingValue::Bool(llamacpp.kv_unified),
        );
        values.insert(
            "inference.llamacpp.cache_type_k".into(),
            SettingValue::Str(llamacpp.cache_type_k.clone()),
        );
        values.insert(
            "inference.llamacpp.cache_type_v".into(),
            SettingValue::Str(llamacpp.cache_type_v.clone()),
        );
        values.insert(
            "inference.llamacpp.cuda_graph_opt".into(),
            SettingValue::Bool(llamacpp.cuda_graph_opt),
        );
        values.insert(
            "inference.llamacpp.threads".into(),
            SettingValue::OptionalInt(llamacpp.threads.map(|v| v as i64)),
        );
        values.insert(
            "inference.llamacpp.batch_size".into(),
            SettingValue::OptionalInt(llamacpp.batch_size.map(|v| v as i64)),
        );
        values.insert(
            "inference.llamacpp.ubatch_size".into(),
            SettingValue::OptionalInt(llamacpp.ubatch_size.map(|v| v as i64)),
        );

        if let Some(mv) = minivllm {
            values.insert(
                "inference.minivllm.gpu_memory_utilization".into(),
                SettingValue::Float(f64::from(mv.gpu_memory_utilization)),
            );
            values.insert(
                "inference.minivllm.enforce_eager".into(),
                SettingValue::Bool(mv.enforce_eager),
            );
        }

        // AutonomyConfig
        values.insert(
            "autonomy.max_active_projects".into(),
            SettingValue::Int(core.autonomy.max_active_projects as i64),
        );
        values.insert(
            "autonomy.max_concurrent_background_inference".into(),
            SettingValue::Int(core.autonomy.max_concurrent_background_inference as i64),
        );
        values.insert(
            "autonomy.inactivity_eligibility_secs".into(),
            SettingValue::Int(core.autonomy.inactivity_eligibility_secs as i64),
        );
        values.insert(
            "autonomy.background_cycle_interval_secs".into(),
            SettingValue::Int(core.autonomy.background_cycle_interval_secs as i64),
        );
        values.insert(
            "autonomy.per_item_max_tokens".into(),
            SettingValue::Int(core.autonomy.per_item_max_tokens as i64),
        );
        values.insert(
            "autonomy.per_item_timeout_secs".into(),
            SettingValue::Int(core.autonomy.per_item_timeout_secs as i64),
        );
        values.insert(
            "autonomy.per_item_max_tools".into(),
            SettingValue::Int(core.autonomy.per_item_max_tools as i64),
        );

        // ResourceLimits
        values.insert(
            "limits.idle_tick_ms".into(),
            SettingValue::Int(core.limits.idle_tick_ms as i64),
        );
        values.insert(
            "limits.max_ram_mib".into(),
            SettingValue::Int(core.limits.max_ram_mib as i64),
        );

        // CognitiveBudget
        values.insert(
            "cognition.max_cycles_per_hour".into(),
            SettingValue::Int(budget.max_cycles_per_hour as i64),
        );
        values.insert(
            "cognition.max_tokens_per_hour".into(),
            SettingValue::Int(budget.max_tokens_per_hour as i64),
        );
        values.insert(
            "cognition.max_consecutive_noops".into(),
            SettingValue::Int(budget.max_consecutive_noops as i64),
        );

        // SandboxPolicy
        values.insert(
            "sandbox.max_wall_time_ms".into(),
            SettingValue::Int(i64::try_from(sandbox.max_wall_time.as_millis()).unwrap_or(i64::MAX)),
        );
        values.insert(
            "sandbox.max_output_bytes".into(),
            SettingValue::Int(sandbox.max_output_bytes as i64),
        );
        values.insert(
            "sandbox.max_memory_bytes".into(),
            SettingValue::OptionalInt(sandbox.max_memory_bytes.map(|v| v as i64)),
        );
        values.insert(
            "sandbox.max_cpu_seconds".into(),
            SettingValue::OptionalInt(sandbox.max_cpu_seconds.map(|v| v as i64)),
        );
        values.insert(
            "sandbox.max_pids".into(),
            SettingValue::OptionalInt(sandbox.max_pids.map(|v| v as i64)),
        );

        // SamplingDefaults
        values.insert(
            "sampling.chat_temperature".into(),
            SettingValue::Float(f64::from(sampling.chat_temperature)),
        );
        values.insert(
            "sampling.chat_max_tokens".into(),
            SettingValue::Int(sampling.chat_max_tokens as i64),
        );

        Self { values }
    }

    /// Set a single tunable setting after validating against `registry`.
    pub fn set(
        &mut self,
        registry: &SettingRegistry,
        key: &str,
        value: SettingValue,
    ) -> Result<()> {
        registry.validate(key, &value)?;
        self.values.insert(key.to_string(), value);
        Ok(())
    }

    /// Apply this snapshot back onto `ClaraConfig` (never modifies `allow_paid_apis` or governor rules).
    pub fn apply_to_core_config(&self, core: &mut ClaraConfig) {
        self.apply_to_inference_config(&mut core.inference);
        self.apply_to_autonomy_config(&mut core.autonomy);
        self.apply_to_resource_limits(&mut core.limits);
    }

    pub fn apply_to_inference_config(&self, inf: &mut InferenceConfig) {
        if let Some(s) = self
            .values
            .get("inference.engine")
            .and_then(SettingValue::as_str)
        {
            inf.engine = s.to_string();
        }
        if let Some(v) = self
            .values
            .get("inference.max_context_tokens")
            .and_then(SettingValue::as_usize)
        {
            inf.max_context_tokens = v;
        }
        if let Some(b) = self
            .values
            .get("inference.spec_enabled")
            .and_then(SettingValue::as_bool)
        {
            inf.spec_enabled = b;
        }
        if let Some(v) = self
            .values
            .get("inference.spec_depth")
            .and_then(SettingValue::as_usize)
        {
            inf.spec_depth = v;
        }
        if let Some(v) = self
            .values
            .get("inference.max_queued_requests")
            .and_then(SettingValue::as_usize)
        {
            inf.max_queued_requests = v;
        }
    }

    pub fn apply_to_autonomy_config(&self, aut: &mut AutonomyConfig) {
        if let Some(v) = self
            .values
            .get("autonomy.max_active_projects")
            .and_then(SettingValue::as_usize)
        {
            aut.max_active_projects = v;
        }
        if let Some(v) = self
            .values
            .get("autonomy.max_concurrent_background_inference")
            .and_then(SettingValue::as_usize)
        {
            aut.max_concurrent_background_inference = v;
        }
        if let Some(v) = self
            .values
            .get("autonomy.inactivity_eligibility_secs")
            .and_then(SettingValue::as_u64)
        {
            aut.inactivity_eligibility_secs = v;
        }
        if let Some(v) = self
            .values
            .get("autonomy.background_cycle_interval_secs")
            .and_then(SettingValue::as_u64)
        {
            aut.background_cycle_interval_secs = v;
        }
        if let Some(v) = self
            .values
            .get("autonomy.per_item_max_tokens")
            .and_then(SettingValue::as_usize)
        {
            aut.per_item_max_tokens = v;
        }
        if let Some(v) = self
            .values
            .get("autonomy.per_item_timeout_secs")
            .and_then(SettingValue::as_u64)
        {
            aut.per_item_timeout_secs = v;
        }
        if let Some(v) = self
            .values
            .get("autonomy.per_item_max_tools")
            .and_then(SettingValue::as_usize)
        {
            aut.per_item_max_tools = v;
        }
    }

    pub fn apply_to_resource_limits(&self, limits: &mut ResourceLimits) {
        if let Some(v) = self
            .values
            .get("limits.idle_tick_ms")
            .and_then(SettingValue::as_u64)
        {
            limits.idle_tick_ms = v;
        }
        if let Some(v) = self
            .values
            .get("limits.max_ram_mib")
            .and_then(SettingValue::as_u64)
        {
            limits.max_ram_mib = v;
        }
    }

    pub fn apply_to_llamacpp_config(&self, cfg: &mut LlamaCppConfig) {
        if let Some(v) = self
            .values
            .get("inference.max_context_tokens")
            .and_then(SettingValue::as_usize)
        {
            cfg.max_ctx = v;
        }
        if let Some(b) = self
            .values
            .get("inference.spec_enabled")
            .and_then(SettingValue::as_bool)
        {
            cfg.spec_enabled = b;
        }
        if let Some(v) = self
            .values
            .get("inference.spec_depth")
            .and_then(SettingValue::as_usize)
        {
            cfg.spec_depth = v;
        }
        if let Some(v) = self
            .values
            .get("inference.llamacpp.n_gpu_layers")
            .and_then(SettingValue::as_i64)
            .and_then(|n| i32::try_from(n).ok())
        {
            cfg.n_gpu_layers = v;
        }
        if let Some(v) = self
            .values
            .get("inference.llamacpp.parallel")
            .and_then(SettingValue::as_usize)
        {
            cfg.parallel = v;
        }
        if let Some(b) = self
            .values
            .get("inference.llamacpp.flash_attention")
            .and_then(SettingValue::as_bool)
        {
            cfg.flash_attention = b;
        }
        if let Some(b) = self
            .values
            .get("inference.llamacpp.kv_unified")
            .and_then(SettingValue::as_bool)
        {
            cfg.kv_unified = b;
        }
        if let Some(s) = self
            .values
            .get("inference.llamacpp.cache_type_k")
            .and_then(SettingValue::as_str)
        {
            cfg.cache_type_k = s.to_string();
        }
        if let Some(s) = self
            .values
            .get("inference.llamacpp.cache_type_v")
            .and_then(SettingValue::as_str)
        {
            cfg.cache_type_v = s.to_string();
        }
        if let Some(b) = self
            .values
            .get("inference.llamacpp.cuda_graph_opt")
            .and_then(SettingValue::as_bool)
        {
            cfg.cuda_graph_opt = b;
        }
        if let Some(val) = self.values.get("inference.llamacpp.threads") {
            apply_optional_usize(val, &mut cfg.threads);
        }
        if let Some(val) = self.values.get("inference.llamacpp.batch_size") {
            apply_optional_usize(val, &mut cfg.batch_size);
        }
        if let Some(val) = self.values.get("inference.llamacpp.ubatch_size") {
            apply_optional_usize(val, &mut cfg.ubatch_size);
        }
    }

    pub fn apply_to_minivllm_config(&self, cfg: &mut MiniVllmConfig) {
        if let Some(v) = self
            .values
            .get("inference.max_context_tokens")
            .and_then(SettingValue::as_usize)
        {
            cfg.max_ctx = v;
        }
        if let Some(f) = self
            .values
            .get("inference.minivllm.gpu_memory_utilization")
            .and_then(SettingValue::as_f64)
        {
            #[allow(clippy::cast_possible_truncation)]
            {
                cfg.gpu_memory_utilization = f as f32;
            }
        }
        if let Some(b) = self
            .values
            .get("inference.minivllm.enforce_eager")
            .and_then(SettingValue::as_bool)
        {
            cfg.enforce_eager = b;
        }
    }

    pub fn apply_to_dreadnought_config(&self, cfg: &mut DreadnoughtConfig) {
        if let Some(v) = self
            .values
            .get("inference.max_context_tokens")
            .and_then(SettingValue::as_usize)
        {
            cfg.max_ctx = v;
        }
        if let Some(b) = self
            .values
            .get("inference.spec_enabled")
            .and_then(SettingValue::as_bool)
        {
            cfg.spec_enabled = b;
        }
        if let Some(v) = self
            .values
            .get("inference.spec_depth")
            .and_then(SettingValue::as_usize)
        {
            cfg.spec_depth = v;
        }
    }

    pub fn apply_to_cognitive_budget(&self, budget: &mut CognitiveBudget) {
        if let Some(v) = self
            .values
            .get("cognition.max_cycles_per_hour")
            .and_then(SettingValue::as_usize)
        {
            budget.max_cycles_per_hour = v;
        }
        if let Some(v) = self
            .values
            .get("cognition.max_tokens_per_hour")
            .and_then(SettingValue::as_usize)
        {
            budget.max_tokens_per_hour = v;
        }
        if let Some(v) = self
            .values
            .get("cognition.max_consecutive_noops")
            .and_then(SettingValue::as_usize)
        {
            budget.max_consecutive_noops = v;
        }
    }

    pub fn apply_to_sandbox_policy(&self, policy: &mut SandboxPolicy) {
        if let Some(ms) = self
            .values
            .get("sandbox.max_wall_time_ms")
            .and_then(SettingValue::as_u64)
        {
            policy.max_wall_time = std::time::Duration::from_millis(ms);
        }
        if let Some(b) = self
            .values
            .get("sandbox.max_output_bytes")
            .and_then(SettingValue::as_usize)
        {
            policy.max_output_bytes = b;
        }
        if let Some(val) = self.values.get("sandbox.max_memory_bytes") {
            apply_optional_u64(val, &mut policy.max_memory_bytes);
        }
        if let Some(val) = self.values.get("sandbox.max_cpu_seconds") {
            apply_optional_u64(val, &mut policy.max_cpu_seconds);
        }
        if let Some(val) = self.values.get("sandbox.max_pids") {
            apply_optional_u64(val, &mut policy.max_pids);
        }
    }

    pub fn apply_to_sampling_defaults(&self, sampling: &mut SamplingDefaults) {
        if let Some(f) = self
            .values
            .get("sampling.chat_temperature")
            .and_then(SettingValue::as_f64)
        {
            #[allow(clippy::cast_possible_truncation)]
            {
                sampling.chat_temperature = f as f32;
            }
        }
        if let Some(v) = self
            .values
            .get("sampling.chat_max_tokens")
            .and_then(SettingValue::as_usize)
        {
            sampling.chat_max_tokens = v;
        }
    }
}

fn apply_optional_usize(val: &SettingValue, target: &mut Option<usize>) {
    match val {
        SettingValue::OptionalInt(None) => *target = None,
        SettingValue::OptionalInt(Some(_)) | SettingValue::Int(_) => *target = val.as_usize(),
        _ => {}
    }
}

fn apply_optional_u64(val: &SettingValue, target: &mut Option<u64>) {
    match val {
        SettingValue::OptionalInt(None) => *target = None,
        SettingValue::OptionalInt(Some(_)) | SettingValue::Int(_) => *target = val.as_u64(),
        _ => {}
    }
}
