//! Multi-objective autotuner engine for Clara OS.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use clara_core::ClaraConfig;
use clara_governor::GovernorStore;
use clara_inference::{
    ChatMessage, GenerateRequest, InferencePriority, LlamaCppBackend, LlamaCppConfig,
};
use tokio::sync::watch;

use crate::error::Result;
use crate::registry::{SettingRegistry, TunableSnapshot};
use crate::store::{AutotunerStore, TrialMetrics, TrialRecord, TrialStatus};

/// Weights for multi-objective trial scoring.
#[derive(Debug, Clone, Copy)]
pub struct ObjectiveWeights {
    pub decode_tps_weight: f64,
    pub ttft_ms_penalty: f64,
    pub vram_mib_penalty: f64,
}

impl Default for ObjectiveWeights {
    fn default() -> Self {
        Self {
            decode_tps_weight: 10.0,
            ttft_ms_penalty: 0.05,
            vram_mib_penalty: 0.002,
        }
    }
}

impl ObjectiveWeights {
    /// Compute scalar score (higher is better). Failed trials receive `-1e9`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn score(&self, m: &TrialMetrics) -> f64 {
        if !m.succeeded {
            return -1_000_000_000.0;
        }
        let vram_pen = m
            .vram_used_mib
            .map_or(0.0, |v| (v as f64) * self.vram_mib_penalty);
        m.decode_tps * self.decode_tps_weight - m.ttft_ms * self.ttft_ms_penalty - vram_pen
    }
}

/// Abstract trial evaluator (implemented by `LlamaCppTrialEvaluator` for live GPU tuning
/// and deterministic evaluators in unit tests).
pub trait TrialEvaluator: Send + Sync {
    fn evaluate<'a>(
        &'a self,
        snapshot: &'a TunableSnapshot,
    ) -> Pin<Box<dyn Future<Output = Result<TrialMetrics>> + Send + 'a>>;
}

/// Live `llama-server` trial evaluator that launches an isolated server per candidate,
/// runs a short deterministic prompt, captures VRAM/RSS, and cleanly unloads.
pub struct LlamaCppTrialEvaluator {
    pub base_config: LlamaCppConfig,
    pub state_root: std::path::PathBuf,
    pub prompt: String,
    pub max_tokens: usize,
}

impl TrialEvaluator for LlamaCppTrialEvaluator {
    fn evaluate<'a>(
        &'a self,
        snapshot: &'a TunableSnapshot,
    ) -> Pin<Box<dyn Future<Output = Result<TrialMetrics>> + Send + 'a>> {
        Box::pin(async move {
            let mut cfg = LlamaCppConfig::isolated(
                &self.state_root,
                self.base_config.model.clone(),
                self.base_config.max_ctx,
            )?;
            cfg.draft_model.clone_from(&self.base_config.draft_model);
            cfg.startup_timeout = self.base_config.startup_timeout;
            snapshot.apply_to_llamacpp_config(&mut cfg);

            let backend = LlamaCppBackend::new(cfg);
            let cold_load_ms = match backend.start().await {
                Ok(ms) => ms,
                Err(e) => {
                    let _ = backend.unload().await;
                    return Ok(TrialMetrics {
                        succeeded: false,
                        error: Some(e.to_string()),
                        ..TrialMetrics::default()
                    });
                }
            };

            let (_tx, rx) = watch::channel(false);
            let req = GenerateRequest {
                model: "default".to_string(),
                messages: vec![ChatMessage::user(&self.prompt)],
                max_tokens: self.max_tokens,
                temperature: 0.0,
                stop_token_ids: Vec::new(),
                priority: InferencePriority::Background,
                timeout: Duration::from_secs(120),
            };
            let res = backend.generate(&req, rx).await;
            let mem = backend.memory_telemetry().await;
            let _ = backend.unload().await;

            match res {
                Ok(resp) => Ok(TrialMetrics {
                    decode_tps: resp.decode_tps,
                    ttft_ms: resp.ttft_ms,
                    cold_load_ms,
                    vram_used_mib: mem.gpu_vram_used_mib,
                    rss_kib: mem.process_rss_kib,
                    succeeded: true,
                    error: None,
                }),
                Err(e) => Ok(TrialMetrics {
                    cold_load_ms,
                    vram_used_mib: mem.gpu_vram_used_mib,
                    rss_kib: mem.process_rss_kib,
                    succeeded: false,
                    error: Some(e.to_string()),
                    ..TrialMetrics::default()
                }),
            }
        })
    }
}

/// Coordinate-search autotuner engine over all settings in [`SettingRegistry`].
pub struct AutotunerEngine {
    registry: SettingRegistry,
    store: Arc<AutotunerStore>,
    weights: ObjectiveWeights,
}

impl AutotunerEngine {
    /// Create a new autotuner engine.
    #[must_use]
    pub fn new(store: Arc<AutotunerStore>, weights: ObjectiveWeights) -> Self {
        Self {
            registry: SettingRegistry::new(),
            store,
            weights,
        }
    }

    /// Access the full setting registry.
    #[must_use]
    pub const fn registry(&self) -> &SettingRegistry {
        &self.registry
    }

    /// Access the trial store.
    #[must_use]
    pub const fn store(&self) -> &Arc<AutotunerStore> {
        &self.store
    }

    /// Run coordinate-descent tuning across `target_keys` (if empty, tunes all registered keys)
    /// up to `max_trials` evaluations, returning the best trial record.
    pub async fn tune(
        &self,
        initial: &TunableSnapshot,
        target_keys: &[String],
        max_trials: usize,
        evaluator: &dyn TrialEvaluator,
    ) -> Result<TrialRecord> {
        if max_trials == 0 {
            return Err(crate::error::AutotunerError::InvalidValue {
                key: "max_trials".into(),
                reason: "must be >= 1".into(),
            });
        }
        let keys: Vec<String> = if target_keys.is_empty() {
            self.registry
                .list()
                .into_iter()
                .map(|s| s.key.clone())
                .collect()
        } else {
            for k in target_keys {
                if self.registry.get(k).is_none() {
                    return Err(crate::error::AutotunerError::UnknownSetting(k.clone()));
                }
            }
            target_keys.to_vec()
        };

        let base_metrics = evaluator.evaluate(initial).await?;
        let base_score = self.weights.score(&base_metrics);
        let base_status = if base_metrics.succeeded {
            TrialStatus::Evaluated
        } else {
            TrialStatus::Failed
        };
        let mut best = self.store.record_trial(
            initial,
            &base_metrics,
            base_score,
            base_status,
            "baseline",
            Utc::now(),
        )?;
        let mut trials_run = 1usize;

        for key in keys {
            if trials_run >= max_trials {
                break;
            }
            let Some(def) = self.registry.get(&key) else {
                continue;
            };
            let Some(cur_val) = best.snapshot.values.get(&key).cloned() else {
                continue;
            };
            for neighbor in def.domain.neighbors(&cur_val) {
                if trials_run >= max_trials {
                    break;
                }
                let mut candidate = best.snapshot.clone();
                candidate.set(&self.registry, &key, neighbor)?;
                let metrics = evaluator.evaluate(&candidate).await?;
                let score = self.weights.score(&metrics);
                let status = if metrics.succeeded {
                    TrialStatus::Evaluated
                } else {
                    TrialStatus::Failed
                };
                let rec = self.store.record_trial(
                    &candidate,
                    &metrics,
                    score,
                    status,
                    &format!("tune:{key}"),
                    Utc::now(),
                )?;
                trials_run += 1;
                if metrics.succeeded && score > best.score {
                    best = rec;
                }
            }
        }

        Ok(best)
    }

    /// Apply `trial` to `config` and persist `config_path` via [`GovernorStore::versioned_write`]
    /// so the previous `clara.toml` is preserved intact.
    pub fn apply_trial_versioned(
        &self,
        trial_id: &str,
        snapshot: &TunableSnapshot,
        config: &mut ClaraConfig,
        config_path: &Path,
        governor_store: &GovernorStore,
    ) -> Result<()> {
        if self.store.get_trial(trial_id)?.is_none() {
            return Err(crate::error::AutotunerError::TrialNotFound(
                trial_id.to_string(),
            ));
        }
        let mut candidate = config.clone();
        snapshot.apply_to_core_config(&mut candidate);
        candidate.validate()?;
        let serialized = toml::to_string_pretty(&candidate)
            .map_err(|e| clara_core::ClaraError::InvalidConfig(e.to_string()))?;
        governor_store.versioned_write(config_path, serialized.as_bytes(), Utc::now())?;
        self.store
            .set_trial_status(trial_id, TrialStatus::Applied)?;
        *config = candidate;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::{SamplingDefaults, SettingValue};
    use clara_cognition::CognitiveBudget;
    use clara_sandbox::SandboxPolicy;
    use tempfile::TempDir;

    struct DeterministicEvaluator;

    impl TrialEvaluator for DeterministicEvaluator {
        fn evaluate<'a>(
            &'a self,
            snapshot: &'a TunableSnapshot,
        ) -> Pin<Box<dyn Future<Output = Result<TrialMetrics>> + Send + 'a>> {
            Box::pin(async move {
                let spec_depth = snapshot
                    .values
                    .get("inference.spec_depth")
                    .and_then(SettingValue::as_i64)
                    .unwrap_or(2);
                let fa = snapshot
                    .values
                    .get("inference.llamacpp.flash_attention")
                    .and_then(SettingValue::as_bool)
                    .unwrap_or(true);
                let kv_k = snapshot
                    .values
                    .get("inference.llamacpp.cache_type_k")
                    .and_then(SettingValue::as_str)
                    .unwrap_or("q8_0");

                // Simulate a clear optimum at spec_depth=3, fa=true, kv_k="q4_0"
                #[allow(clippy::cast_precision_loss)]
                let mut tps = 40.0 - ((spec_depth - 3).abs() as f64) * 5.0;
                if fa {
                    tps += 8.0;
                }
                if kv_k == "q4_0" {
                    tps += 4.0;
                }
                Ok(TrialMetrics {
                    decode_tps: tps,
                    ttft_ms: 120.0,
                    cold_load_ms: 500.0,
                    vram_used_mib: Some(6000),
                    rss_kib: Some(500_000),
                    succeeded: true,
                    error: None,
                })
            })
        }
    }

    #[tokio::test]
    async fn registry_addresses_all_subsystems_and_tunes_to_optimum() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(AutotunerStore::open_in_memory().unwrap());
        let engine = AutotunerEngine::new(Arc::clone(&store), ObjectiveWeights::default());

        // Verify all key subsystems are addressable in the registry
        let keys: Vec<&str> = engine
            .registry()
            .list()
            .into_iter()
            .map(|s| s.key.as_str())
            .collect();
        for expected in [
            "inference.max_context_tokens",
            "inference.spec_depth",
            "inference.llamacpp.flash_attention",
            "inference.llamacpp.cache_type_k",
            "inference.llamacpp.batch_size",
            "inference.minivllm.gpu_memory_utilization",
            "autonomy.background_cycle_interval_secs",
            "limits.idle_tick_ms",
            "cognition.max_tokens_per_hour",
            "sandbox.max_memory_bytes",
            "sampling.chat_temperature",
        ] {
            assert!(keys.contains(&expected), "missing tunable key {expected}");
        }

        let mut core = ClaraConfig::default();
        let llamacpp = LlamaCppConfig::isolated(tmp.path(), None, 4096).unwrap();
        let budget = CognitiveBudget::default();
        let sandbox = SandboxPolicy::strict(tmp.path().to_path_buf());
        let sampling = SamplingDefaults::default();
        let snap =
            TunableSnapshot::from_configs(&core, &llamacpp, None, &budget, &sandbox, &sampling);

        let target = vec![
            "inference.spec_depth".to_string(),
            "inference.llamacpp.cache_type_k".to_string(),
        ];
        let best = engine
            .tune(&snap, &target, 16, &DeterministicEvaluator)
            .await
            .unwrap();
        assert_eq!(
            best.snapshot.values.get("inference.spec_depth"),
            Some(&SettingValue::Int(3))
        );
        assert_eq!(
            best.snapshot.values.get("inference.llamacpp.cache_type_k"),
            Some(&SettingValue::Str("q4_0".into()))
        );

        // Apply versioned config update (preserves prior clara.toml)
        let cfg_path = tmp.path().join("clara.toml");
        core.save_to(&cfg_path).unwrap();
        let gov_store = GovernorStore::open_in_memory().unwrap();
        engine
            .apply_trial_versioned(&best.id, &best.snapshot, &mut core, &cfg_path, &gov_store)
            .unwrap();
        assert_eq!(core.inference.spec_depth, 3);
        assert!(tmp.path().join(".versions").exists());
    }
}
