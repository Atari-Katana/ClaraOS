//! Multi-objective autotuner engine for Clara OS.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use clara_core::ClaraConfig;
use clara_governor::GovernorStore;
use clara_inference::{
    ChatMessage, GenerateRequest, InferencePriority, InferenceScheduler, LlamaCppBackend,
    LlamaCppConfig,
};
use tokio::sync::{mpsc, watch};

use crate::error::Result;
use crate::registry::{SettingRegistry, SettingValue, TunableSnapshot};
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
    /// Compute scalar score (higher is better). Invalid or failed trials receive `-1e9`.
    #[must_use]
    pub fn score(&self, m: &TrialMetrics) -> f64 {
        if !m.succeeded
            || m.completion_tokens == 0
            || m.backend_ttft_ms.is_none()
            || m.engine_decode_tps.unwrap_or(0.0) <= 0.0
        {
            return -1_000_000_000.0;
        }
        let decode_tps = m.engine_decode_tps.unwrap_or(0.0);
        let ttft_ms = m.backend_ttft_ms.unwrap_or(0.0);
        let vram_pen = m.vram_used_mib.map_or(0.0, |v| v * self.vram_mib_penalty);
        decode_tps * self.decode_tps_weight - ttft_ms * self.ttft_ms_penalty - vram_pen
    }
}

/// Trial execution budget controlling warmup and measured iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutotuneConfig {
    pub warmup_runs: usize,
    pub measured_runs: usize,
}

impl Default for AutotuneConfig {
    fn default() -> Self {
        Self {
            warmup_runs: 1,
            measured_runs: 5,
        }
    }
}

impl AutotuneConfig {
    /// Fast single-run configuration suitable for unit tests and quick smoke checks.
    #[must_use]
    pub const fn fast() -> Self {
        Self {
            warmup_runs: 1,
            measured_runs: 1,
        }
    }

    /// High-confidence confirmation configuration with 30 measured runs.
    #[must_use]
    pub const fn confirmation() -> Self {
        Self {
            warmup_runs: 1,
            measured_runs: 30,
        }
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
/// routes warmup and measured runs through `InferenceScheduler::submit_stream`,
/// verifies candidate settings were applied, captures VRAM/RSS, and cleanly unloads.
pub struct LlamaCppTrialEvaluator {
    pub base_config: LlamaCppConfig,
    pub state_root: std::path::PathBuf,
    pub prompt: String,
    pub max_tokens: usize,
    pub autotune_config: AutotuneConfig,
}

fn verify_llamacpp_snapshot_applied(
    snapshot: &TunableSnapshot,
    cfg: &LlamaCppConfig,
) -> std::result::Result<(), String> {
    for (key, val) in &snapshot.values {
        let matched = match (key.as_str(), val) {
            ("inference.max_context_tokens", SettingValue::Int(v)) => {
                usize::try_from(*v).ok() == Some(cfg.max_ctx)
            }
            ("inference.spec_depth", SettingValue::Int(v)) => {
                usize::try_from(*v).ok() == Some(cfg.spec_depth)
            }
            ("inference.llamacpp.n_gpu_layers", SettingValue::Int(v)) => {
                i32::try_from(*v).ok() == Some(cfg.n_gpu_layers)
            }
            ("inference.llamacpp.parallel", SettingValue::Int(v)) => {
                usize::try_from(*v).ok() == Some(cfg.parallel)
            }
            ("inference.llamacpp.flash_attention", SettingValue::Bool(v)) => {
                *v == cfg.flash_attention
            }
            ("inference.llamacpp.kv_unified", SettingValue::Bool(v)) => *v == cfg.kv_unified,
            ("inference.llamacpp.cache_type_k", SettingValue::Str(v)) => v == &cfg.cache_type_k,
            ("inference.llamacpp.cache_type_v", SettingValue::Str(v)) => v == &cfg.cache_type_v,
            ("inference.llamacpp.cuda_graph_opt", SettingValue::Bool(v)) => {
                *v == cfg.cuda_graph_opt
            }
            ("inference.llamacpp.threads", SettingValue::OptionalInt(v)) => {
                v.and_then(|x| usize::try_from(x).ok()) == cfg.threads
            }
            ("inference.llamacpp.batch_size", SettingValue::OptionalInt(v)) => {
                v.and_then(|x| usize::try_from(x).ok()) == cfg.batch_size
            }
            ("inference.llamacpp.ubatch_size", SettingValue::OptionalInt(v)) => {
                v.and_then(|x| usize::try_from(x).ok()) == cfg.ubatch_size
            }
            _ => true,
        };
        if !matched {
            return Err(format!(
                "candidate setting '{key}' was not applied to LlamaCppConfig"
            ));
        }
    }
    Ok(())
}

async fn run_scheduled_stream(
    scheduler: &InferenceScheduler,
    prompt: &str,
    max_tokens: usize,
) -> clara_inference::Result<(clara_inference::GenerateResponse, Option<f64>)> {
    let (_tx, rx) = watch::channel(false);
    let req = GenerateRequest {
        model: "default".to_string(),
        messages: vec![ChatMessage::user(prompt)],
        max_tokens,
        temperature: 0.0,
        stop_token_ids: Vec::new(),
        priority: InferencePriority::Background,
        timeout: Duration::from_secs(120),
    };
    let (delta_tx, mut delta_rx) = mpsc::channel::<String>(64);
    let started = Instant::now();
    let drain = tokio::spawn(async move {
        let mut user_ttft_ms = None;
        while let Some(delta) = delta_rx.recv().await {
            if user_ttft_ms.is_none() && !delta.is_empty() {
                user_ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
        }
        user_ttft_ms
    });
    let resp = scheduler.submit_stream(req, rx, delta_tx).await?;
    let user_ttft_ms = drain.await.ok().flatten();
    Ok((resp, user_ttft_ms))
}

impl TrialEvaluator for LlamaCppTrialEvaluator {
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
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
            if let Err(reason) = verify_llamacpp_snapshot_applied(snapshot, &cfg) {
                return Ok(TrialMetrics {
                    succeeded: false,
                    error: Some(reason),
                    ..TrialMetrics::default()
                });
            }

            let backend = Arc::new(LlamaCppBackend::new(cfg));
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

            let scheduler = Arc::new(InferenceScheduler::new(Arc::clone(&backend), 8));
            let (stop_tx, stop_rx) = watch::channel(false);
            let sched_w = Arc::clone(&scheduler);
            let worker = tokio::spawn(async move { sched_w.run_worker(stop_rx).await });

            for _ in 0..self.autotune_config.warmup_runs {
                if let Err(e) =
                    run_scheduled_stream(&scheduler, &self.prompt, self.max_tokens).await
                {
                    let mem = backend.memory_telemetry().await;
                    let _ = stop_tx.send(true);
                    let _ = worker.await;
                    let _ = backend.unload().await;
                    return Ok(TrialMetrics {
                        cold_load_ms,
                        vram_used_mib: mem.gpu_vram_used_mib.map(|v| v as f64),
                        rss_kib: mem.process_rss_kib,
                        succeeded: false,
                        error: Some(format!("warmup failed: {e}")),
                        ..TrialMetrics::default()
                    });
                }
            }

            let measured_runs = self.autotune_config.measured_runs.max(1);
            let mut queue_wait_sum = 0.0;
            let mut backend_ttft_sum = 0.0;
            let mut backend_ttft_count = 0usize;
            let mut user_ttft_sum = 0.0;
            let mut user_ttft_count = 0usize;
            let mut total_ms_sum = 0.0;
            let mut e2e_tps_sum = 0.0;
            let mut e2e_tps_count = 0usize;
            let mut decode_tps_sum = 0.0;
            let mut decode_tps_count = 0usize;
            let mut completion_tokens_sum = 0u64;
            let mut prompt_tokens_sum = 0u64;
            let mut reasoning_tokens_sum = 0u64;
            let mut token_count_method = String::new();

            for _ in 0..measured_runs {
                match run_scheduled_stream(&scheduler, &self.prompt, self.max_tokens).await {
                    Ok((resp, user_ttft)) => {
                        queue_wait_sum += resp.scheduler_queue_wait_ms;
                        if let Some(bt) = resp.backend_ttft_ms {
                            backend_ttft_sum += bt;
                            backend_ttft_count += 1;
                        }
                        if let Some(ut) = user_ttft.or(Some(resp.ttft_ms)) {
                            user_ttft_sum += ut;
                            user_ttft_count += 1;
                        }
                        total_ms_sum += resp.total_ms;
                        if let Some(e2e) = resp.end_to_end_tps {
                            e2e_tps_sum += e2e;
                            e2e_tps_count += 1;
                        }
                        if let Some(dt) = resp.engine_decode_tps {
                            decode_tps_sum += dt;
                            decode_tps_count += 1;
                        }
                        completion_tokens_sum +=
                            u64::try_from(resp.usage.completion_tokens).unwrap_or(u64::MAX);
                        prompt_tokens_sum +=
                            u64::try_from(resp.usage.prompt_tokens).unwrap_or(u64::MAX);
                        reasoning_tokens_sum += resp.reasoning_tokens;
                        token_count_method = format!("{:?}", resp.token_count_method);
                    }
                    Err(e) => {
                        let mem = backend.memory_telemetry().await;
                        let _ = stop_tx.send(true);
                        let _ = worker.await;
                        let _ = backend.unload().await;
                        return Ok(TrialMetrics {
                            cold_load_ms,
                            vram_used_mib: mem.gpu_vram_used_mib.map(|v| v as f64),
                            rss_kib: mem.process_rss_kib,
                            succeeded: false,
                            error: Some(e.to_string()),
                            ..TrialMetrics::default()
                        });
                    }
                }
            }

            let mem = backend.memory_telemetry().await;
            let _ = stop_tx.send(true);
            let _ = worker.await;
            let _ = backend.unload().await;

            let run_count_f64 = measured_runs as f64;
            let token_divisor = u64::try_from(measured_runs).unwrap_or(1);
            Ok(TrialMetrics {
                schema_version: 2,
                context_prep_ms: 0.0,
                scheduler_queue_wait_ms: queue_wait_sum / run_count_f64,
                backend_ttft_ms: (backend_ttft_count > 0)
                    .then(|| backend_ttft_sum / backend_ttft_count as f64),
                user_ttft_ms: (user_ttft_count > 0).then(|| user_ttft_sum / user_ttft_count as f64),
                total_ms: total_ms_sum / run_count_f64,
                end_to_end_tps: (e2e_tps_count > 0).then(|| e2e_tps_sum / e2e_tps_count as f64),
                engine_decode_tps: (decode_tps_count > 0)
                    .then(|| decode_tps_sum / decode_tps_count as f64),
                completion_tokens: completion_tokens_sum / token_divisor,
                prompt_tokens: prompt_tokens_sum / token_divisor,
                reasoning_tokens: reasoning_tokens_sum / token_divisor,
                token_count_method,
                vram_used_mib: mem.gpu_vram_used_mib.map(|v| v as f64),
                rss_kib: mem.process_rss_kib,
                cold_load_ms,
                succeeded: true,
                error: None,
            })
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

    /// Mark a trial as [`TrialStatus::Reverted`] so it is excluded from [`AutotunerStore::best_trial`].
    pub fn revert_trial(&self, trial_id: &str) -> Result<()> {
        self.store.mark_reverted(trial_id)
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
                    schema_version: 2,
                    backend_ttft_ms: Some(120.0),
                    user_ttft_ms: Some(121.0),
                    total_ms: 1400.0,
                    end_to_end_tps: Some(tps * 0.9),
                    engine_decode_tps: Some(tps),
                    completion_tokens: 64,
                    prompt_tokens: 16,
                    token_count_method: "BackendUsage".to_string(),
                    cold_load_ms: 500.0,
                    vram_used_mib: Some(6000.0),
                    rss_kib: Some(500_000),
                    succeeded: true,
                    ..Default::default()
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

    #[test]
    fn rejects_zero_token_and_missing_ttft_candidates() {
        let weights = ObjectiveWeights::default();

        // Fast-looking but 0 completion tokens must be rejected
        let zero_tokens = TrialMetrics {
            backend_ttft_ms: Some(5.0),
            engine_decode_tps: Some(500.0),
            completion_tokens: 0,
            succeeded: true,
            ..Default::default()
        };
        assert!((weights.score(&zero_tokens) - (-1_000_000_000.0)).abs() < f64::EPSILON);

        // Missing backend_ttft_ms must be rejected
        let missing_ttft = TrialMetrics {
            backend_ttft_ms: None,
            engine_decode_tps: Some(120.0),
            completion_tokens: 64,
            succeeded: true,
            ..Default::default()
        };
        assert!((weights.score(&missing_ttft) - (-1_000_000_000.0)).abs() < f64::EPSILON);

        // Non-positive engine_decode_tps must be rejected
        let zero_tps = TrialMetrics {
            backend_ttft_ms: Some(50.0),
            engine_decode_tps: Some(0.0),
            completion_tokens: 64,
            succeeded: true,
            ..Default::default()
        };
        assert!((weights.score(&zero_tps) - (-1_000_000_000.0)).abs() < f64::EPSILON);
    }

    #[test]
    fn revert_trial_marks_reverted_and_excludes_from_best_trial() {
        let store = Arc::new(AutotunerStore::open_in_memory().unwrap());
        let engine = AutotunerEngine::new(Arc::clone(&store), ObjectiveWeights::default());
        let snap = TunableSnapshot {
            values: std::collections::BTreeMap::new(),
        };

        let baseline = TrialMetrics {
            backend_ttft_ms: Some(100.0),
            engine_decode_tps: Some(40.0),
            completion_tokens: 32,
            succeeded: true,
            ..Default::default()
        };
        let faster = TrialMetrics {
            backend_ttft_ms: Some(80.0),
            engine_decode_tps: Some(80.0),
            completion_tokens: 32,
            succeeded: true,
            ..Default::default()
        };

        let base_rec = store
            .record_trial(
                &snap,
                &baseline,
                engine.weights.score(&baseline),
                TrialStatus::Applied,
                "baseline",
                Utc::now(),
            )
            .unwrap();
        let fast_rec = store
            .record_trial(
                &snap,
                &faster,
                engine.weights.score(&faster),
                TrialStatus::Applied,
                "candidate",
                Utc::now(),
            )
            .unwrap();

        assert_eq!(store.best_trial().unwrap().unwrap().id, fast_rec.id);

        engine.revert_trial(&fast_rec.id).unwrap();
        let reverted = store.get_trial(&fast_rec.id).unwrap().unwrap();
        assert_eq!(reverted.status, TrialStatus::Reverted);
        assert_eq!(store.best_trial().unwrap().unwrap().id, base_rec.id);
    }
}
