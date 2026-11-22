//! Off-UI-thread Dreadnought & Supervisor adapter with bounded channels and batched streaming.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use clara_core::{ClaraConfig, ClaraPaths};
use clara_inference::{
    ChatMessage, DreadnoughtBackend, DreadnoughtConfig, GenerateRequest, InferenceError,
    InferencePriority,
};
use clara_supervisor::{LifecycleState, SupervisorStore};
use tokio::sync::{mpsc, watch, Mutex};

use crate::state::{BackendEvent, HostResources};

/// Commands sent from the GPUI UI thread to the background worker.
#[derive(Debug)]
pub enum BackendCommand {
    RefreshHealth,
    RefreshResources,
    Configure {
        core_config: Box<ClaraConfig>,
    },
    SendChat {
        request_id: u64,
        model: String,
        messages: Vec<ChatMessage>,
        max_tokens: usize,
        temperature: f32,
    },
    CancelChat {
        request_id: u64,
    },
    ToggleEmergencyStop,
    Shutdown,
}

/// Handle owned by the GPUI root view to communicate with the background runtime.
pub struct BackendBridge {
    cmd_tx: mpsc::Sender<BackendCommand>,
    evt_rx: Arc<Mutex<mpsc::Receiver<BackendEvent>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl BackendBridge {
    /// Spawn the dedicated Tokio runtime thread and initialize the adapter.
    pub fn spawn(paths: ClaraPaths, core_config: ClaraConfig) -> Result<Self, String> {
        let (cmd_tx, cmd_rx) = mpsc::channel::<BackendCommand>(128);
        let (evt_tx, evt_rx) = mpsc::channel::<BackendEvent>(128);

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| format!("Failed to build Tokio runtime: {e}"))?;

        let worker = std::thread::Builder::new()
            .name("clara-gpui-backend".to_string())
            .spawn(move || {
                rt.block_on(run_backend_loop(paths, core_config, cmd_rx, evt_tx));
            })
            .map_err(|e| format!("Failed to spawn backend thread: {e}"))?;

        Ok(Self {
            cmd_tx,
            evt_rx: Arc::new(Mutex::new(evt_rx)),
            worker: Some(worker),
        })
    }

    /// Non-blocking enqueue to the bounded command channel.
    pub fn send(&self, cmd: BackendCommand) -> bool {
        self.cmd_tx.try_send(cmd).is_ok()
    }

    /// Drain all currently queued events without blocking the UI thread.
    #[must_use]
    pub fn drain_events(&self) -> Vec<BackendEvent> {
        let mut out = Vec::new();
        if let Ok(mut rx) = self.evt_rx.try_lock() {
            while let Ok(ev) = rx.try_recv() {
                out.push(ev);
            }
        }
        out
    }
}

impl Drop for BackendBridge {
    fn drop(&mut self) {
        let _ = self.cmd_tx.try_send(BackendCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn build_backend_from_config(paths: &ClaraPaths, cfg: &ClaraConfig) -> DreadnoughtBackend {
    if let Ok(url) = std::env::var("DREADNOUGHT_URL") {
        if !url.trim().is_empty() {
            return DreadnoughtBackend::connect_existing(url, 4096);
        }
    }
    if let Some(ref endpoint) = cfg.inference.dreadnought_endpoint {
        if !endpoint.trim().is_empty() {
            return DreadnoughtBackend::connect_existing(endpoint.clone(), 4096);
        }
    }
    if let Ok(bin) = std::env::var("DREADNOUGHT_BIN") {
        if !bin.trim().is_empty() {
            let model_path = cfg.inference.default_model.as_ref().map(PathBuf::from);
            if let Ok(mut dn_cfg) = DreadnoughtConfig::isolated(&paths.state_dir, model_path, 4096)
            {
                dn_cfg.binary_path = PathBuf::from(bin);
                dn_cfg.draft_model = cfg.inference.draft_model.as_ref().map(PathBuf::from);
                dn_cfg.spec_enabled = cfg.inference.spec_enabled;
                dn_cfg.spec_depth = cfg.inference.spec_depth;
                return DreadnoughtBackend::new(dn_cfg);
            }
        }
    }
    DreadnoughtBackend::connect_existing("http://127.0.0.1:8080", 4096)
}

struct ActiveStreamHandle {
    request_id: u64,
    cancel_tx: watch::Sender<bool>,
}

#[allow(clippy::too_many_lines)]
async fn run_backend_loop(
    paths: ClaraPaths,
    mut core_config: ClaraConfig,
    mut cmd_rx: mpsc::Receiver<BackendCommand>,
    evt_tx: mpsc::Sender<BackendEvent>,
) {
    let supervisor = SupervisorStore::open(&paths.data_dir.join("supervisor.sqlite3")).ok();
    let mut backend = Arc::new(build_backend_from_config(&paths, &core_config));
    let active_stream: Arc<Mutex<Option<ActiveStreamHandle>>> = Arc::new(Mutex::new(None));

    // Initial probes on startup.
    emit_health_snapshot(&backend, supervisor.as_ref(), &core_config, &evt_tx).await;
    let _ = evt_tx.try_send(BackendEvent::ResourcesUpdated(sample_host_resources()));

    while let Some(cmd) = cmd_rx.recv().await {
        match cmd {
            BackendCommand::Shutdown => {
                if let Some(active) = active_stream.lock().await.take() {
                    let _ = active.cancel_tx.send(true);
                }
                break;
            }
            BackendCommand::RefreshHealth => {
                emit_health_snapshot(&backend, supervisor.as_ref(), &core_config, &evt_tx).await;
            }
            BackendCommand::RefreshResources => {
                let res = tokio::task::spawn_blocking(sample_host_resources)
                    .await
                    .unwrap_or_default();
                let _ = evt_tx.try_send(BackendEvent::ResourcesUpdated(res));
            }
            BackendCommand::Configure {
                core_config: new_cfg,
            } => {
                core_config = *new_cfg;
                backend = Arc::new(build_backend_from_config(&paths, &core_config));
                emit_health_snapshot(&backend, supervisor.as_ref(), &core_config, &evt_tx).await;
            }
            BackendCommand::ToggleEmergencyStop => {
                if let Some(ref sup) = supervisor {
                    let current = sup.is_emergency_stopped().unwrap_or(false);
                    let next = !current;
                    let err = sup
                        .set_emergency_stop(next, Utc::now())
                        .err()
                        .map(|e| e.to_string());
                    if next {
                        if let Some(active) = active_stream.lock().await.take() {
                            let _ = active.cancel_tx.send(true);
                        }
                    }
                    let lifecycle = sup
                        .get_lifecycle_state()
                        .ok()
                        .flatten()
                        .unwrap_or(LifecycleState::Idle);
                    let _ = evt_tx.try_send(BackendEvent::EmergencyStopUpdated {
                        active: sup.is_emergency_stopped().unwrap_or(next),
                        lifecycle_state: lifecycle,
                        error: err,
                    });
                } else {
                    let _ = evt_tx.try_send(BackendEvent::EmergencyStopUpdated {
                        active: false,
                        lifecycle_state: LifecycleState::Idle,
                        error: Some("Supervisor store unavailable".to_string()),
                    });
                }
            }
            BackendCommand::CancelChat { request_id } => {
                let guard = active_stream.lock().await;
                if let Some(ref active) = *guard {
                    if active.request_id == request_id {
                        let _ = active.cancel_tx.send(true);
                    }
                }
            }
            BackendCommand::SendChat {
                request_id,
                model,
                messages,
                max_tokens,
                temperature,
            } => {
                if let Some(ref sup) = supervisor {
                    if sup.is_emergency_stopped().unwrap_or(false) {
                        let _ = evt_tx
                            .send(BackendEvent::StreamFailed {
                                request_id,
                                error: "Supervisor Emergency Stop is active".to_string(),
                                had_partial_output: false,
                            })
                            .await;
                        continue;
                    }
                }

                let (cancel_tx, cancel_rx) = watch::channel(false);
                *active_stream.lock().await = Some(ActiveStreamHandle {
                    request_id,
                    cancel_tx,
                });

                let backend_clone = Arc::clone(&backend);
                let evt_clone = evt_tx.clone();
                let active_clone = Arc::clone(&active_stream);

                tokio::spawn(async move {
                    let req = GenerateRequest {
                        model,
                        messages,
                        max_tokens,
                        temperature,
                        stop_token_ids: Vec::new(),
                        priority: InferencePriority::UserInterrupt,
                        timeout: Duration::from_secs(180),
                    };

                    // Bounded delta batcher: flushes every ~20ms or 16 chunks to avoid UI repaint storms.
                    let (delta_tx, mut delta_rx) = mpsc::channel::<(String, usize, f64)>(256);
                    let evt_batch = evt_clone.clone();
                    let batcher = tokio::spawn(async move {
                        let mut pending = String::new();
                        let mut last_tokens = 0usize;
                        let mut first_ttft: Option<f64> = None;
                        let mut interval = tokio::time::interval(Duration::from_millis(20));
                        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                        let mut chunk_counter = 0usize;
                        let mut had_output = false;

                        loop {
                            tokio::select! {
                                maybe = delta_rx.recv() => {
                                    if let Some((text, tok_idx, elapsed_ms)) = maybe {
                                        if first_ttft.is_none() && !text.is_empty() {
                                            first_ttft = Some(elapsed_ms);
                                        }
                                        pending.push_str(&text);
                                        last_tokens = tok_idx;
                                        chunk_counter += 1;
                                        if !text.is_empty() {
                                            had_output = true;
                                        }
                                        if chunk_counter >= 16 && !pending.is_empty() {
                                            let flushed = std::mem::take(&mut pending);
                                            chunk_counter = 0;
                                            let _ = evt_batch.send(BackendEvent::StreamDelta {
                                                request_id,
                                                text_delta: flushed,
                                                tokens_so_far: last_tokens,
                                                ttft_ms: first_ttft,
                                            }).await;
                                        }
                                    } else {
                                        if !pending.is_empty() {
                                            let _ = evt_batch.send(BackendEvent::StreamDelta {
                                                request_id,
                                                text_delta: std::mem::take(&mut pending),
                                                tokens_so_far: last_tokens,
                                                ttft_ms: first_ttft,
                                            }).await;
                                        }
                                        break;
                                    }
                                }
                                _ = interval.tick() => {
                                    if !pending.is_empty() {
                                        let flushed = std::mem::take(&mut pending);
                                        chunk_counter = 0;
                                        let _ = evt_batch.send(BackendEvent::StreamDelta {
                                            request_id,
                                            text_delta: flushed,
                                            tokens_so_far: last_tokens,
                                            ttft_ms: first_ttft,
                                        }).await;
                                    }
                                }
                            }
                        }
                        (had_output, last_tokens, first_ttft)
                    });

                    let started = Instant::now();
                    let chunk_seq = AtomicUsize::new(0);
                    let stream_res = backend_clone
                        .generate_stream(&req, cancel_rx, |delta| {
                            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                            let seq = chunk_seq.fetch_add(1, Ordering::Relaxed) + 1;
                            let _ = delta_tx.try_send((delta.text.clone(), seq, elapsed));
                        })
                        .await;
                    drop(delta_tx);
                    let (had_output, last_tokens, first_ttft) =
                        batcher.await.unwrap_or((false, 0, None));

                    {
                        let mut guard = active_clone.lock().await;
                        if guard.as_ref().is_some_and(|a| a.request_id == request_id) {
                            *guard = None;
                        }
                    }

                    match stream_res {
                        Ok(resp) => {
                            let ttft = if resp.ttft_ms > 0.0 {
                                Some(resp.ttft_ms)
                            } else {
                                first_ttft
                            };
                            let _ = evt_clone
                                .send(BackendEvent::StreamCompleted {
                                    request_id,
                                    tokens_generated: resp.usage.completion_tokens,
                                    ttft_ms: ttft,
                                    total_ms: resp.total_ms,
                                })
                                .await;
                        }
                        Err(InferenceError::Cancelled) => {
                            let _ = evt_clone
                                .send(BackendEvent::StreamCancelled {
                                    request_id,
                                    partial_tokens: last_tokens,
                                })
                                .await;
                        }
                        Err(err) => {
                            let _ = evt_clone
                                .send(BackendEvent::StreamFailed {
                                    request_id,
                                    error: err.to_string(),
                                    had_partial_output: had_output,
                                })
                                .await;
                        }
                    }
                });
            }
        }
    }
}

async fn emit_health_snapshot(
    backend: &DreadnoughtBackend,
    supervisor: Option<&SupervisorStore>,
    core_config: &ClaraConfig,
    evt_tx: &mpsc::Sender<BackendEvent>,
) {
    let emergency_stopped = supervisor
        .and_then(|s| s.is_emergency_stopped().ok())
        .unwrap_or(false);
    let lifecycle_state = supervisor
        .and_then(|s| s.get_lifecycle_state().ok().flatten())
        .unwrap_or(LifecycleState::Idle);

    match backend.health().await {
        Ok(health) => {
            let telem = backend.telemetry().await.ok();
            let spec_active = health.draft_model.is_some()
                && !health
                    .speculation_status
                    .as_deref()
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains("disabled");
            let _ = evt_tx.try_send(BackendEvent::HealthUpdated {
                connected: true,
                model_id: health
                    .target_model
                    .or_else(|| core_config.inference.default_model.clone()),
                speculative_enabled: spec_active,
                spec_depth: core_config.inference.spec_depth,
                radix_hit_rate: telem.as_ref().map(|t| t.radix_hit_rate),
                kv_free_pages: telem.as_ref().map(|t| t.kv_free_pages),
                kv_utilization_ratio: telem.as_ref().map(|t| t.kv_utilization_ratio),
                emergency_stopped,
                lifecycle_state,
                error: None,
            });
        }
        Err(err) => {
            let _ = evt_tx.try_send(BackendEvent::HealthUpdated {
                connected: false,
                model_id: core_config.inference.default_model.clone(),
                speculative_enabled: core_config.inference.spec_enabled,
                spec_depth: core_config.inference.spec_depth,
                radix_hit_rate: None,
                kv_free_pages: None,
                kv_utilization_ratio: None,
                emergency_stopped,
                lifecycle_state,
                error: Some(err.to_string()),
            });
        }
    }
}

fn sample_host_resources() -> HostResources {
    let (ram_used_mib, ram_available_mib, ram_total_mib) = read_proc_meminfo_mib();
    let (vram_used_mib, vram_free_mib, vram_total_mib) = query_nvidia_vram_mib();
    HostResources {
        ram_used_mib,
        ram_available_mib,
        ram_total_mib,
        vram_used_mib,
        vram_free_mib,
        vram_total_mib,
    }
}

fn read_proc_meminfo_mib() -> (Option<u64>, Option<u64>, Option<u64>) {
    let Ok(contents) = std::fs::read_to_string("/proc/meminfo") else {
        return (None, None, None);
    };
    let mut total_kib = None;
    let mut avail_kib = None;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok());
        }
    }
    match (total_kib, avail_kib) {
        (Some(total), Some(avail)) => {
            let used = total.saturating_sub(avail);
            (Some(used / 1024), Some(avail / 1024), Some(total / 1024))
        }
        _ => (None, None, None),
    }
}

fn query_nvidia_vram_mib() -> (Option<u64>, Option<u64>, Option<u64>) {
    let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return (None, None, None);
    };
    if !output.status.success() {
        return (None, None, None);
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut used_sum = 0u64;
    let mut free_sum = 0u64;
    let mut total_sum = 0u64;
    let mut count = 0usize;
    for line in stdout.lines() {
        let mut parts = line.split(',').map(|s| s.trim().parse::<u64>().ok());
        if let (Some(Some(u)), Some(Some(f)), Some(Some(t))) =
            (parts.next(), parts.next(), parts.next())
        {
            used_sum = used_sum.saturating_add(u);
            free_sum = free_sum.saturating_add(f);
            total_sum = total_sum.saturating_add(t);
            count += 1;
        }
    }
    if count == 0 {
        (None, None, None)
    } else {
        (Some(used_sum), Some(free_sum), Some(total_sum))
    }
}
