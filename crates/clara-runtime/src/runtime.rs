//! Unified `ClaraRuntime` owning lock, stores, scheduler, projects, and session orchestration.

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex as StdMutex, RwLock};
use std::time::Duration;

use chrono::{DateTime, Utc};
use clara_bureau::{AgentResult, BureauExecutor, BureauRuntime, BureauStore, StoredBureauTask};
use clara_conversation::{
    assemble_prompt_with_budget, SessionRecord, SessionStore, TurnRecord, TurnStatus,
};
use clara_core::temporal::{Actor, RecordId};
use clara_core::{ClaraConfig, ClaraPaths};
use clara_curiosity::{CuriosityEngine, CuriosityPolicy};
use clara_governor::{AutonomyControlState, AutonomyGovernor, GovernorStore};
use clara_inference::{
    ChatMessage, EvictionAction, GenerateRequest, InferenceBackend, InferenceError,
    InferencePriority, InferenceQueueGate, InferenceScheduler, LlamaCppBackend, ModelCategory,
    QueueSlotPermit, VramBudgetSnapshot, VramBudgetTracker, VramDecision, VramEvictionHandler,
};
use clara_memory::{
    default_library_dir, AccessClass, LexicalHashEmbedder, LibraryAutoChecker, MemoryClass,
    MemoryEngine, NewMemory, VerificationStatus,
};
use clara_observatory::{BehaviorOrigin, NewObservation, ObservationCategory, ObservatoryStore};
use clara_projects::{GoalGenerator, GoalPolicy, ManagedProject, ProjectManager, ProjectStatus};
use clara_supervisor::{QuotaTracker, ResourceQuota, Supervisor, SupervisorStore};
use clara_uto::TemporalStore;
use clara_voice::{build_tts_engine, SubprocessAudioBackend, TtsStreamSink};
use tokio::sync::{broadcast, mpsc, watch, Mutex as AsyncMutex};
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use crate::error::{Result, RuntimeError};
use crate::lock::NamespaceLock;
use crate::protocol::{RuntimeEvent, RuntimeEventEnvelope, RuntimeStatus};

const DEFAULT_LLAMA_SERVER_URL: &str = "http://127.0.0.1:8080";
const LLAMA_PROBE_TIMEOUT_MS: u64 = 500;
const EVENT_RING_CAPACITY: usize = 1024;
const EVENT_BROADCAST_CAPACITY: usize = 256;
const CHECKPOINT_DELTA_INTERVAL: usize = 16;

/// Registry of active cancellation senders for chats and projects.
#[derive(Debug, Default)]
pub struct CancellationRegistry {
    chat_cancels: StdMutex<HashMap<String, watch::Sender<bool>>>,
    project_cancels: StdMutex<HashMap<RecordId, watch::Sender<bool>>>,
}

impl CancellationRegistry {
    /// Create an empty cancellation registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a cancellation channel for a chat `request_id`.
    pub fn register_chat(&self, request_id: &str) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        let mut guard = self
            .chat_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(request_id.to_string(), tx);
        rx
    }

    /// Signal cancellation for a chat `request_id`. Returns `true` if an active request existed.
    pub fn cancel_chat(&self, request_id: &str) -> bool {
        let guard = self
            .chat_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tx) = guard.get(request_id) {
            let _ = tx.send(true);
            true
        } else {
            false
        }
    }

    /// Remove a finished chat `request_id`.
    pub fn remove_chat(&self, request_id: &str) {
        let mut guard = self
            .chat_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove(request_id);
    }

    /// Register a cancellation channel for a project `project_id`.
    pub fn register_project(&self, project_id: RecordId) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        let mut guard = self
            .project_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(project_id, tx);
        rx
    }

    /// Signal cancellation for a project `project_id`. Returns `true` if active.
    pub fn cancel_project(&self, project_id: RecordId) -> bool {
        let guard = self
            .project_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tx) = guard.get(&project_id) {
            let _ = tx.send(true);
            true
        } else {
            false
        }
    }

    /// Remove a finished project cancellation token.
    pub fn remove_project(&self, project_id: RecordId) {
        let mut guard = self
            .project_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove(&project_id);
    }

    /// Signal cancellation for all active chats and projects.
    pub fn cancel_all(&self) {
        {
            let guard = self
                .chat_cancels
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for tx in guard.values() {
                let _ = tx.send(true);
            }
        }
        {
            let guard = self
                .project_cancels
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for tx in guard.values() {
                let _ = tx.send(true);
            }
        }
    }
}

struct SchedulerBureauExecutor {
    scheduler: Option<Arc<InferenceScheduler>>,
    model_name: String,
    timeout: Duration,
}

impl SchedulerBureauExecutor {
    fn new(
        scheduler: Option<Arc<InferenceScheduler>>,
        model_name: impl Into<String>,
        timeout: Duration,
    ) -> Self {
        Self {
            scheduler,
            model_name: model_name.into(),
            timeout,
        }
    }
}

impl BureauExecutor for SchedulerBureauExecutor {
    fn execute_task<'a>(
        &'a self,
        task: &'a StoredBureauTask,
        tool_context: String,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = clara_bureau::Result<AgentResult>> + Send + 'a>> {
        Box::pin(async move {
            let Some(ref scheduler) = self.scheduler else {
                return Err(clara_bureau::BureauError::PolicyViolation(
                    "inference backend unavailable".to_string(),
                ));
            };
            let req = GenerateRequest {
                model: self.model_name.clone(),
                messages: vec![
                    ChatMessage::system(format!(
                        "You are a Bureau {:?} execution context for Clara OS. Produce concise factual findings.",
                        task.spec.role
                    )),
                    ChatMessage::user(format!(
                        "Goal: {}\nContext:\n{}",
                        task.spec.goal, tool_context
                    )),
                ],
                max_tokens: task.spec.max_tokens.min(512),
                temperature: 0.2,
                stop_token_ids: Vec::new(),
                priority: InferencePriority::Background,
                timeout: self.timeout,
            };
            let resp = scheduler
                .submit(req, cancel_rx)
                .await
                .map_err(|e| clara_bureau::BureauError::PolicyViolation(e.to_string()))?;
            Ok(AgentResult {
                task_id: task.spec.id,
                role: task.spec.role,
                summary: resp.content.clone(),
                findings: vec![resp.content],
                suggested_subtasks: Vec::new(),
                tokens_used: resp.usage.total_tokens,
                verified: false,
                critic_notes: None,
            })
        })
    }

    fn verify_result<'a>(
        &'a self,
        _task: &'a StoredBureauTask,
        draft: &'a AgentResult,
        _cancel_rx: watch::Receiver<bool>,
    ) -> clara_bureau::bureau::VerifyFuture<'a> {
        Box::pin(async move {
            if draft.summary.trim().is_empty() {
                return Ok((false, Some("empty summary".to_string())));
            }
            Ok((true, Some("Verified non-empty output".to_string())))
        })
    }
}

struct EventLog {
    next_seq: u64,
    ring: VecDeque<RuntimeEventEnvelope>,
}

impl EventLog {
    fn new() -> Self {
        Self {
            next_seq: 0,
            ring: VecDeque::with_capacity(EVENT_RING_CAPACITY),
        }
    }

    fn push(&mut self, event: RuntimeEvent) -> RuntimeEventEnvelope {
        self.next_seq = self.next_seq.saturating_add(1);
        let env = RuntimeEventEnvelope {
            seq: self.next_seq,
            timestamp: Utc::now(),
            event,
        };
        if self.ring.len() >= EVENT_RING_CAPACITY {
            self.ring.pop_front();
        }
        self.ring.push_back(env.clone());
        env
    }

    fn since(&self, since_seq: u64) -> Vec<RuntimeEventEnvelope> {
        self.ring
            .iter()
            .filter(|e| e.seq > since_seq)
            .cloned()
            .collect()
    }

    fn latest_seq(&self) -> u64 {
        self.next_seq
    }
}

/// Acknowledgement returned immediately when a chat request is accepted and queued.
#[derive(Debug, Clone)]
pub struct ChatDispatch {
    pub session_id: RecordId,
    pub user_turn_id: RecordId,
    pub request_id: String,
}

/// Adapter coupling [`QuotaTracker::try_acquire_queued_inference`] to [`InferenceScheduler`].
struct SupervisorQueueGate {
    quotas: QuotaTracker,
}

impl SupervisorQueueGate {
    const fn new(quotas: QuotaTracker) -> Self {
        Self { quotas }
    }
}

impl InferenceQueueGate for SupervisorQueueGate {
    fn try_acquire(&self) -> Option<QueueSlotPermit> {
        self.quotas
            .try_acquire_queued_inference()
            .map(QueueSlotPermit::new)
    }

    fn limit(&self) -> usize {
        self.quotas.limits().max_queued_inference
    }
}

/// Central VRAM eviction handler delegating to `MemoryEngine` and `InferenceBackend`.
struct RuntimeVramEvictionHandler {
    memory: Arc<MemoryEngine>,
    backend: Option<Arc<dyn InferenceBackend>>,
}

impl VramEvictionHandler for RuntimeVramEvictionHandler {
    fn execute_eviction<'a>(
        &'a self,
        action: &'a EvictionAction,
    ) -> Pin<Box<dyn Future<Output = clara_inference::Result<()>> + Send + 'a>> {
        Box::pin(async move {
            match action {
                EvictionAction::OffloadToCpu { .. } => {
                    let mem = Arc::clone(&self.memory);
                    tokio::task::spawn_blocking(move || mem.offload_embedder_to_cpu())
                        .await
                        .map_err(|e| InferenceError::Process(format!("offload join error: {e}")))?
                        .map_err(|e| InferenceError::Process(e.to_string()))?;
                    Ok(())
                }
                EvictionAction::UnloadModel {
                    category: ModelCategory::Llm,
                    ..
                } => {
                    if let Some(ref b) = self.backend {
                        b.unload_backend().await?;
                    }
                    Ok(())
                }
                EvictionAction::UnloadModel { .. } => Ok(()),
            }
        })
    }
}

/// Single common Clara OS runtime owning all durable stores, the namespace lock,
/// the shared inference scheduler, project evaluation, and event broadcast.
pub struct ClaraRuntime {
    lock: StdMutex<Option<NamespaceLock>>,
    paths: ClaraPaths,
    config: RwLock<ClaraConfig>,
    supervisor: Arc<Supervisor>,
    memory: Arc<MemoryEngine>,
    temporal: Arc<TemporalStore>,
    governor: Arc<AutonomyGovernor>,
    observatory: Arc<ObservatoryStore>,
    library_checker: Arc<LibraryAutoChecker>,
    curiosity: Arc<CuriosityEngine>,
    bureau: Arc<BureauRuntime>,
    projects: Arc<ProjectManager>,
    goals: Arc<GoalGenerator>,
    sessions: Arc<SessionStore>,
    scheduler: Option<Arc<InferenceScheduler>>,
    vram_tracker: Arc<VramBudgetTracker>,
    eviction_handler: Arc<RuntimeVramEvictionHandler>,
    tts_sink: Option<Arc<TtsStreamSink>>,
    voice_cancel_tx: StdMutex<Option<watch::Sender<bool>>>,
    cancellations: Arc<CancellationRegistry>,
    shutdown_tx: watch::Sender<bool>,
    worker_handle: AsyncMutex<Option<JoinHandle<()>>>,
    chat_handles: StdMutex<Vec<JoinHandle<()>>>,
    events: StdMutex<EventLog>,
    event_tx: broadcast::Sender<RuntimeEventEnvelope>,
    degraded_subsystems: Vec<String>,
}

impl ClaraRuntime {
    /// Start the runtime, probing a configured or local `llama-server` endpoint if reachable.
    pub async fn start(paths: ClaraPaths, config: ClaraConfig) -> Result<Arc<Self>> {
        let (base_url, health_url) = resolve_llama_urls(&config);
        let backend = if probe_llama_server(&health_url).await {
            let b: Arc<dyn InferenceBackend> = Arc::new(LlamaCppBackend::connect_existing(
                base_url,
                config.inference.max_context_tokens,
            ));
            Some(b)
        } else {
            None
        };
        Self::start_with_backend(paths, config, backend)
    }

    /// Start the runtime with an explicit optional [`InferenceBackend`].
    #[allow(clippy::too_many_lines)]
    pub fn start_with_backend(
        paths: ClaraPaths,
        config: ClaraConfig,
        backend: Option<Arc<dyn InferenceBackend>>,
    ) -> Result<Arc<Self>> {
        paths
            .ensure_dirs()
            .map_err(|e| RuntimeError::Unavailable(e.to_string()))?;
        let lock = NamespaceLock::acquire(&paths.state_dir)?;

        let supervisor_store = Arc::new(SupervisorStore::open(
            &paths.data_dir.join("supervisor.sqlite3"),
        )?);
        let quota = ResourceQuota {
            max_queued_inference: config.inference.max_queued_requests,
            ..ResourceQuota::default()
        };
        let (supervisor, _recovery) = Supervisor::start(supervisor_store, quota)?;
        let supervisor = Arc::new(supervisor);

        let memory = Arc::new(MemoryEngine::open(
            &paths.data_dir.join("memory.sqlite3"),
            Arc::new(LexicalHashEmbedder::default()),
        )?);
        let _ = memory.supersede_obsolete_permission_denials(Utc::now())?;

        let temporal = Arc::new(TemporalStore::open(&paths.data_dir.join("uto.sqlite3"))?);
        let governor_store = Arc::new(GovernorStore::open(
            &paths.data_dir.join("governor.sqlite3"),
        )?);
        let governor = Arc::new(AutonomyGovernor::new(governor_store));
        let observatory = Arc::new(ObservatoryStore::open(
            &paths.data_dir.join("observatory.sqlite3"),
        )?);
        let library_checker = Arc::new(LibraryAutoChecker::open(
            &paths.data_dir.join("library_checker.sqlite3"),
            default_library_dir(),
        )?);
        let curiosity = Arc::new(
            CuriosityEngine::open(
                &paths.data_dir.join("curiosity.sqlite3"),
                Arc::clone(&memory),
                CuriosityPolicy::default(),
            )
            .map_err(|e| RuntimeError::Unavailable(e.to_string()))?,
        );

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let mut degraded_subsystems = Vec::new();
        let hw_profile = clara_core::probe_hardware();
        let total_vram_mib = hw_profile.gpu_vram_total_mib.unwrap_or(8192);
        let vram_tracker = Arc::new(VramBudgetTracker::new(total_vram_mib, 512));
        if memory.embedder().vram_footprint_mib() > 0 {
            let _ = vram_tracker.register_allocation(
                "embed-primary",
                ModelCategory::Embedding,
                memory.embedder().vram_footprint_mib(),
                true,
            );
        }
        let eviction_handler = Arc::new(RuntimeVramEvictionHandler {
            memory: Arc::clone(&memory),
            backend: backend.clone(),
        });
        let queue_gate = Arc::new(SupervisorQueueGate::new(supervisor.quotas().clone()));
        let (scheduler, worker_handle) = if let Some(b) = backend {
            let sched = Arc::new(
                InferenceScheduler::from_backend(b, config.inference.max_queued_requests)
                    .with_queue_gate(queue_gate),
            );
            let worker_sched = Arc::clone(&sched);
            let worker_shutdown = shutdown_rx;
            let handle = tokio::spawn(async move {
                worker_sched.run_worker(worker_shutdown).await;
            });
            (Some(sched), Some(handle))
        } else {
            degraded_subsystems.push("inference".to_string());
            (None, None)
        };

        let tts_sink = if config.voice.enabled {
            if let Some(tts) = build_tts_engine(&config.voice) {
                let playback: Arc<dyn clara_voice::AudioPlayback> =
                    Arc::new(SubprocessAudioBackend::probe());
                Some(Arc::new(TtsStreamSink::new(tts, Some(playback))))
            } else {
                degraded_subsystems.push("voice".to_string());
                None
            }
        } else {
            None
        };

        let model_name = config
            .inference
            .default_model
            .clone()
            .unwrap_or_else(|| "default".to_string());
        let bureau_store = Arc::new(
            BureauStore::open(&paths.data_dir.join("bureau.sqlite3"))
                .map_err(|e| RuntimeError::Unavailable(e.to_string()))?,
        );
        let executor = Arc::new(SchedulerBureauExecutor::new(
            scheduler.clone(),
            model_name,
            Duration::from_secs(config.autonomy.per_item_timeout_secs.max(30)),
        ));
        let bureau = Arc::new(
            BureauRuntime::new(bureau_store, Arc::clone(&memory), executor)
                .with_governor(Arc::clone(&governor)),
        );
        if let Err(err) = bureau.recover_interrupted(Utc::now()) {
            warn!(error = %err, "bureau crash recovery reported error during startup");
        }
        let projects = Arc::new(ProjectManager::open(
            &paths.data_dir.join("projects.sqlite3"),
            paths.data_dir.join("artifacts"),
            Arc::clone(&temporal),
            Arc::clone(&bureau),
        )?);
        let goals = Arc::new(GoalGenerator::open(
            &paths.data_dir.join("goals.sqlite3"),
            GoalPolicy::default(),
        )?);
        let sessions = Arc::new(SessionStore::open(
            &paths.data_dir.join("sessions.sqlite3"),
        )?);

        let (event_tx, _) = broadcast::channel(EVENT_BROADCAST_CAPACITY);

        let runtime = Arc::new(Self {
            lock: StdMutex::new(Some(lock)),
            paths,
            config: RwLock::new(config),
            supervisor,
            memory,
            temporal,
            governor,
            observatory,
            library_checker,
            curiosity,
            bureau,
            projects,
            goals,
            sessions,
            scheduler,
            vram_tracker,
            eviction_handler,
            tts_sink,
            voice_cancel_tx: StdMutex::new(None),
            cancellations: Arc::new(CancellationRegistry::new()),
            shutdown_tx,
            worker_handle: AsyncMutex::new(worker_handle),
            chat_handles: StdMutex::new(Vec::new()),
            events: StdMutex::new(EventLog::new()),
            event_tx,
            degraded_subsystems,
        });

        let _ = runtime.observatory.record(NewObservation {
            origin: BehaviorOrigin::Scripted,
            category: ObservationCategory::IdlePeriod,
            actor: Actor::System,
            summary: "clara-runtime initialized".to_string(),
            tokens_cost: 0,
            recorded_at: Utc::now(),
        });

        Ok(runtime)
    }

    /// Paths owned by this runtime instance.
    #[must_use]
    pub const fn paths(&self) -> &ClaraPaths {
        &self.paths
    }

    /// Configuration owned by this runtime instance.
    #[must_use]
    pub fn config(&self) -> ClaraConfig {
        self.config
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Update the runtime configuration live.
    pub fn configure(&self, new_config: ClaraConfig) {
        let mut guard = self
            .config
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = new_config;
    }

    /// Access the supervisor.
    #[must_use]
    pub const fn supervisor(&self) -> &Arc<Supervisor> {
        &self.supervisor
    }

    /// Access the central VRAM budget tracker.
    #[must_use]
    pub const fn vram_tracker(&self) -> &Arc<VramBudgetTracker> {
        &self.vram_tracker
    }

    /// Capture a point-in-time snapshot of tracked VRAM allocations.
    pub fn vram_snapshot(&self) -> Result<VramBudgetSnapshot> {
        self.vram_tracker
            .snapshot()
            .map_err(|e| RuntimeError::Unavailable(e.to_string()))
    }

    /// Reserve VRAM for a subsystem, evicting idle lower-priority models if needed.
    pub async fn reserve_vram(
        &self,
        id: &str,
        category: ModelCategory,
        requested_mib: u64,
        evictable: bool,
    ) -> Result<VramDecision> {
        self.vram_tracker
            .ensure_capacity_and_reserve(
                id,
                category,
                requested_mib,
                evictable,
                self.eviction_handler.as_ref(),
            )
            .await
            .map_err(|e| RuntimeError::Unavailable(e.to_string()))
    }

    /// Speak `text` through the wired local TTS stream sink (if voice is enabled).
    pub async fn speak_text(&self, text: &str) -> Result<()> {
        let Some(ref sink) = self.tts_sink else {
            return Err(RuntimeError::Unavailable(
                "voice TTS subsystem is not enabled or unavailable".to_string(),
            ));
        };
        let (cancel_tx, cancel_rx) = watch::channel(false);
        if let Ok(mut guard) = self.voice_cancel_tx.lock() {
            if let Some(prev) = guard.replace(cancel_tx) {
                let _ = prev.send(true);
            }
        }
        let (delta_tx, delta_rx) = mpsc::channel(16);
        let _ = delta_tx.send(text.to_string()).await;
        drop(delta_tx);
        let _ = self.emit_event(RuntimeEvent::VoiceStateChanged {
            state: "speaking".to_string(),
        });
        let res = sink.consume_deltas(delta_rx, cancel_rx).await;
        let _ = self.emit_event(RuntimeEvent::VoiceStateChanged {
            state: "idle".to_string(),
        });
        match res {
            Ok(_) => Ok(()),
            Err(clara_voice::VoiceError::Cancelled) => {
                let _ = self.emit_event(RuntimeEvent::VoiceBargeIn {
                    request_id: "voice-direct".to_string(),
                });
                Ok(())
            }
            Err(err) => Err(RuntimeError::Unavailable(err.to_string())),
        }
    }

    /// Cancel any active voice playback or synthesis (barge-in).
    pub fn cancel_voice(&self) {
        if let Ok(mut guard) = self.voice_cancel_tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(true);
            }
        }
    }

    /// Access the memory engine.
    #[must_use]
    pub const fn memory(&self) -> &Arc<MemoryEngine> {
        &self.memory
    }

    /// Access the temporal store.
    #[must_use]
    pub const fn temporal(&self) -> &Arc<TemporalStore> {
        &self.temporal
    }

    /// Access the autonomy governor.
    #[must_use]
    pub const fn governor(&self) -> &Arc<AutonomyGovernor> {
        &self.governor
    }

    /// Access the observatory store.
    #[must_use]
    pub const fn observatory(&self) -> &Arc<ObservatoryStore> {
        &self.observatory
    }

    /// Access the library auto-checker.
    #[must_use]
    pub const fn library_checker(&self) -> &Arc<LibraryAutoChecker> {
        &self.library_checker
    }

    /// Access the curiosity engine.
    #[must_use]
    pub const fn curiosity(&self) -> &Arc<CuriosityEngine> {
        &self.curiosity
    }

    /// Access the bureau runtime.
    #[must_use]
    pub const fn bureau(&self) -> &Arc<BureauRuntime> {
        &self.bureau
    }

    /// Access the project manager.
    #[must_use]
    pub const fn projects(&self) -> &Arc<ProjectManager> {
        &self.projects
    }

    /// Access the autonomous goal generator.
    #[must_use]
    pub const fn goals(&self) -> &Arc<GoalGenerator> {
        &self.goals
    }

    /// Emit internal drive signals from [`CuriosityEngine`] and ingest them into
    /// [`GoalGenerator`] so autonomous cognition pulls ranked goals.
    pub fn sync_drives_to_goals(&self, now: DateTime<Utc>) -> Result<usize> {
        let signals = self.curiosity.emit_drive_signals(now)?;
        if signals.is_empty() {
            return Ok(0);
        }
        let ingested = self.goals.ingest_drive_signals(&signals, now)?;
        Ok(ingested.len())
    }

    /// Run memory consolidation & procedural pattern promotion, then route
    /// [`clara_core::ConsolidationFeedback`] upward to [`CuriosityEngine`] and [`GoalGenerator`].
    pub fn run_consolidation_cycle(
        &self,
        now: DateTime<Utc>,
    ) -> Result<clara_core::ConsolidationFeedback> {
        let (_summary, feedback) = self.memory.consolidate_and_promote(16, 2, now)?;
        self.curiosity.apply_consolidation_feedback(&feedback)?;
        self.goals.apply_consolidation_feedback(&feedback)?;
        Ok(feedback)
    }

    /// Access the durable conversation session store.
    #[must_use]
    pub const fn sessions(&self) -> &Arc<SessionStore> {
        &self.sessions
    }

    /// Access the shared inference scheduler if an inference backend is configured.
    #[must_use]
    pub const fn scheduler(&self) -> Option<&Arc<InferenceScheduler>> {
        self.scheduler.as_ref()
    }

    /// Access the cancellation registry.
    #[must_use]
    pub const fn cancellations(&self) -> &Arc<CancellationRegistry> {
        &self.cancellations
    }

    /// Subscribe to the runtime's internal shutdown signal (triggered by [`Self::shutdown`]).
    #[must_use]
    pub fn shutdown_rx(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    /// Emit a sequenced runtime event to both the bounded ring buffer and live subscribers.
    pub fn emit_event(&self, event: RuntimeEvent) -> RuntimeEventEnvelope {
        let env = {
            let mut log = self
                .events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            log.push(event)
        };
        let _ = self.event_tx.send(env.clone());
        env
    }

    /// Return all buffered events with `seq > since_seq`.
    #[must_use]
    pub fn events_since(&self, since_seq: u64) -> Vec<RuntimeEventEnvelope> {
        let log = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        log.since(since_seq)
    }

    /// Subscribe to live runtime events.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<RuntimeEventEnvelope> {
        self.event_tx.subscribe()
    }

    /// Compute the current [`RuntimeStatus`] snapshot.
    pub fn status(&self) -> Result<RuntimeStatus> {
        let autonomy_enabled = self.governor.control_state()? == AutonomyControlState::Enabled;
        let emergency_stopped = self.supervisor.store().is_emergency_stopped()?;
        let active_projects = self
            .projects
            .list_projects()?
            .into_iter()
            .filter(|p| p.status == ProjectStatus::Active)
            .count();
        let latest_event_seq = {
            let log = self
                .events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            log.latest_seq()
        };
        Ok(RuntimeStatus {
            autonomy_enabled,
            emergency_stopped,
            inference_ready: self.scheduler.is_some(),
            degraded_subsystems: self.degraded_subsystems.clone(),
            active_projects,
            latest_event_seq,
        })
    }

    /// Restore the latest durable session and its turns.
    pub fn restore_session(&self) -> Result<Option<(SessionRecord, Vec<TurnRecord>)>> {
        Ok(self.sessions.restore_latest_session()?)
    }

    /// Create a new durable session.
    pub fn new_session(&self, title: Option<&str>, fresh_context: bool) -> Result<SessionRecord> {
        let label = title.unwrap_or("Conversation");
        Ok(self
            .sessions
            .create_session(label, fresh_context, Utc::now())?)
    }

    /// List turns for a session.
    pub fn list_turns(
        &self,
        session_id: RecordId,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<TurnRecord>> {
        Ok(self.sessions.list_turns(session_id, limit, offset)?)
    }

    /// List all managed projects.
    pub fn list_projects(&self) -> Result<Vec<ManagedProject>> {
        Ok(self.projects.list_projects()?)
    }

    /// Persist a user turn, assemble a budgeted prompt, and stream inference through the
    /// shared `InferenceScheduler` with `UserInterrupt` priority.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn send_chat(
        self: &Arc<Self>,
        session_id: Option<RecordId>,
        request_id: String,
        content: &str,
        max_tokens: usize,
        temperature: f32,
        fresh_context: bool,
    ) -> Result<ChatDispatch> {
        let now = Utc::now();
        let session = match session_id {
            Some(id) => self
                .sessions
                .get_session(id)?
                .ok_or_else(|| RuntimeError::NotFound(format!("session {id}")))?,
            None => {
                if let Some((latest, _)) = self.sessions.restore_latest_session()? {
                    latest
                } else {
                    self.sessions
                        .create_session("Conversation", fresh_context, now)?
                }
            }
        };

        let Some(ref scheduler) = self.scheduler else {
            return Err(RuntimeError::Unavailable(
                "inference scheduler is not available".to_string(),
            ));
        };

        // Always persist the user turn before dispatching inference.
        let user_turn = self
            .sessions
            .submit_user_turn(session.id, &request_id, content, now)?;

        let cfg = self.config();
        let model_name = cfg
            .inference
            .default_model
            .clone()
            .unwrap_or_else(|| "default".to_string());
        let assistant_turn =
            self.sessions
                .begin_assistant_turn(session.id, &request_id, Some(&model_name), now)?;

        let current_turns = self.sessions.list_turns(session.id, usize::MAX, 0)?;
        let continuity_turns = if session.fresh_context {
            None
        } else {
            self.sessions
                .latest_completed_continuity(Some(session.id), 8)?
                .map(|(_, turns)| turns)
        };
        let memory_hits = self
            .memory
            .search_semantic(content, 5, AccessClass::PrivateUser, false, Some(now))
            .unwrap_or_default();

        let mut system_prompt = cfg.persona.assemble_chat_system_prompt(&cfg.persona_name);
        if let Ok(summaries) = self.sessions.list_active_summaries(session.id) {
            if !summaries.is_empty() {
                system_prompt.push_str("\n\nActive session summaries:\n");
                for summary in summaries {
                    let _ = writeln!(system_prompt, "- {}", summary.summary);
                }
            }
        }
        let messages = assemble_prompt_with_budget(
            &system_prompt,
            Some(&session),
            &current_turns,
            continuity_turns.as_deref(),
            &memory_hits,
            content,
            Some(&request_id),
            cfg.inference.max_context_tokens,
            None,
        );

        let cancel_rx = self.cancellations.register_chat(&request_id);
        let scheduler = Arc::clone(scheduler);
        let runtime = Arc::clone(self);
        let req_id_clone = request_id.clone();
        let user_content = content.to_string();
        let session_id_val = session.id;
        let user_turn_id = user_turn.id;
        let assistant_turn_id = assistant_turn.id;

        let chat_handle = tokio::spawn(async move {
            let (delta_tx, mut delta_rx) = mpsc::channel::<String>(64);
            let req = GenerateRequest {
                model: model_name,
                messages,
                max_tokens: max_tokens.max(1),
                temperature,
                stop_token_ids: Vec::new(),
                priority: InferencePriority::UserInterrupt,
                timeout: Duration::from_secs(120),
            };

            let submit_fut = scheduler.submit_stream(req, cancel_rx, delta_tx);
            tokio::pin!(submit_fut);

            let mut partial = String::new();
            let mut delta_count: usize = 0;
            let mut rx_open = true;

            let outcome = loop {
                if rx_open {
                    tokio::select! {
                        maybe_delta = delta_rx.recv() => {
                            if let Some(delta) = maybe_delta {
                                partial.push_str(&delta);
                                delta_count = delta_count.saturating_add(1);
                                runtime.emit_event(RuntimeEvent::ChatDelta {
                                    request_id: req_id_clone.clone(),
                                    delta,
                                });
                                if delta_count % CHECKPOINT_DELTA_INTERVAL == 0 {
                                    let _ = runtime.sessions.checkpoint_assistant_turn(
                                        assistant_turn_id,
                                        &partial,
                                        Utc::now(),
                                    );
                                }
                            } else {
                                rx_open = false;
                            }
                        }
                        res = &mut submit_fut => {
                            break res;
                        }
                    }
                } else {
                    break submit_fut.await;
                }
            };

            // Drain any remaining buffered deltas after submit_stream resolves.
            while let Ok(delta) = delta_rx.try_recv() {
                partial.push_str(&delta);
                runtime.emit_event(RuntimeEvent::ChatDelta {
                    request_id: req_id_clone.clone(),
                    delta,
                });
            }

            runtime.cancellations.remove_chat(&req_id_clone);

            match outcome {
                Ok(resp) => {
                    let final_content = if resp.content.is_empty() {
                        partial
                    } else {
                        resp.content
                    };
                    let prompt_tokens = u64::try_from(resp.usage.prompt_tokens).unwrap_or(u64::MAX);
                    let completion_tokens =
                        u64::try_from(resp.usage.completion_tokens).unwrap_or(u64::MAX);
                    let reasoning_tokens = resp.reasoning_tokens;
                    let ttft_ms = Some(resp.ttft_ms);
                    let total_ms = resp.total_ms;

                    if let Err(err) = runtime.sessions.finish_assistant_turn(
                        assistant_turn_id,
                        TurnStatus::Completed,
                        &final_content,
                        prompt_tokens,
                        completion_tokens,
                        reasoning_tokens,
                        ttft_ms,
                        total_ms,
                        Utc::now(),
                    ) {
                        warn!(error = %err, "failed to finalize completed assistant turn");
                    }

                    let completed_at = Utc::now();
                    if let Err(err) = runtime.memory.write_record(NewMemory {
                        memory_class: MemoryClass::Episodic,
                        content: format!("User: {user_content}"),
                        subject_key: None,
                        actor: Actor::User,
                        source_provenance: "live_chat".to_string(),
                        untrusted_source: false,
                        observed_at: completed_at,
                        valid_from: Some(completed_at),
                        valid_until: None,
                        confidence: 1.0,
                        verification_status: VerificationStatus::Verified,
                        access_class: AccessClass::Internal,
                        project_id: None,
                        event_id: None,
                        idempotency_key: Some(format!("chat:{session_id_val}:{req_id_clone}:user")),
                    }) {
                        warn!(error = %err, "failed to persist user episodic memory");
                    }
                    if let Err(err) = runtime.memory.write_record(NewMemory {
                        memory_class: MemoryClass::Episodic,
                        content: format!("Clara: {final_content}"),
                        subject_key: None,
                        actor: Actor::Clara,
                        source_provenance: "live_chat".to_string(),
                        untrusted_source: false,
                        observed_at: completed_at,
                        valid_from: Some(completed_at),
                        valid_until: None,
                        confidence: 1.0,
                        verification_status: VerificationStatus::Verified,
                        access_class: AccessClass::Internal,
                        project_id: None,
                        event_id: None,
                        idempotency_key: Some(format!(
                            "chat:{session_id_val}:{req_id_clone}:assistant"
                        )),
                    }) {
                        warn!(error = %err, "failed to persist assistant episodic memory");
                    }

                    runtime.emit_event(RuntimeEvent::ChatCompleted {
                        request_id: req_id_clone,
                        session_id: session_id_val,
                        user_turn_id,
                        assistant_turn_id,
                        content: final_content,
                        ttft_ms,
                        total_ms,
                        prompt_tokens,
                        completion_tokens,
                        reasoning_tokens,
                    });
                }
                Err(InferenceError::Cancelled) => {
                    if let Err(err) = runtime.sessions.finish_assistant_turn(
                        assistant_turn_id,
                        TurnStatus::Cancelled,
                        &partial,
                        0,
                        0,
                        0,
                        None,
                        0.0,
                        Utc::now(),
                    ) {
                        warn!(error = %err, "failed to finalize cancelled assistant turn");
                    }
                    runtime.emit_event(RuntimeEvent::ChatCancelled {
                        request_id: req_id_clone,
                        partial_content: partial,
                    });
                }
                Err(err) => {
                    if let Err(finish_err) = runtime.sessions.finish_assistant_turn(
                        assistant_turn_id,
                        TurnStatus::Failed,
                        &partial,
                        0,
                        0,
                        0,
                        None,
                        0.0,
                        Utc::now(),
                    ) {
                        warn!(error = %finish_err, "failed to finalize failed assistant turn");
                    }
                    runtime.emit_event(RuntimeEvent::ChatFailed {
                        request_id: req_id_clone,
                        error: err.to_string(),
                        partial_content: partial,
                    });
                }
            }
        });

        {
            let mut handles = self
                .chat_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            handles.retain(|h| !h.is_finished());
            handles.push(chat_handle);
        }

        Ok(ChatDispatch {
            session_id: session.id,
            user_turn_id: user_turn.id,
            request_id,
        })
    }

    /// Cancel an active chat request by `request_id`.
    pub fn cancel_chat(&self, request_id: &str) -> bool {
        self.cancellations.cancel_chat(request_id)
    }

    /// Evaluate active projects under governor and emergency-stop gates.
    ///
    /// Skips any blocked project so other eligible `Active` projects can advance, and stays
    /// idle without spending tokens when no eligible project exists.
    pub fn evaluate_projects(&self) -> Result<(Option<RecordId>, String)> {
        if self.governor.control_state()? != AutonomyControlState::Enabled {
            return Ok((None, "autonomy governor not enabled".to_string()));
        }
        if self.supervisor.store().is_emergency_stopped()? {
            return Ok((None, "emergency stop active".to_string()));
        }

        let active_projects: Vec<ManagedProject> = self
            .projects
            .list_projects()?
            .into_iter()
            .filter(|p| p.status == ProjectStatus::Active)
            .collect();

        if active_projects.is_empty() {
            return Ok((None, "no active projects".to_string()));
        }

        for project in active_projects {
            let cancel_rx = self.cancellations.register_project(project.id);
            if *cancel_rx.borrow() {
                self.cancellations.remove_project(project.id);
                debug!(
                    project_id = %project.id,
                    "project cancelled before step; skipping"
                );
                continue;
            }
            let step_res =
                self.projects
                    .step_project_governed(project.id, &self.governor, Utc::now());
            let cancelled = *cancel_rx.borrow();
            self.cancellations.remove_project(project.id);
            if cancelled {
                debug!(
                    project_id = %project.id,
                    "project cancelled during step; skipping"
                );
                continue;
            }

            match step_res {
                Ok(updated) => {
                    self.emit_event(RuntimeEvent::ProjectUpdated {
                        project_id: updated.id,
                        status: updated.status,
                    });
                    if updated.status == ProjectStatus::Suspended {
                        debug!(
                            project_id = %updated.id,
                            "project blocked/suspended; checking next eligible project"
                        );
                        continue;
                    }
                    let summary = format!(
                        "advanced project '{}' ({})",
                        updated.title,
                        updated.status.as_str()
                    );
                    self.emit_event(RuntimeEvent::AutonomyActivity {
                        summary: summary.clone(),
                    });
                    return Ok((Some(updated.id), summary));
                }
                Err(err) => {
                    warn!(
                        project_id = %project.id,
                        error = %err,
                        "project step failed/blocked; skipping to next eligible project"
                    );
                }
            }
        }

        Ok((None, "all active projects blocked or idle".to_string()))
    }

    /// Stop a project, cancelling any active project token and emitting `ProjectUpdated`.
    pub fn stop_project(&self, project_id: RecordId, reason: Option<&str>) -> Result<u64> {
        self.cancellations.cancel_project(project_id);
        let gen = self.projects.stop_project_with_reason(
            project_id,
            &Actor::Clara,
            reason,
            Utc::now(),
        )?;
        self.emit_event(RuntimeEvent::ProjectUpdated {
            project_id,
            status: ProjectStatus::Stopped,
        });
        Ok(gen)
    }

    /// Resume a stopped project back to `Active` and emit `ProjectUpdated`.
    pub fn resume_project(&self, project_id: RecordId) -> Result<u64> {
        let gen = self
            .projects
            .resume_project(project_id, &Actor::Clara, Utc::now())?;
        self.emit_event(RuntimeEvent::ProjectUpdated {
            project_id,
            status: ProjectStatus::Active,
        });
        Ok(gen)
    }

    /// Toggle the global emergency stop state on the supervisor.
    pub async fn toggle_emergency_stop(&self) -> Result<bool> {
        let stopped = self.supervisor.store().is_emergency_stopped()?;
        let new_state = if stopped {
            self.supervisor.clear_emergency_stop().await?;
            false
        } else {
            self.supervisor
                .trigger_emergency_stop("runtime emergency stop toggled")
                .await?;
            self.cancellations.cancel_all();
            true
        };
        if let Ok(status) = self.status() {
            self.emit_event(RuntimeEvent::StatusUpdated(status));
        }
        Ok(new_state)
    }

    /// Shut down workers, save supervisor state, and release the namespace lock.
    pub async fn shutdown(&self) -> Result<()> {
        let _ = self.shutdown_tx.send(true);
        self.cancellations.cancel_all();

        let handle = {
            let mut guard = self.worker_handle.lock().await;
            guard.take()
        };
        if let Some(mut h) = handle {
            match tokio::time::timeout(Duration::from_secs(5), &mut h).await {
                Ok(Ok(())) => {}
                Ok(Err(err)) => warn!(error = %err, "scheduler worker join error"),
                Err(_) => {
                    warn!("scheduler worker did not exit within 5s; aborting");
                    h.abort();
                }
            }
        }

        let chat_handles = {
            let mut guard = self
                .chat_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.retain(|h| !h.is_finished());
            std::mem::take(&mut *guard)
        };
        for mut h in chat_handles {
            match tokio::time::timeout(Duration::from_secs(5), &mut h).await {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if !err.is_cancelled() {
                        warn!(error = %err, "chat task join error");
                    }
                }
                Err(_) => {
                    warn!("chat task did not exit within 5s; aborting");
                    h.abort();
                }
            }
        }

        self.supervisor.shutdown().await?;

        let lock = {
            let mut guard = self
                .lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.take()
        };
        drop(lock);

        info!("clara-runtime shut down cleanly");
        Ok(())
    }
}

fn resolve_llama_urls(config: &ClaraConfig) -> (String, String) {
    let raw = ["LLAMA_SERVER_URL", "DREADNOUGHT_URL"]
        .into_iter()
        .find_map(|key| {
            std::env::var(key)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            config
                .inference
                .endpoint
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .unwrap_or_else(|| DEFAULT_LLAMA_SERVER_URL.to_string());
    let base = raw.trim_end_matches('/').to_string();
    let health = format!("{base}/health");
    (base, health)
}

async fn probe_llama_server(health_url: &str) -> bool {
    let Some(rest) = health_url
        .strip_prefix("http://")
        .or_else(|| health_url.strip_prefix("https://"))
    else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    if host_port.is_empty() {
        return false;
    }
    matches!(
        tokio::time::timeout(
            Duration::from_millis(LLAMA_PROBE_TIMEOUT_MS),
            tokio::net::TcpStream::connect(host_port),
        )
        .await,
        Ok(Ok(_))
    )
}
