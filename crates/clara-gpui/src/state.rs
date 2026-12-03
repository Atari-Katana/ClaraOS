//! Pure-Rust state machine, bounded transcript, and atomic XDG configuration.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, Utc};
use clara_conversation::{SessionRecord, TurnRecord, TurnStatus};
use clara_core::temporal::RecordId;
use clara_core::{AffectiveState, ClaraConfig, ClaraPaths, EmotionLabel};
#[allow(unused_imports)]
use clara_diagnostics::{
    CheckDefinition, CheckOutcome, CheckResult, DiagnosticProgressEvent, DiagnosticRunRecord,
    ExportFormat, RepairActionKind, RepairDescriptor, RepairOutcome, RepairPlan, RunAggregate,
    RunProfile,
};
use clara_governor::{AutonomyControlState, DeletionPlan, RetentionPolicy};
use clara_inference::ChatMessage;
use clara_memory::MemoryRecord;
use clara_runtime::{ContextStatusSnapshot, LibraryStatusSnapshot};
use clara_supervisor::LifecycleState;
use serde::{Deserialize, Serialize};

/// Default bounded number of recent messages rendered in the transcript view.
pub const DEFAULT_RENDER_WINDOW: usize = 120;
/// Number of additional earlier messages revealed per click of "Show earlier".
pub const RENDER_WINDOW_STEP: usize = 60;
/// Minimum allowed UI text size (px).
pub const MIN_FONT_SIZE_PX: f32 = 12.0;
/// Maximum allowed UI text size (px).
pub const MAX_FONT_SIZE_PX: f32 = 24.0;
/// Default UI text size (px).
pub const DEFAULT_FONT_SIZE_PX: f32 = 15.0;

/// Live connection & activity state displayed in the status bar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionState {
    Disconnected,
    Connecting,
    Ready,
    Generating,
    Cancelling,
    Error(String),
}

impl ConnectionState {
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Disconnected => "Disconnected".to_string(),
            Self::Connecting => "Connecting".to_string(),
            Self::Ready => "Ready".to_string(),
            Self::Generating => "Generating".to_string(),
            Self::Cancelling => "Cancelling".to_string(),
            Self::Error(msg) => format!("Error: {msg}"),
        }
    }
}

/// Speaker role in the session transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageRole {
    User,
    Clara,
}

impl MessageRole {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::User => "You",
            Self::Clara => "Clara Pennington",
        }
    }
}

/// Completion state of a transcript entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MessageStatus {
    Streaming,
    Complete,
    Interrupted,
    #[allow(dead_code)]
    Error(String),
}

/// One entry in the session-only conversation transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptMessage {
    pub id: u64,
    pub request_id: u64,
    pub role: MessageRole,
    pub content: String,
    pub status: MessageStatus,
    pub timestamp: DateTime<Utc>,
    pub ttft_ms: Option<f64>,
    pub first_rendered_text_ms: Option<f64>,
    pub total_ms: Option<f64>,
    pub tokens_generated: Option<usize>,
}

/// Compact summary of an autonomous or requested project for the Autonomy tab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutonomyProjectSummary {
    pub id: String,
    pub title: String,
    pub goal: String,
    pub ownership_label: String,
    pub status: String,
    pub next_action: String,
    pub last_verified_result: Option<String>,
    pub artifact_paths: Vec<String>,
    pub evidence_summary: Option<String>,
}

/// Summary of a pending Governor approval (`COST` / `DELETE`) for the Autonomy tab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingApprovalSummary {
    pub id: String,
    pub categories: Vec<String>,
    pub action_kind: String,
    pub purpose: String,
    pub proposed_effects: Vec<String>,
    pub created_at: DateTime<Utc>,
}

/// Events sent from the background `InferAdapter` to the GPUI UI thread.
#[derive(Debug, Clone)]
pub enum BackendEvent {
    HealthUpdated {
        connected: bool,
        model_id: Option<String>,
        speculative_enabled: bool,
        spec_depth: usize,
        radix_hit_rate: Option<f64>,
        kv_free_pages: Option<usize>,
        kv_utilization_ratio: Option<f64>,
        emergency_stopped: bool,
        lifecycle_state: LifecycleState,
        error: Option<String>,
    },
    ResourcesUpdated(HostResources),
    StreamDelta {
        request_id: u64,
        text_delta: String,
        tokens_so_far: usize,
        ttft_ms: Option<f64>,
    },
    StreamCompleted {
        request_id: u64,
        tokens_generated: usize,
        ttft_ms: Option<f64>,
        total_ms: f64,
    },
    StreamCancelled {
        request_id: u64,
        partial_tokens: usize,
    },
    StreamFailed {
        request_id: u64,
        error: String,
        had_partial_output: bool,
    },
    EmergencyStopUpdated {
        active: bool,
        lifecycle_state: LifecycleState,
        error: Option<String>,
    },
    AutonomySnapshot {
        control_state: AutonomyControlState,
        projects: Vec<AutonomyProjectSummary>,
        pending_approvals: Vec<PendingApprovalSummary>,
        last_activity_summary: String,
        runtime_mode: String,
    },
    LibraryIngested {
        summary: String,
    },
    LibraryStatusUpdated(LibraryStatusSnapshot),
    LibraryError(String),
    SessionRestored {
        session: Option<SessionRecord>,
        turns: Vec<TurnRecord>,
    },
    DiagnosticsHistoryLoaded {
        runs: Vec<DiagnosticRunRecord>,
        repairs: Vec<RepairOutcome>,
        actions: Vec<RepairDescriptor>,
        manifest: Vec<CheckDefinition>,
    },
    DiagnosticsStarted {
        run_id: String,
        profile: RunProfile,
        planned_total: usize,
        planned_checks: Vec<String>,
    },
    DiagnosticsProgress {
        run_id: String,
        completed: usize,
        total: usize,
        current_check: Option<String>,
        result: Option<CheckResult>,
        log_line: Option<String>,
    },
    DiagnosticsFinished {
        run: DiagnosticRunRecord,
    },
    DiagnosticsFailed {
        run_id: Option<String>,
        error: String,
    },
    RepairPreviewed {
        plan: RepairPlan,
    },
    RepairApplied {
        outcome: RepairOutcome,
    },
    DiagnosticReportExported {
        run_id: String,
        path: PathBuf,
        format: ExportFormat,
    },
    ContextStatusUpdated(ContextStatusSnapshot),
    AffectiveStateUpdated {
        state: AffectiveState,
        label: EmotionLabel,
    },
    MemorySourcesLoaded(Vec<MemoryRecord>),
    MemoryActionCompleted {
        message: String,
    },
    RetentionPolicyUpdated(RetentionPolicy),
    RetentionSweepPreviewed(DeletionPlan),
    RetentionSweepExecuted {
        deleted_count: usize,
    },
    ContextCheckpointCreated {
        checkpoint_dir: String,
        files: Vec<String>,
    },
    ContextGovernanceError(String),
    OperationalStatus {
        #[allow(dead_code)]
        scope: clara_core::StatusScope,
        status_text: String,
        verified: bool,
    },
}

/// Measured host RAM and GPU VRAM telemetry (never fabricated or inferred).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(clippy::struct_field_names)]
pub struct HostResources {
    pub ram_used_mib: Option<u64>,
    pub ram_available_mib: Option<u64>,
    pub ram_total_mib: Option<u64>,
    pub vram_used_mib: Option<u64>,
    pub vram_free_mib: Option<u64>,
    pub vram_total_mib: Option<u64>,
}

/// Result of attempting to enqueue a new chat request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SendRejected {
    EmptyDraft,
    RequestAlreadyInFlight,
    EmergencyStopped,
}

/// Maximum number of transcript messages retained in a `ConversationState` session.
pub const MAX_CONVERSATION_MESSAGES: usize = 500;

/// Maximum number of live diagnostic log lines retained in [`DiagnosticsUiState`].
pub const MAX_DIAGNOSTIC_LOG_LINES: usize = 200;

/// UI state machine for the Maintenance & Repair diagnostics tab.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct DiagnosticsUiState {
    pub active_run_id: Option<String>,
    pub selected_profile: RunProfile,
    pub source_root: Option<PathBuf>,
    pub selected_checks: Vec<String>,
    pub expanded_check_id: Option<String>,
    pub progress_completed: usize,
    pub progress_total: usize,
    pub current_check: Option<String>,
    pub live_log: Vec<String>,
    pub live_results: Vec<CheckResult>,
    pub latest_run: Option<DiagnosticRunRecord>,
    pub history_runs: Vec<DiagnosticRunRecord>,
    pub repair_history: Vec<RepairOutcome>,
    pub available_actions: Vec<RepairDescriptor>,
    pub manifest: Vec<CheckDefinition>,
    pub pending_plan: Option<RepairPlan>,
    pub last_repair_outcome: Option<RepairOutcome>,
    pub status_message: Option<String>,
    pub is_running: bool,
    pub is_cancelling: bool,
}

impl Default for DiagnosticsUiState {
    fn default() -> Self {
        Self::new(None)
    }
}

impl DiagnosticsUiState {
    #[must_use]
    pub fn new(source_root: Option<PathBuf>) -> Self {
        Self {
            active_run_id: None,
            selected_profile: RunProfile::QuickCheck,
            source_root,
            selected_checks: Vec::new(),
            expanded_check_id: None,
            progress_completed: 0,
            progress_total: 0,
            current_check: None,
            live_log: Vec::new(),
            live_results: Vec::new(),
            latest_run: None,
            history_runs: Vec::new(),
            repair_history: Vec::new(),
            available_actions: Vec::new(),
            manifest: Vec::new(),
            pending_plan: None,
            last_repair_outcome: None,
            status_message: None,
            is_running: false,
            is_cancelling: false,
        }
    }

    /// Begin a new diagnostic run, returning `false` if one is already active.
    pub fn begin_run(&mut self, run_id: String, profile: RunProfile) -> bool {
        if self.is_running || self.active_run_id.is_some() {
            return false;
        }
        self.active_run_id = Some(run_id);
        self.selected_profile = profile;
        self.is_running = true;
        self.is_cancelling = false;
        self.progress_completed = 0;
        self.progress_total = 0;
        self.current_check = None;
        self.live_log.clear();
        self.live_results.clear();
        self.status_message = Some(format!("Starting {profile} diagnostics..."));
        true
    }

    /// Append a log line while enforcing the bounded [`MAX_DIAGNOSTIC_LOG_LINES`] cap.
    pub fn push_log_line(&mut self, line: String) {
        self.live_log.push(line);
        if self.live_log.len() > MAX_DIAGNOSTIC_LOG_LINES {
            let excess = self.live_log.len() - MAX_DIAGNOSTIC_LOG_LINES;
            self.live_log.drain(..excess);
        }
    }

    /// Apply a [`BackendEvent`] to the diagnostics state machine.
    ///
    /// Strictly ignores `DiagnosticsStarted`, `DiagnosticsProgress`, `DiagnosticsFinished`,
    /// and `DiagnosticsFailed` events whose `run_id` does not match `active_run_id` when active.
    #[allow(clippy::too_many_lines)]
    pub fn apply_event(&mut self, ev: &BackendEvent) -> bool {
        match ev {
            BackendEvent::DiagnosticsHistoryLoaded {
                runs,
                repairs,
                actions,
                manifest,
            } => {
                self.history_runs.clone_from(runs);
                if self.latest_run.is_none() {
                    self.latest_run = self.history_runs.first().cloned();
                }
                if !repairs.is_empty() {
                    self.repair_history.clone_from(repairs);
                }
                self.available_actions.clone_from(actions);
                self.manifest.clone_from(manifest);
                true
            }
            BackendEvent::DiagnosticsStarted {
                run_id,
                profile,
                planned_total,
                planned_checks,
            } => {
                if self.active_run_id.as_deref() != Some(run_id.as_str()) {
                    return false;
                }
                self.selected_profile = *profile;
                self.progress_total = *planned_total;
                self.progress_completed = 0;
                self.is_running = true;
                if !planned_checks.is_empty() {
                    self.push_log_line(format!("Planned checks: {}", planned_checks.join(", ")));
                }
                self.status_message =
                    Some(format!("Running {profile} ({planned_total} checks)..."));
                true
            }
            BackendEvent::DiagnosticsProgress {
                run_id,
                completed,
                total,
                current_check,
                result,
                log_line,
            } => {
                if self.active_run_id.as_deref() != Some(run_id.as_str()) {
                    return false;
                }
                self.progress_completed = *completed;
                self.progress_total = *total;
                self.current_check.clone_from(current_check);
                if let Some(res) = result {
                    if let Some(existing) = self
                        .live_results
                        .iter_mut()
                        .find(|r| r.check_id == res.check_id)
                    {
                        *existing = res.clone();
                    } else {
                        self.live_results.push(res.clone());
                    }
                }
                if let Some(line) = log_line {
                    self.push_log_line(line.clone());
                }
                true
            }
            BackendEvent::DiagnosticsFinished { run } => {
                if self.active_run_id.as_deref() != Some(run.run_id.as_str()) {
                    return false;
                }
                self.is_running = false;
                self.is_cancelling = false;
                self.active_run_id = None;
                self.current_check = None;
                self.progress_completed = run.results.len();
                self.progress_total = run.planned_checks.len();
                self.latest_run = Some(run.clone());
                self.history_runs.retain(|r| r.run_id != run.run_id);
                self.history_runs.insert(0, run.clone());
                self.history_runs.truncate(50);
                self.status_message = Some(format!(
                    "Diagnostics finished: {} ({} checks)",
                    run.aggregate,
                    run.results.len()
                ));
                true
            }
            BackendEvent::DiagnosticsFailed { run_id, error } => {
                if let Some(rid) = run_id {
                    if self.active_run_id.as_deref() != Some(rid.as_str()) {
                        return false;
                    }
                    self.is_running = false;
                    self.is_cancelling = false;
                    self.active_run_id = None;
                    self.current_check = None;
                } else if self.active_run_id.is_some() {
                    return false;
                }
                self.status_message = Some(format!("Diagnostics error: {error}"));
                true
            }
            BackendEvent::RepairPreviewed { plan } => {
                self.pending_plan = Some(plan.clone());
                self.status_message =
                    Some(format!("Repair preview ready: {}", plan.proposed_summary));
                true
            }
            BackendEvent::RepairApplied { outcome } => {
                self.pending_plan = None;
                self.last_repair_outcome = Some(outcome.clone());
                self.repair_history.insert(0, outcome.clone());
                self.repair_history.truncate(50);
                self.status_message =
                    Some(format!("Repair {:?}: {}", outcome.status, outcome.message));
                true
            }
            BackendEvent::DiagnosticReportExported {
                run_id,
                path,
                format,
            } => {
                self.status_message = Some(format!(
                    "Exported {format:?} report for {run_id} to {}",
                    path.display()
                ));
                true
            }
            _ => false,
        }
    }

    /// Returns `true` if the latest run is stale relative to current config or source root.
    #[must_use]
    pub fn is_latest_run_stale(&self, current_config_hash: Option<&str>) -> bool {
        let Some(ref run) = self.latest_run else {
            return false;
        };
        if run.stale_reason.is_some() || run.ended_at.is_none() {
            return true;
        }
        if run.source_root != self.source_root {
            return true;
        }
        if let Some(hash) = current_config_hash {
            if run.config_hash != hash {
                return true;
            }
        }
        false
    }
}

/// UI state for Context & Memory governance controls.
#[derive(Debug, Clone, Default)]
pub struct ContextGovernanceState {
    pub status: Option<ContextStatusSnapshot>,
    pub affective_state: Option<AffectiveState>,
    pub emotion_label: Option<EmotionLabel>,
    pub memory_sources: Vec<MemoryRecord>,
    pub preview_plan: Option<DeletionPlan>,
    pub last_checkpoint: Option<(String, Vec<String>)>,
    pub last_notice: Option<String>,
    pub last_error: Option<String>,
}

impl ContextGovernanceState {
    /// Apply a `BackendEvent` if it relates to Context & Memory governance.
    pub fn apply_event(&mut self, event: &BackendEvent) -> bool {
        match event {
            BackendEvent::ContextStatusUpdated(snapshot) => {
                self.status = Some(snapshot.clone());
                self.affective_state = Some(snapshot.affective_state);
                self.emotion_label = Some(snapshot.emotion_label);
                self.last_error = None;
                true
            }
            BackendEvent::AffectiveStateUpdated { state, label } => {
                self.affective_state = Some(*state);
                self.emotion_label = Some(*label);
                if let Some(ref mut status) = self.status {
                    status.affective_state = *state;
                    status.emotion_label = *label;
                }
                self.last_error = None;
                true
            }
            BackendEvent::MemorySourcesLoaded(records) => {
                self.memory_sources.clone_from(records);
                self.last_error = None;
                true
            }
            BackendEvent::MemoryActionCompleted { message } => {
                self.last_notice = Some(message.clone());
                self.last_error = None;
                true
            }
            BackendEvent::RetentionPolicyUpdated(policy) => {
                if let Some(ref mut status) = self.status {
                    status.retention_policy = policy.clone();
                }
                self.last_notice = Some(if policy.enabled {
                    format!("Retention policy updated (v{}).", policy.policy_version)
                } else {
                    "Retention policy revoked (default-deny).".to_string()
                });
                self.last_error = None;
                true
            }
            BackendEvent::RetentionSweepPreviewed(plan) => {
                self.last_notice = Some(format!(
                    "Previewed retention sweep: {} item(s), {} bytes.",
                    plan.items.len(),
                    plan.total_uncompressed_bytes
                ));
                self.preview_plan = Some(plan.clone());
                self.last_error = None;
                true
            }
            BackendEvent::RetentionSweepExecuted { deleted_count } => {
                self.preview_plan = None;
                self.last_notice = Some(format!(
                    "Retention sweep executed: {deleted_count} record(s) tombstoned."
                ));
                self.last_error = None;
                true
            }
            BackendEvent::ContextCheckpointCreated {
                checkpoint_dir,
                files,
            } => {
                self.last_notice = Some(format!(
                    "Checkpoint created ({} files) at {checkpoint_dir}",
                    files.len()
                ));
                self.last_checkpoint = Some((checkpoint_dir.clone(), files.clone()));
                self.last_error = None;
                true
            }
            BackendEvent::ContextGovernanceError(err) => {
                self.last_error = Some(err.clone());
                self.last_notice = None;
                true
            }
            _ => false,
        }
    }
}

/// UI state for the Library tab and drag-and-drop ingestion.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LibraryUiState {
    pub library_dir: String,
    pub files: Vec<String>,
    pub last_ingested_files: usize,
    pub last_skipped_files: usize,
    pub last_chunks_created: usize,
    pub warnings: Vec<String>,
    pub status_message: Option<String>,
    pub in_flight: bool,
}

impl LibraryUiState {
    /// Apply a `BackendEvent` if it relates to the local document library.
    pub fn apply_event(&mut self, event: &BackendEvent) -> bool {
        match event {
            BackendEvent::LibraryStatusUpdated(snapshot) => {
                self.library_dir.clone_from(&snapshot.library_dir);
                self.files.clone_from(&snapshot.files);
                self.last_ingested_files = snapshot.ingested_files;
                self.last_skipped_files = snapshot.skipped_files;
                self.last_chunks_created = snapshot.chunks_created;
                self.warnings.clone_from(&snapshot.warnings);
                self.in_flight = false;
                self.status_message = Some(
                    if snapshot.ingested_files > 0 || snapshot.skipped_files > 0 {
                        format!(
                            "Ingested {} file(s) ({} chunk(s)), skipped {}. {} file(s) in library.",
                            snapshot.ingested_files,
                            snapshot.chunks_created,
                            snapshot.skipped_files,
                            snapshot.files.len()
                        )
                    } else {
                        format!("{} file(s) in library.", snapshot.files.len())
                    },
                );
                true
            }
            BackendEvent::LibraryError(err) => {
                self.in_flight = false;
                self.status_message = Some(format!("Library error: {err}"));
                true
            }
            _ => false,
        }
    }
}

/// Session-only conversation state with request-ID isolation and bounded rendering.
#[derive(Debug)]
pub struct ConversationState {
    pub messages: Vec<TranscriptMessage>,
    pub active_request_id: Option<u64>,
    pub current_session_id: Option<RecordId>,
    pub current_session_title: Option<String>,
    pub fresh_context: bool,
    session_nonce: String,
    next_id: u64,
    next_request_id: u64,
    pub rendered_limit: usize,
    /// Draft text restored into the composer when a request fails before streaming.
    pub pending_restored_draft: Option<String>,
    /// Most recently recorded time from submit to first painted assistant frame (ms).
    pub last_first_rendered_text_ms: Option<f64>,
    submitted_at: Option<(u64, std::time::Instant)>,
    first_text_present_pending_paint: Option<u64>,
}

impl Default for ConversationState {
    fn default() -> Self {
        Self::new()
    }
}

impl ConversationState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            messages: Vec::new(),
            active_request_id: None,
            current_session_id: None,
            current_session_title: None,
            fresh_context: false,
            session_nonce: uuid::Uuid::now_v7().to_string(),
            next_id: 1,
            next_request_id: 1,
            rendered_limit: DEFAULT_RENDER_WINDOW,
            pending_restored_draft: None,
            last_first_rendered_text_ms: None,
            submitted_at: None,
            first_text_present_pending_paint: None,
        }
    }

    /// Format a per-launch unique durable request ID for `SessionStore` while keeping `ui_request_id` for UI gating.
    #[must_use]
    pub fn durable_request_id(&self, ui_request_id: u64) -> String {
        format!("{}:{ui_request_id}", self.session_nonce)
    }

    /// Begin a new chat turn. Prevents duplicate submission while a request is active.
    pub fn begin_send(
        &mut self,
        draft: &str,
        system_prompt: &str,
        emergency_stopped: bool,
    ) -> Result<(u64, Vec<ChatMessage>), SendRejected> {
        if emergency_stopped {
            return Err(SendRejected::EmergencyStopped);
        }
        if self.active_request_id.is_some() {
            return Err(SendRejected::RequestAlreadyInFlight);
        }
        let trimmed = draft.trim();
        if trimmed.is_empty() {
            return Err(SendRejected::EmptyDraft);
        }

        let req_id = self.next_request_id;
        self.next_request_id = self.next_request_id.saturating_add(1);
        self.active_request_id = Some(req_id);
        self.pending_restored_draft = None;
        self.submitted_at = Some((req_id, std::time::Instant::now()));
        self.first_text_present_pending_paint = None;

        let now = Utc::now();
        let user_id = self.alloc_id();
        self.messages.push(TranscriptMessage {
            id: user_id,
            request_id: req_id,
            role: MessageRole::User,
            content: trimmed.to_string(),
            status: MessageStatus::Complete,
            timestamp: now,
            ttft_ms: None,
            first_rendered_text_ms: None,
            total_ms: None,
            tokens_generated: None,
        });

        let mut prompt_messages = Vec::new();
        if !system_prompt.trim().is_empty() {
            prompt_messages.push(ChatMessage::system(system_prompt.trim().to_string()));
        }
        for msg in &self.messages {
            match msg.role {
                MessageRole::User => prompt_messages.push(ChatMessage::user(msg.content.clone())),
                MessageRole::Clara if !msg.content.trim().is_empty() => {
                    prompt_messages.push(ChatMessage::assistant(msg.content.clone()));
                }
                MessageRole::Clara => {}
            }
        }

        let assistant_id = self.alloc_id();
        self.messages.push(TranscriptMessage {
            id: assistant_id,
            request_id: req_id,
            role: MessageRole::Clara,
            content: String::new(),
            status: MessageStatus::Streaming,
            timestamp: now,
            ttft_ms: None,
            first_rendered_text_ms: None,
            total_ms: None,
            tokens_generated: Some(0),
        });

        self.trim_oldest_messages();

        Ok((req_id, prompt_messages))
    }

    fn trim_oldest_messages(&mut self) {
        if self.messages.len() > MAX_CONVERSATION_MESSAGES {
            let excess = self.messages.len() - MAX_CONVERSATION_MESSAGES;
            self.messages.drain(..excess);
        }
    }

    /// Apply a backend stream event, strictly ignoring stale events from superseded requests.
    /// Returns `true` if UI state changed.
    pub fn apply_event(&mut self, event: &BackendEvent) -> bool {
        match event {
            BackendEvent::StreamDelta {
                request_id,
                text_delta,
                tokens_so_far,
                ttft_ms,
            } => self.apply_stream_delta(*request_id, text_delta, *tokens_so_far, *ttft_ms),
            BackendEvent::StreamCompleted {
                request_id,
                tokens_generated,
                ttft_ms,
                total_ms,
            } => self.apply_stream_completed(*request_id, *tokens_generated, *ttft_ms, *total_ms),
            BackendEvent::StreamCancelled {
                request_id,
                partial_tokens,
            } => {
                if self.active_request_id != Some(*request_id) {
                    return false;
                }
                self.active_request_id = None;
                if let Some(msg) = self.find_assistant_mut(*request_id) {
                    msg.status = MessageStatus::Interrupted;
                    msg.tokens_generated = Some(*partial_tokens);
                    if msg.content.is_empty() {
                        msg.content = "[Response cancelled before first token]".to_string();
                    }
                    return true;
                }
                false
            }
            BackendEvent::StreamFailed {
                request_id,
                error,
                had_partial_output,
            } => {
                if self.active_request_id != Some(*request_id) {
                    return false;
                }
                self.active_request_id = None;
                if *had_partial_output {
                    if let Some(msg) = self.find_assistant_mut(*request_id) {
                        msg.status = MessageStatus::Interrupted;
                        msg.content.push_str("\n\n[Interrupted: ");
                        msg.content.push_str(error);
                        msg.content.push(']');
                        return true;
                    }
                } else {
                    // Recoverable failure before output: remove the empty assistant placeholder
                    // and restore the unsent user message to the composer so the user can retry.
                    let removed_assistant = self.messages.last().is_some_and(|m| {
                        m.request_id == *request_id && m.role == MessageRole::Clara
                    });
                    if removed_assistant {
                        self.messages.pop();
                    }
                    let popped_user =
                        if self.messages.last().is_some_and(|m| {
                            m.request_id == *request_id && m.role == MessageRole::User
                        }) {
                            self.messages.pop().map(|m| m.content)
                        } else {
                            None
                        };
                    if let Some(draft) = popped_user {
                        self.pending_restored_draft = Some(draft);
                    }
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    /// Slice of messages currently rendered (bounded for long histories).
    #[must_use]
    pub fn visible_messages(&self) -> &[TranscriptMessage] {
        let total = self.messages.len();
        if total <= self.rendered_limit {
            &self.messages
        } else {
            &self.messages[total - self.rendered_limit..]
        }
    }

    /// Number of older messages hidden above the bounded render window.
    #[must_use]
    pub fn hidden_message_count(&self) -> usize {
        self.messages.len().saturating_sub(self.rendered_limit)
    }

    /// Reveal another batch of earlier messages.
    pub fn reveal_earlier_messages(&mut self) {
        self.rendered_limit = self.rendered_limit.saturating_add(RENDER_WINDOW_STEP);
    }

    /// Restore transcript and session metadata from a durable `SessionStore` snapshot.
    /// Interrupted/streaming/pending/cancelled turns are marked honestly as `MessageStatus::Interrupted`.
    pub fn restore_from_session(
        &mut self,
        session: Option<&SessionRecord>,
        turns: Vec<TurnRecord>,
    ) {
        if self.active_request_id.is_some() {
            return;
        }
        self.current_session_id = session.as_ref().map(|s| s.id);
        self.current_session_title = session.as_ref().map(|s| s.title.clone());
        self.fresh_context = session.as_ref().is_some_and(|s| s.fresh_context);
        self.messages.clear();
        self.rendered_limit = DEFAULT_RENDER_WINDOW;
        self.pending_restored_draft = None;

        for turn in turns {
            let role = if turn.role == "user" {
                MessageRole::User
            } else {
                MessageRole::Clara
            };
            let status = match turn.status {
                TurnStatus::Completed => MessageStatus::Complete,
                TurnStatus::Pending
                | TurnStatus::Streaming
                | TurnStatus::Interrupted
                | TurnStatus::Cancelled => MessageStatus::Interrupted,
                TurnStatus::Failed => MessageStatus::Error("Turn failed".to_string()),
            };
            let content = if role == MessageRole::Clara
                && matches!(status, MessageStatus::Interrupted)
                && turn.content.trim().is_empty()
            {
                "[Interrupted before first token]".to_string()
            } else {
                turn.content
            };
            let request_id = turn.request_id.parse::<u64>().unwrap_or(0);
            if request_id >= self.next_request_id {
                self.next_request_id = request_id.saturating_add(1);
            }
            let id = self.alloc_id();
            let tokens_generated = if role == MessageRole::Clara && turn.completion_tokens > 0 {
                usize::try_from(turn.completion_tokens).ok()
            } else {
                None
            };
            self.messages.push(TranscriptMessage {
                id,
                request_id,
                role,
                content,
                status,
                timestamp: turn.updated_at,
                ttft_ms: turn.ttft_ms,
                first_rendered_text_ms: None,
                total_ms: turn.total_ms,
                tokens_generated,
            });
        }

        self.trim_oldest_messages();
    }

    fn apply_stream_delta(
        &mut self,
        request_id: u64,
        text_delta: &str,
        tokens_so_far: usize,
        ttft_ms: Option<f64>,
    ) -> bool {
        if self.active_request_id != Some(request_id) {
            return false;
        }
        let mut should_arm = false;
        let updated = if let Some(msg) = self.find_assistant_mut(request_id) {
            msg.content.push_str(text_delta);
            msg.tokens_generated = Some(tokens_so_far);
            if msg.ttft_ms.is_none() {
                msg.ttft_ms = ttft_ms;
            }
            should_arm = !text_delta.is_empty() && msg.first_rendered_text_ms.is_none();
            true
        } else {
            false
        };
        if should_arm {
            self.arm_pending_first_paint(request_id);
        }
        updated
    }

    fn apply_stream_completed(
        &mut self,
        request_id: u64,
        tokens_generated: usize,
        ttft_ms: Option<f64>,
        total_ms: f64,
    ) -> bool {
        if self.active_request_id != Some(request_id) {
            return false;
        }
        self.active_request_id = None;
        let mut should_arm = false;
        let updated = if let Some(msg) = self.find_assistant_mut(request_id) {
            msg.status = MessageStatus::Complete;
            msg.tokens_generated = Some(tokens_generated);
            if msg.ttft_ms.is_none() {
                msg.ttft_ms = ttft_ms;
            }
            msg.total_ms = Some(total_ms);
            should_arm = !msg.content.is_empty() && msg.first_rendered_text_ms.is_none();
            true
        } else {
            false
        };
        if should_arm {
            self.arm_pending_first_paint(request_id);
        }
        updated
    }

    fn arm_pending_first_paint(&mut self, request_id: u64) {
        if self.first_text_present_pending_paint != Some(request_id) {
            self.first_text_present_pending_paint = Some(request_id);
        }
    }

    /// Returns the `request_id` whose assistant text is present in the transcript and awaiting
    /// its first painted GPUI frame, if any.
    #[must_use]
    pub const fn pending_first_paint_request_id(&self) -> Option<u64> {
        self.first_text_present_pending_paint
    }

    /// Record the elapsed time from prompt submission to the first GPUI-painted frame containing
    /// non-empty assistant text for `request_id`. Returns `Some(ms)` at most once per request.
    pub fn mark_first_frame_painted(&mut self, request_id: u64) -> Option<f64> {
        let submitted = self
            .submitted_at
            .and_then(|(id, instant)| (id == request_id).then_some(instant))?;
        let msg = self.find_assistant_mut(request_id)?;
        if msg.content.is_empty() || msg.first_rendered_text_ms.is_some() {
            if self.first_text_present_pending_paint == Some(request_id) {
                self.first_text_present_pending_paint = None;
            }
            return None;
        }
        let elapsed_ms = submitted.elapsed().as_secs_f64() * 1000.0;
        msg.first_rendered_text_ms = Some(elapsed_ms);
        self.last_first_rendered_text_ms = Some(elapsed_ms);
        if self.first_text_present_pending_paint == Some(request_id) {
            self.first_text_present_pending_paint = None;
        }
        Some(elapsed_ms)
    }

    /// Look up the assistant `TranscriptMessage` for `request_id`.
    #[must_use]
    pub fn assistant_message(&self, request_id: u64) -> Option<&TranscriptMessage> {
        self.messages
            .iter()
            .rev()
            .find(|m| m.request_id == request_id && m.role == MessageRole::Clara)
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn find_assistant_mut(&mut self, request_id: u64) -> Option<&mut TranscriptMessage> {
        self.messages
            .iter_mut()
            .rev()
            .find(|m| m.request_id == request_id && m.role == MessageRole::Clara)
    }
}

/// Reasoning effort setting controlled by the composer dropdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    #[default]
    Off,
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    /// Ordered labels displayed in the composer dropdown.
    pub const ALL_LABELS: [&'static str; 4] = ["Off", "Low", "Medium", "High"];

    /// Human-readable label for the selected reasoning effort.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
        }
    }

    /// Zero-based index into [`Self::ALL_LABELS`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Low => 1,
            Self::Medium => 2,
            Self::High => 3,
        }
    }

    /// Parse from the dropdown item label.
    #[must_use]
    pub fn from_label(label: &str) -> Self {
        match label.trim().to_ascii_lowercase().as_str() {
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            _ => Self::Off,
        }
    }

    /// Response token budget scaled by the selected reasoning level.
    #[must_use]
    pub const fn max_tokens(self) -> usize {
        match self {
            Self::Off => 1024,
            Self::Low => 1280,
            Self::Medium => 1536,
            Self::High => 2048,
        }
    }

    /// Optional system-prompt guidance appended when reasoning effort is enabled.
    #[must_use]
    pub const fn prompt_directive(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Low => Some(
                "REASONING EFFORT (LOW): Think briefly through key constraints before answering concisely.",
            ),
            Self::Medium => Some(
                "REASONING EFFORT (MEDIUM): Reason carefully step-by-step about trade-offs and edge cases before giving a clear answer.",
            ),
            Self::High => Some(
                "REASONING EFFORT (HIGH): Perform thorough, deliberate analysis—check assumptions, edge cases, and alternatives—before presenting your response.",
            ),
        }
    }
}

/// GPUI-specific interface preferences persisted in `$CLARA_CONFIG_DIR/clara-gpui.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiPreferences {
    /// Configurable local path to Clara's single portrait image.
    pub portrait_path: Option<String>,
    /// Transcript & composer font size in logical pixels (`12.0..=24.0`).
    pub font_size_px: f32,
    /// Follow new streamed output automatically when already at the bottom.
    pub auto_scroll: bool,
    /// Show detailed resource/telemetry metrics in the sidebar.
    pub show_telemetry: bool,
    /// Reasoning effort toggle & level (`off`, `low`, `medium`, `high`).
    pub reasoning_effort: ReasoningEffort,
}

impl Default for UiPreferences {
    fn default() -> Self {
        Self {
            portrait_path: default_portrait_candidate(),
            font_size_px: DEFAULT_FONT_SIZE_PX,
            auto_scroll: true,
            show_telemetry: true,
            reasoning_effort: ReasoningEffort::Off,
        }
    }
}

impl UiPreferences {
    /// Validate interface preference bounds.
    pub fn validate(&self) -> Result<(), String> {
        if !self.font_size_px.is_finite()
            || !(MIN_FONT_SIZE_PX..=MAX_FONT_SIZE_PX).contains(&self.font_size_px)
        {
            return Err(format!(
                "Text size must be between {MIN_FONT_SIZE_PX} and {MAX_FONT_SIZE_PX} px"
            ));
        }
        Ok(())
    }
}

/// Combined loaded preferences and any diagnostic for malformed configuration files.
#[derive(Debug, Clone)]
pub struct LoadedSettings {
    pub paths: ClaraPaths,
    pub core_config: ClaraConfig,
    pub ui_prefs: UiPreferences,
    pub core_config_malformed: bool,
    pub ui_prefs_malformed: bool,
    pub diagnostic: Option<String>,
}

/// Resolve default portrait path if `assets/logo.svg` exists in the workspace or data dir.
#[must_use]
pub fn default_portrait_candidate() -> Option<String> {
    let candidates = [
        PathBuf::from("assets/logo.svg"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/logo.svg"),
    ];
    for c in candidates {
        if c.is_file() {
            return Some(c.canonicalize().unwrap_or(c).to_string_lossy().into_owned());
        }
    }
    None
}

/// Path to `$CLARA_CONFIG_DIR/clara-gpui.toml`.
#[must_use]
pub fn ui_prefs_path(paths: &ClaraPaths) -> PathBuf {
    paths.config_dir.join("clara-gpui.toml")
}

/// Load `clara.toml` and `clara-gpui.toml`, preserving malformed files for diagnosis.
pub fn load_settings_preserving_malformed(paths: ClaraPaths) -> Result<LoadedSettings, String> {
    paths
        .ensure_dirs()
        .map_err(|e| format!("Failed to prepare XDG directories: {e}"))?;

    let mut diagnostics = Vec::new();
    let mut core_config_malformed = false;
    let core_config = match ClaraConfig::load_or_default(paths.clone()) {
        Ok(cfg) => cfg,
        Err(err) => {
            core_config_malformed = true;
            diagnostics.push(format!(
                "Malformed {} preserved without overwrite ({err})",
                paths.config_file.display()
            ));
            ClaraConfig {
                paths: Some(paths.clone()),
                ..Default::default()
            }
        }
    };

    let prefs_file = ui_prefs_path(&paths);
    let mut ui_prefs_malformed = false;
    let ui_prefs = if prefs_file.exists() {
        match fs::read_to_string(&prefs_file) {
            Ok(raw) => match toml::from_str::<UiPreferences>(&raw) {
                Ok(parsed) => {
                    if let Err(err) = parsed.validate() {
                        ui_prefs_malformed = true;
                        diagnostics.push(format!(
                            "Invalid {} preserved without overwrite ({err})",
                            prefs_file.display()
                        ));
                        UiPreferences::default()
                    } else {
                        parsed
                    }
                }
                Err(err) => {
                    ui_prefs_malformed = true;
                    diagnostics.push(format!(
                        "Malformed {} preserved without overwrite ({err})",
                        prefs_file.display()
                    ));
                    UiPreferences::default()
                }
            },
            Err(err) => {
                ui_prefs_malformed = true;
                diagnostics.push(format!(
                    "Unreadable {} preserved ({err})",
                    prefs_file.display()
                ));
                UiPreferences::default()
            }
        }
    } else {
        UiPreferences::default()
    };

    let diagnostic = if diagnostics.is_empty() {
        None
    } else {
        Some(diagnostics.join(" | "))
    };

    Ok(LoadedSettings {
        paths,
        core_config,
        ui_prefs,
        core_config_malformed,
        ui_prefs_malformed,
        diagnostic,
    })
}

/// Atomically write UTF-8 contents to `target` using a temp file in the same directory + rename.
pub fn atomic_write_file(target: &Path, contents: &str) -> Result<(), String> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let parent = target
        .parent()
        .ok_or_else(|| format!("Target path has no parent directory: {}", target.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;

    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config.toml");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    {
        let mut file = fs::File::create(&tmp_path)
            .map_err(|e| format!("Failed to create temp file {}: {e}", tmp_path.display()))?;
        file.write_all(contents.as_bytes())
            .map_err(|e| format!("Failed to write temp file {}: {e}", tmp_path.display()))?;
        file.sync_all()
            .map_err(|e| format!("Failed to sync temp file {}: {e}", tmp_path.display()))?;
    }

    fs::rename(&tmp_path, target).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "Failed to rename {} -> {}: {e}",
            tmp_path.display(),
            target.display()
        )
    })
}

/// Validate and atomically save preferences, refusing to overwrite malformed files unless forced.
pub fn save_preferences_atomic(
    paths: &ClaraPaths,
    core_config: &ClaraConfig,
    ui_prefs: &UiPreferences,
    allow_overwrite_malformed: bool,
    core_was_malformed: bool,
    ui_was_malformed: bool,
) -> Result<(), String> {
    core_config
        .validate()
        .map_err(|e| format!("Invalid configuration: {e}"))?;
    ui_prefs.validate()?;

    if !allow_overwrite_malformed && (core_was_malformed || ui_was_malformed) {
        return Err(
            "Refusing to overwrite malformed config file automatically; inspect or remove the malformed file first."
                .to_string(),
        );
    }

    let core_toml = toml::to_string_pretty(core_config)
        .map_err(|e| format!("Failed to serialize clara.toml: {e}"))?;
    let ui_toml = toml::to_string_pretty(ui_prefs)
        .map_err(|e| format!("Failed to serialize clara-gpui.toml: {e}"))?;

    atomic_write_file(&paths.config_file, &core_toml)?;
    atomic_write_file(&ui_prefs_path(paths), &ui_toml)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    fn test_paths(dir: &Path) -> ClaraPaths {
        let mut env = BTreeMap::new();
        env.insert(
            "CLARA_CONFIG_HOME".to_string(),
            dir.join("cfg").to_string_lossy().into_owned(),
        );
        env.insert(
            "CLARA_DATA_HOME".to_string(),
            dir.join("data").to_string_lossy().into_owned(),
        );
        env.insert(
            "CLARA_STATE_HOME".to_string(),
            dir.join("state").to_string_lossy().into_owned(),
        );
        env.insert(
            "CLARA_CACHE_HOME".to_string(),
            dir.join("cache").to_string_lossy().into_owned(),
        );
        ClaraPaths::resolve_with_env(&env).expect("resolve test paths")
    }

    #[test]
    fn request_id_gating_rejects_stale_stream_events_and_double_submit() {
        let mut conv = ConversationState::new();
        let (req1, _) = conv
            .begin_send("Hello Clara", "Be concise.", false)
            .expect("first send accepted");

        // Rapid double-submit while req1 is active is rejected.
        assert_eq!(
            conv.begin_send("Second message", "Be concise.", false),
            Err(SendRejected::RequestAlreadyInFlight)
        );

        // Cancel req1 mid-stream after partial output.
        assert!(conv.apply_event(&BackendEvent::StreamDelta {
            request_id: req1,
            text_delta: "Partial ".to_string(),
            tokens_so_far: 1,
            ttft_ms: Some(120.0),
        }));
        assert!(conv.apply_event(&BackendEvent::StreamCancelled {
            request_id: req1,
            partial_tokens: 1,
        }));
        assert_eq!(conv.active_request_id, None);
        assert_eq!(
            conv.messages.last().unwrap().status,
            MessageStatus::Interrupted
        );

        // Start req2, then deliver a stale delta from req1 — must be ignored!
        let (req2, _) = conv
            .begin_send("Next question", "Be concise.", false)
            .expect("second send accepted");
        assert_ne!(req1, req2);
        assert!(!conv.apply_event(&BackendEvent::StreamDelta {
            request_id: req1,
            text_delta: "STALE_CORRUPTION".to_string(),
            tokens_so_far: 99,
            ttft_ms: Some(10.0),
        }));
        assert!(!conv
            .messages
            .last()
            .unwrap()
            .content
            .contains("STALE_CORRUPTION"));

        assert!(conv.apply_event(&BackendEvent::StreamDelta {
            request_id: req2,
            text_delta: "Clean reply.".to_string(),
            tokens_so_far: 3,
            ttft_ms: Some(95.0),
        }));
        assert!(conv.apply_event(&BackendEvent::StreamCompleted {
            request_id: req2,
            tokens_generated: 3,
            ttft_ms: Some(95.0),
            total_ms: 210.0,
        }));
        assert_eq!(conv.messages.last().unwrap().content, "Clean reply.");
        assert_eq!(
            conv.messages.last().unwrap().status,
            MessageStatus::Complete
        );
    }

    #[test]
    fn failure_before_first_token_restores_unsent_draft_without_duplication() {
        let mut conv = ConversationState::new();
        let (req1, _) = conv
            .begin_send("Important unsent prompt", "", false)
            .expect("send accepted");
        assert_eq!(conv.messages.len(), 2);

        assert!(conv.apply_event(&BackendEvent::StreamFailed {
            request_id: req1,
            error: "connection refused".to_string(),
            had_partial_output: false,
        }));
        assert!(conv.messages.is_empty());
        assert_eq!(
            conv.pending_restored_draft.as_deref(),
            Some("Important unsent prompt")
        );
    }

    #[test]
    fn preserves_malformed_config_and_supports_unicode_spaces_paths() {
        let tmp = TempDir::new().expect("tempdir");
        let unicode_root = tmp.path().join("Clara 1895 — Café");
        let paths = test_paths(&unicode_root);
        paths.ensure_dirs().expect("dirs");

        let malformed_toml = "not = [valid toml";
        fs::write(&paths.config_file, malformed_toml).expect("write malformed");

        let loaded = load_settings_preserving_malformed(paths.clone()).expect("load");
        assert!(loaded.core_config_malformed);
        assert!(loaded.diagnostic.is_some());
        // Original malformed file is still intact on disk.
        assert_eq!(
            fs::read_to_string(&paths.config_file).expect("read"),
            malformed_toml
        );

        // Saving refuses to clobber malformed config unless explicitly allowed.
        let err = save_preferences_atomic(
            &paths,
            &loaded.core_config,
            &loaded.ui_prefs,
            false,
            loaded.core_config_malformed,
            loaded.ui_prefs_malformed,
        )
        .expect_err("must refuse clobber");
        assert!(err.contains("malformed"));
    }

    #[test]
    fn bounded_transcript_window_reveals_earlier_messages() {
        let mut conv = ConversationState::new();
        for i in 0..150 {
            let (req, _) = conv
                .begin_send(&format!("msg {i}"), "", false)
                .expect("send");
            conv.apply_event(&BackendEvent::StreamCompleted {
                request_id: req,
                tokens_generated: 1,
                ttft_ms: Some(10.0),
                total_ms: 20.0,
            });
        }
        assert_eq!(conv.messages.len(), 300);
        assert_eq!(conv.visible_messages().len(), DEFAULT_RENDER_WINDOW);
        assert_eq!(conv.hidden_message_count(), 300 - DEFAULT_RENDER_WINDOW);

        conv.reveal_earlier_messages();
        assert_eq!(
            conv.visible_messages().len(),
            DEFAULT_RENDER_WINDOW + RENDER_WINDOW_STEP
        );
    }

    #[test]
    fn reasoning_effort_persists_and_defaults_to_off() {
        assert!(ReasoningEffort::Off.prompt_directive().is_none());
        assert!(ReasoningEffort::High.prompt_directive().is_some());
        assert!(ReasoningEffort::High.max_tokens() > ReasoningEffort::Off.max_tokens());

        for effort in [
            ReasoningEffort::Off,
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
        ] {
            assert_eq!(
                ReasoningEffort::from_label(effort.label()),
                effort,
                "label roundtrip"
            );
            assert_eq!(
                ReasoningEffort::ALL_LABELS[effort.index()],
                effort.label(),
                "index alignment"
            );
        }

        let legacy: UiPreferences = toml::from_str("font_size_px = 16.0\n").expect("legacy toml");
        assert_eq!(legacy.reasoning_effort, ReasoningEffort::Off);

        let high = UiPreferences {
            reasoning_effort: ReasoningEffort::High,
            ..Default::default()
        };
        let encoded = toml::to_string_pretty(&high).expect("encode");
        let decoded: UiPreferences = toml::from_str(&encoded).expect("decode");
        assert_eq!(decoded.reasoning_effort, ReasoningEffort::High);
    }

    #[test]
    fn restore_from_session_marks_interrupted_turns_honestly_and_tracks_fresh_context() {
        let mut conv = ConversationState::new();
        let now = Utc::now();
        let sid = RecordId::new();
        let session = SessionRecord {
            id: sid,
            title: "Resumed Session".to_string(),
            status: clara_conversation::SessionStatus::Interrupted,
            fresh_context: true,
            latest_seq: 2,
            last_completed_at: None,
            created_at: now,
            updated_at: now,
        };
        let turns = vec![
            TurnRecord {
                id: RecordId::new(),
                session_id: sid,
                seq: 1,
                request_id: "41".to_string(),
                role: "user".to_string(),
                content: "Hello Clara".to_string(),
                status: TurnStatus::Completed,
                prompt_tokens: 0,
                completion_tokens: 0,
                reasoning_tokens: 0,
                ttft_ms: None,
                total_ms: None,
                model: None,
                tool_evidence_json: None,
                created_at: now,
                updated_at: now,
            },
            TurnRecord {
                id: RecordId::new(),
                session_id: sid,
                seq: 2,
                request_id: "41".to_string(),
                role: "assistant".to_string(),
                content: String::new(),
                status: TurnStatus::Interrupted,
                prompt_tokens: 0,
                completion_tokens: 0,
                reasoning_tokens: 0,
                ttft_ms: None,
                total_ms: None,
                model: Some("default".to_string()),
                tool_evidence_json: None,
                created_at: now,
                updated_at: now,
            },
        ];

        conv.restore_from_session(Some(&session), turns);
        assert_eq!(conv.current_session_id, Some(sid));
        assert_eq!(
            conv.current_session_title.as_deref(),
            Some("Resumed Session")
        );
        assert!(conv.fresh_context);
        assert_eq!(conv.messages.len(), 2);
        assert_eq!(conv.messages[0].role, MessageRole::User);
        assert_eq!(conv.messages[0].status, MessageStatus::Complete);
        assert_eq!(conv.messages[1].role, MessageRole::Clara);
        assert_eq!(conv.messages[1].status, MessageStatus::Interrupted);
        assert_eq!(conv.messages[1].content, "[Interrupted before first token]");

        let (next_req, _) = conv
            .begin_send("Follow up", "", false)
            .expect("next request id advances past restored 41");
        assert!(next_req > 41);
    }

    #[test]
    fn first_rendered_text_ms_records_on_painted_frame_only_once() {
        let mut conv = ConversationState::new();
        let (req_id, _) = conv
            .begin_send("Hello Clara", "", false)
            .expect("send accepted");
        assert_eq!(conv.pending_first_paint_request_id(), None);

        // Empty delta does not arm first-paint tracking.
        assert!(conv.apply_event(&BackendEvent::StreamDelta {
            request_id: req_id,
            text_delta: String::new(),
            tokens_so_far: 0,
            ttft_ms: None,
        }));
        assert_eq!(conv.pending_first_paint_request_id(), None);
        assert_eq!(conv.mark_first_frame_painted(req_id), None);

        // First non-empty delta arms pending paint.
        assert!(conv.apply_event(&BackendEvent::StreamDelta {
            request_id: req_id,
            text_delta: "Hello".to_string(),
            tokens_so_far: 1,
            ttft_ms: Some(12.0),
        }));
        assert_eq!(conv.pending_first_paint_request_id(), Some(req_id));

        // Painted frame records elapsed ms once and clears pending flag.
        let painted_ms = conv
            .mark_first_frame_painted(req_id)
            .expect("first painted frame recorded");
        assert!(painted_ms >= 0.0);
        assert_eq!(conv.pending_first_paint_request_id(), None);
        assert_eq!(conv.last_first_rendered_text_ms, Some(painted_ms));
        assert_eq!(
            conv.assistant_message(req_id)
                .and_then(|m| m.first_rendered_text_ms),
            Some(painted_ms)
        );

        // Subsequent deltas and completion must not re-arm or overwrite first_rendered_text_ms.
        assert!(conv.apply_event(&BackendEvent::StreamDelta {
            request_id: req_id,
            text_delta: " world!".to_string(),
            tokens_so_far: 2,
            ttft_ms: Some(12.0),
        }));
        assert_eq!(conv.pending_first_paint_request_id(), None);
        assert!(conv.apply_event(&BackendEvent::StreamCompleted {
            request_id: req_id,
            tokens_generated: 2,
            ttft_ms: Some(12.0),
            total_ms: 40.0,
        }));
        assert_eq!(conv.pending_first_paint_request_id(), None);
        assert_eq!(conv.mark_first_frame_painted(req_id), None);
        assert_eq!(
            conv.assistant_message(req_id)
                .and_then(|m| m.first_rendered_text_ms),
            Some(painted_ms)
        );
    }

    fn sample_run_record(
        run_id: &str,
        config_hash: &str,
        source_root: Option<PathBuf>,
    ) -> DiagnosticRunRecord {
        DiagnosticRunRecord {
            schema_version: 1,
            run_id: run_id.to_string(),
            parent_run_id: None,
            parent_repair_id: None,
            profile: RunProfile::QuickCheck,
            aggregate: RunAggregate::Passed,
            started_at: Utc::now(),
            ended_at: Some(Utc::now()),
            elapsed_ms: 42,
            planned_checks: vec!["CORE-CONFIG".to_string()],
            results: vec![CheckResult {
                check_id: "CORE-CONFIG".to_string(),
                attempt: 1,
                outcome: CheckOutcome::Pass,
                evidence_kind: clara_diagnostics::EvidenceKind::Deterministic,
                observed: "ok".to_string(),
                expected: "ok".to_string(),
                duration_ms: 42,
                reason_code: None,
                command_args: Vec::new(),
                exit_code: Some(0),
                redacted_output: String::new(),
                artifact_hashes: std::collections::BTreeMap::new(),
                next_action: None,
            }],
            source_root,
            source_revision: None,
            config_hash: config_hash.to_string(),
            hardware_summary: "linux x86_64".to_string(),
            stale_reason: None,
        }
    }

    #[test]
    fn diagnostics_ui_rejects_duplicate_start() {
        let mut ui = DiagnosticsUiState::new(None);
        assert!(ui.begin_run("run-1".to_string(), RunProfile::QuickCheck));
        assert!(ui.is_running);
        assert!(!ui.begin_run("run-2".to_string(), RunProfile::FullTest));
        assert_eq!(ui.active_run_id.as_deref(), Some("run-1"));
        assert_eq!(ui.selected_profile, RunProfile::QuickCheck);
    }

    #[test]
    fn diagnostics_ui_rejects_stale_run_id_events() {
        let mut ui = DiagnosticsUiState::new(None);
        assert!(ui.begin_run("run-active".to_string(), RunProfile::QuickCheck));

        assert!(!ui.apply_event(&BackendEvent::DiagnosticsStarted {
            run_id: "run-other".to_string(),
            profile: RunProfile::FullTest,
            planned_total: 10,
            planned_checks: vec!["A".to_string()],
        }));
        assert_eq!(ui.progress_total, 0);

        assert!(!ui.apply_event(&BackendEvent::DiagnosticsProgress {
            run_id: "run-other".to_string(),
            completed: 3,
            total: 10,
            current_check: Some("A".to_string()),
            result: None,
            log_line: Some("stale log".to_string()),
        }));
        assert_eq!(ui.progress_completed, 0);
        assert!(ui.live_log.is_empty());

        assert!(!ui.apply_event(&BackendEvent::DiagnosticsFinished {
            run: sample_run_record("run-other", "hash-1", None),
        }));
        assert!(ui.is_running);
        assert!(ui.latest_run.is_none());

        assert!(!ui.apply_event(&BackendEvent::DiagnosticsFailed {
            run_id: Some("run-other".to_string()),
            error: "stale failure".to_string(),
        }));
        assert!(ui.is_running);
        assert_eq!(ui.active_run_id.as_deref(), Some("run-active"));
    }

    #[test]
    fn diagnostics_ui_caps_live_log_at_200_lines() {
        let mut ui = DiagnosticsUiState::new(None);
        assert!(ui.begin_run("run-1".to_string(), RunProfile::QuickCheck));
        for i in 0..250 {
            assert!(ui.apply_event(&BackendEvent::DiagnosticsProgress {
                run_id: "run-1".to_string(),
                completed: 0,
                total: 1,
                current_check: Some("CORE-CONFIG".to_string()),
                result: None,
                log_line: Some(format!("line-{i}")),
            }));
        }
        assert_eq!(ui.live_log.len(), MAX_DIAGNOSTIC_LOG_LINES);
        assert_eq!(ui.live_log.first().map(String::as_str), Some("line-50"));
        assert_eq!(ui.live_log.last().map(String::as_str), Some("line-249"));
    }

    #[test]
    fn diagnostics_ui_detects_stale_latest_run() {
        let src = PathBuf::from("/tmp/clara-src");
        let mut ui = DiagnosticsUiState::new(Some(src.clone()));
        assert!(!ui.is_latest_run_stale(Some("hash-1")));

        ui.latest_run = Some(sample_run_record("run-1", "hash-1", Some(src.clone())));
        assert!(!ui.is_latest_run_stale(Some("hash-1")));
        assert!(ui.is_latest_run_stale(Some("hash-2")));

        ui.source_root = None;
        assert!(ui.is_latest_run_stale(Some("hash-1")));

        ui.source_root = Some(src);
        if let Some(ref mut run) = ui.latest_run {
            run.stale_reason = Some("interrupted".to_string());
        }
        assert!(ui.is_latest_run_stale(Some("hash-1")));
    }

    #[test]
    fn durable_request_id_is_unique_per_conversation_launch() {
        let conv_a = ConversationState::new();
        let conv_b = ConversationState::new();
        let id_a = conv_a.durable_request_id(1);
        let id_b = conv_b.durable_request_id(1);
        assert!(id_a.ends_with(":1"));
        assert!(id_b.ends_with(":1"));
        assert_ne!(id_a, id_b);
    }

    #[test]
    fn context_governance_state_tracks_snapshot_preview_and_checkpoint() {
        let mut gov = ContextGovernanceState::default();
        let snapshot = ContextStatusSnapshot {
            persistence_health: "healthy".to_string(),
            restore_status: "clean".to_string(),
            last_committed_save: Some(Utc::now()),
            learning_pending: 2,
            learning_cursor_seq: 11,
            logical_bytes: 1024,
            physical_bytes: 512,
            compression_ratio: 2.0,
            last_context_trace: None,
            retention_policy: RetentionPolicy::default(),
            quota_status: clara_governor::RetentionQuotaStatus {
                policy_version: 1,
                enabled: false,
                used_bytes_24h: 0,
                reserved_bytes_24h: 0,
                remaining_bytes_24h: 0,
                max_bytes_24h: 0,
            },
            protected_count: 3,
            affective_state: AffectiveState::default(),
            emotion_label: EmotionLabel::Calm,
        };
        assert!(gov.apply_event(&BackendEvent::ContextStatusUpdated(snapshot.clone())));
        assert_eq!(gov.status.as_ref(), Some(&snapshot));
        assert_eq!(gov.affective_state, Some(snapshot.affective_state));
        assert_eq!(gov.emotion_label, Some(EmotionLabel::Calm));

        let updated_affective = AffectiveState {
            curiosity: 0.90,
            ..AffectiveState::default()
        };
        assert!(gov.apply_event(&BackendEvent::AffectiveStateUpdated {
            state: updated_affective,
            label: EmotionLabel::Curious,
        }));
        assert_eq!(gov.affective_state, Some(updated_affective));
        assert_eq!(gov.emotion_label, Some(EmotionLabel::Curious));

        let plan = DeletionPlan {
            plan_id: "plan-1".to_string(),
            policy_version: 1,
            eligible_snapshot_count: 1,
            items: Vec::new(),
            excluded_ids: Vec::new(),
            total_uncompressed_bytes: 0,
            reason: "test".to_string(),
            explicit_forget: false,
            created_at: Utc::now(),
        };
        assert!(gov.apply_event(&BackendEvent::RetentionSweepPreviewed(plan)));
        assert!(gov.preview_plan.is_some());

        assert!(gov.apply_event(&BackendEvent::RetentionSweepExecuted { deleted_count: 0 }));
        assert!(gov.preview_plan.is_none());

        assert!(gov.apply_event(&BackendEvent::ContextCheckpointCreated {
            checkpoint_dir: "/tmp/ckpt".to_string(),
            files: vec!["memory.sqlite".to_string()],
        }));
        assert_eq!(
            gov.last_checkpoint.as_ref().map(|(d, _)| d.as_str()),
            Some("/tmp/ckpt")
        );

        assert!(gov.apply_event(&BackendEvent::ContextGovernanceError("boom".to_string())));
        assert_eq!(gov.last_error.as_deref(), Some("boom"));
    }

    #[test]
    fn library_ui_state_applies_status_and_error_events() {
        let mut library = LibraryUiState {
            in_flight: true,
            ..LibraryUiState::default()
        };

        assert!(!library.apply_event(&BackendEvent::ContextGovernanceError(
            "unrelated".to_string()
        )));
        assert!(library.in_flight);

        let snapshot = LibraryStatusSnapshot {
            library_dir: "/tmp/clara-library".to_string(),
            files: vec!["notes.md".to_string(), "spec.txt".to_string()],
            ingested_files: 1,
            skipped_files: 1,
            chunks_created: 4,
            warnings: vec!["skipped binary file".to_string()],
        };
        assert!(library.apply_event(&BackendEvent::LibraryStatusUpdated(snapshot)));
        assert!(!library.in_flight);
        assert_eq!(library.library_dir, "/tmp/clara-library");
        assert_eq!(library.files, vec!["notes.md", "spec.txt"]);
        assert_eq!(library.last_ingested_files, 1);
        assert_eq!(library.last_skipped_files, 1);
        assert_eq!(library.last_chunks_created, 4);
        assert_eq!(library.warnings, vec!["skipped binary file"]);
        assert!(library
            .status_message
            .as_deref()
            .is_some_and(|msg| msg.contains("Ingested 1 file(s)")));

        library.in_flight = true;
        assert!(library.apply_event(&BackendEvent::LibraryError("disk full".to_string())));
        assert!(!library.in_flight);
        assert_eq!(
            library.status_message.as_deref(),
            Some("Library error: disk full")
        );
    }
}
