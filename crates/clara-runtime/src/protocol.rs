//! Versioned JSON-line IPC protocol for `clara-runtime`.

use chrono::{DateTime, Utc};
use clara_conversation::{SessionRecord, TurnRecord};
use clara_core::temporal::RecordId;
use clara_core::{
    AffectiveState, ClaraConfig, EmotionLabel, EmotionTransition, StatusGuardMetricsSnapshot,
    StatusScope,
};
use clara_governor::{DeletionPlan, ExplicitUserGrant, RetentionPolicy, RetentionQuotaStatus};
use clara_inference::VramBudgetSnapshot;
use clara_memory::MemoryRecord;
use clara_projects::{ManagedProject, ProjectStatus};
use serde::{Deserialize, Serialize};

use crate::context::ContextSelectionTrace;

/// Current wire protocol version.
///
/// Bumped to 2 when the library listing/ingestion operation and payload variants
/// were added. Clients must match this version exactly.
pub const PROTOCOL_VERSION: u32 = 2;

/// High-level runtime health and autonomy status snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeStatus {
    pub autonomy_enabled: bool,
    pub emergency_stopped: bool,
    pub inference_ready: bool,
    pub degraded_subsystems: Vec<String>,
    pub active_projects: usize,
    pub latest_event_seq: u64,
}

/// Snapshot of durable context, learning outbox, compression, and retention governance status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextStatusSnapshot {
    pub persistence_health: String,
    pub restore_status: String,
    pub last_committed_save: Option<DateTime<Utc>>,
    pub learning_pending: usize,
    pub learning_cursor_seq: u64,
    pub logical_bytes: u64,
    pub physical_bytes: u64,
    pub compression_ratio: f64,
    pub last_context_trace: Option<ContextSelectionTrace>,
    pub retention_policy: RetentionPolicy,
    pub quota_status: RetentionQuotaStatus,
    pub protected_count: usize,
    pub affective_state: AffectiveState,
    pub emotion_label: EmotionLabel,
}

/// Snapshot of the local Clara library directory and ingestion status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryStatusSnapshot {
    pub library_dir: String,
    pub files: Vec<String>,
    pub ingested_files: usize,
    pub skipped_files: usize,
    pub chunks_created: usize,
    pub warnings: Vec<String>,
}

/// Request envelope sent from a client to `RuntimeServer`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpcRequest {
    pub protocol_version: u32,
    pub request_id: String,
    pub op: RuntimeOp,
}

impl IpcRequest {
    /// Construct a new protocol-versioned IPC request.
    #[must_use]
    pub fn new(request_id: impl Into<String>, op: RuntimeOp) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            request_id: request_id.into(),
            op,
        }
    }
}

/// Operations supported by the runtime IPC server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RuntimeOp {
    Ping,
    GetStatus,
    Configure {
        core_config: Box<ClaraConfig>,
    },
    SendChat {
        session_id: Option<RecordId>,
        request_id: String,
        content: String,
        max_tokens: usize,
        temperature: f32,
        fresh_context: bool,
    },
    CancelChat {
        request_id: String,
    },
    RestoreSession,
    NewSession {
        title: Option<String>,
        fresh_context: bool,
    },
    ListTurns {
        session_id: RecordId,
        limit: usize,
        offset: usize,
    },
    ListProjects,
    StopProject {
        project_id: RecordId,
        reason: Option<String>,
    },
    ResumeProject {
        project_id: RecordId,
    },
    StepProjects,
    ToggleEmergencyStop,
    GetVramStatus,
    VoiceSpeakText {
        text: String,
    },
    VoiceCancel,
    SubscribeEvents {
        since_seq: u64,
    },
    GetContextStatus,
    InspectMemorySources {
        query: Option<String>,
        limit: usize,
    },
    PinMemory {
        memory_id: RecordId,
        pinned: bool,
    },
    CorrectMemory {
        target_id: RecordId,
        corrected_content: String,
        reason: String,
    },
    GetRetentionPolicy,
    SetRetentionPolicy {
        policy: RetentionPolicy,
        grant: Option<ExplicitUserGrant>,
    },
    RevokeRetentionPolicy,
    PreviewRetentionSweep {
        reason: String,
        explicit_forget: bool,
        target_ids: Vec<RecordId>,
    },
    ExecuteRetentionSweep {
        plan: DeletionPlan,
        explicit_grant: Option<ExplicitUserGrant>,
    },
    RestoreTombstoned {
        memory_id: RecordId,
    },
    CreateContextCheckpoint,
    GetEmotionState,
    GetSandboxCapabilities,
    RunSandboxedCommand {
        program: String,
        args: Vec<String>,
    },
    GetTruthGuardMetrics,
    ListLibraryFiles,
    IngestLibraryFiles {
        source_paths: Vec<std::path::PathBuf>,
    },
    Shutdown,
}

/// Response envelope sent from `RuntimeServer` to a client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpcResponse {
    pub protocol_version: u32,
    pub request_id: String,
    pub ok: bool,
    pub payload: Option<RuntimePayload>,
    pub error: Option<String>,
}

impl IpcResponse {
    /// Construct a successful response envelope.
    #[must_use]
    pub fn ok(request_id: impl Into<String>, payload: RuntimePayload) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            request_id: request_id.into(),
            ok: true,
            payload: Some(payload),
            error: None,
        }
    }

    /// Construct an error response envelope.
    #[must_use]
    pub fn err(request_id: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            request_id: request_id.into(),
            ok: false,
            payload: None,
            error: Some(error.into()),
        }
    }
}

/// Structured payload returned in [`IpcResponse`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RuntimePayload {
    Pong,
    Status(RuntimeStatus),
    ChatAccepted {
        session_id: RecordId,
        user_turn_id: RecordId,
        request_id: String,
    },
    SessionRestored {
        session: Option<SessionRecord>,
        turns: Vec<TurnRecord>,
    },
    SessionCreated(SessionRecord),
    Turns(Vec<TurnRecord>),
    Projects(Vec<ManagedProject>),
    ProjectStopped {
        project_id: RecordId,
        run_generation: u64,
    },
    ProjectResumed {
        project_id: RecordId,
        run_generation: u64,
    },
    ProjectStepped {
        advanced_project_id: Option<RecordId>,
        summary: String,
    },
    EmergencyStopState {
        stopped: bool,
    },
    VramStatus(VramBudgetSnapshot),
    ContextStatus(ContextStatusSnapshot),
    MemoryRecords(Vec<MemoryRecord>),
    MemoryRecord(MemoryRecord),
    RetentionPolicy(RetentionPolicy),
    DeletionPlan(DeletionPlan),
    RetentionSweepExecuted {
        deleted_count: usize,
    },
    CheckpointCreated {
        checkpoint_dir: String,
        files: Vec<String>,
    },
    EmotionState {
        state: AffectiveState,
        label: EmotionLabel,
        recent: Vec<EmotionTransition>,
    },
    SandboxCapabilities(clara_sandbox::SandboxCapabilities),
    SandboxResult(clara_sandbox::SandboxOutput),
    TruthGuardMetrics(StatusGuardMetricsSnapshot),
    LibraryStatus(LibraryStatusSnapshot),
    ShuttingDown,
}

/// Sequenced event envelope streamed to subscribers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeEventEnvelope {
    pub seq: u64,
    pub timestamp: DateTime<Utc>,
    pub event: RuntimeEvent,
}

/// Real-time events emitted by `ClaraRuntime`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RuntimeEvent {
    StatusUpdated(RuntimeStatus),
    ChatDelta {
        request_id: String,
        delta: String,
    },
    ChatCompleted {
        request_id: String,
        session_id: RecordId,
        user_turn_id: RecordId,
        assistant_turn_id: RecordId,
        content: String,
        ttft_ms: Option<f64>,
        total_ms: f64,
        prompt_tokens: u64,
        completion_tokens: u64,
        reasoning_tokens: u64,
    },
    ChatCancelled {
        request_id: String,
        partial_content: String,
    },
    ChatFailed {
        request_id: String,
        error: String,
        partial_content: String,
    },
    ProjectUpdated {
        project_id: RecordId,
        status: ProjectStatus,
    },
    AutonomyActivity {
        summary: String,
    },
    VoiceStateChanged {
        state: String,
    },
    VoiceBargeIn {
        request_id: String,
    },
    AffectiveStateChanged {
        state: AffectiveState,
        label: EmotionLabel,
    },
    OperationalStatus {
        scope: StatusScope,
        status_text: String,
        verified: bool,
    },
}
