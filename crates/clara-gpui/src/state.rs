//! Pure-Rust state machine, bounded transcript, and atomic XDG configuration.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, Utc};
use clara_core::{ClaraConfig, ClaraPaths};
use clara_governor::AutonomyControlState;
use clara_inference::ChatMessage;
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

/// Events sent from the background `DreadnoughtAdapter` to the GPUI UI thread.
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

/// Session-only conversation state with request-ID isolation and bounded rendering.
#[derive(Debug)]
pub struct ConversationState {
    pub messages: Vec<TranscriptMessage>,
    pub active_request_id: Option<u64>,
    next_id: u64,
    next_request_id: u64,
    pub rendered_limit: usize,
    /// Draft text restored into the composer when a request fails before streaming.
    pub pending_restored_draft: Option<String>,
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
            next_id: 1,
            next_request_id: 1,
            rendered_limit: DEFAULT_RENDER_WINDOW,
            pending_restored_draft: None,
        }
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
            } => {
                if self.active_request_id != Some(*request_id) {
                    return false;
                }
                if let Some(msg) = self.find_assistant_mut(*request_id) {
                    msg.content.push_str(text_delta);
                    msg.tokens_generated = Some(*tokens_so_far);
                    if msg.ttft_ms.is_none() {
                        msg.ttft_ms = *ttft_ms;
                    }
                    return true;
                }
                false
            }
            BackendEvent::StreamCompleted {
                request_id,
                tokens_generated,
                ttft_ms,
                total_ms,
            } => {
                if self.active_request_id != Some(*request_id) {
                    return false;
                }
                self.active_request_id = None;
                if let Some(msg) = self.find_assistant_mut(*request_id) {
                    msg.status = MessageStatus::Complete;
                    msg.tokens_generated = Some(*tokens_generated);
                    if msg.ttft_ms.is_none() {
                        msg.ttft_ms = *ttft_ms;
                    }
                    msg.total_ms = Some(*total_ms);
                    return true;
                }
                false
            }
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

    /// Clear session transcript (only when no request is in flight).
    pub fn clear_session(&mut self) {
        if self.active_request_id.is_none() {
            self.messages.clear();
            self.rendered_limit = DEFAULT_RENDER_WINDOW;
        }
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
}
