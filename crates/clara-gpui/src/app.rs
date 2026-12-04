//! GPUI desktop prototype window and UI components for Clara OS.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::ui_model::{ClaraUiModel, PermissionsSubTab};
use chrono::{Duration as ChronoDuration, Utc};
use clara_core::{ClaraConfig, ClaraPaths};
use clara_diagnostics::{CheckOutcome, ExportFormat, RepairPlanStatus, RunAggregate, RunProfile};
use clara_governor::AutonomyControlState;
use clara_supervisor::LifecycleState;
use gpui::{
    div, img, prelude::FluentBuilder as _, px, svg, AnyElement, App, AppContext, ClipboardItem,
    Context, Entity, FocusHandle, Focusable, InteractiveElement, IntoElement, ObjectFit,
    ParentElement, PathPromptOptions, Render, ScrollHandle, SharedString,
    StatefulInteractiveElement, Styled, StyledImage as _, Task, Window,
};
use gpui_component::button::{Button, ButtonVariants as _};
use gpui_component::checkbox::Checkbox;
use gpui_component::input::{Input, InputEvent, InputState, Textarea, TextareaState};
use gpui_component::scroll::ScrollableElement as _;
use gpui_component::select::{SearchableVec, Select, SelectEvent, SelectState};
use gpui_component::text::TextView;
use gpui_component::ActiveTheme as _;
use gpui_component::Disableable as _;
use gpui_component::{IndexPath, Sizable as _};

use crate::backend::{BackendBridge, BackendCommand};
use crate::state::{
    default_portrait_candidate, load_settings_preserving_malformed, save_preferences_atomic,
    AutonomyProjectSummary, BackendEvent, ConnectionState, ContextGovernanceState,
    ConversationState, DiagnosticsUiState, HostResources, LibraryUiState, MessageRole,
    MessageStatus, PendingApprovalSummary, ReasoningEffort, SendRejected, TranscriptMessage,
    UiPreferences, MAX_FONT_SIZE_PX, MIN_FONT_SIZE_PX,
};
use crate::theme::ClaraPalette;

fn refresh_ui_model_stores(
    model: &mut ClaraUiModel,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    model.refresh_stores_only()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DesktopTab {
    Chat,
    Library,
    Autonomy,
    Todo,
    Calendar,
    DailyRoutine,
    Projects,
    Memory,
    Observatory,
    Permissions,
    Maintenance,
}

impl DesktopTab {
    const ALL: [Self; 11] = [
        Self::Chat,
        Self::Library,
        Self::Autonomy,
        Self::Todo,
        Self::Calendar,
        Self::DailyRoutine,
        Self::Projects,
        Self::Memory,
        Self::Observatory,
        Self::Permissions,
        Self::Maintenance,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Chat => "Chat",
            Self::Library => "Library",
            Self::Autonomy => "Autonomy",
            Self::Todo => "TODO",
            Self::Calendar => "Calendar",
            Self::DailyRoutine => "Daily Routine",
            Self::Projects => "Projects",
            Self::Memory => "Memory",
            Self::Observatory => "Observatory",
            Self::Permissions => "Permissions",
            Self::Maintenance => "Maintenance & Repair",
        }
    }
}

struct PreferencesFormState {
    persona_name_input: Entity<InputState>,
    persona_bio_input: Entity<TextareaState>,
    chat_prompt_input: Entity<TextareaState>,
    cognitive_prompt_input: Entity<TextareaState>,
    endpoint_input: Entity<InputState>,
    model_input: Entity<InputState>,
    draft_input: Entity<InputState>,
    portrait_input: Entity<InputState>,
    spec_depth_input: Entity<InputState>,
    font_size_input: Entity<InputState>,
    spec_enabled: bool,
    auto_scroll: bool,
    show_telemetry: bool,
}

impl PreferencesFormState {
    fn new_input(
        placeholder: &'static str,
        value: String,
        window: &mut Window,
        cx: &mut Context<ClaraGpuiApp>,
    ) -> Entity<InputState> {
        cx.new(|cx| {
            let mut s = InputState::new(window, cx).placeholder(placeholder);
            s.set_value(value, window, cx);
            s
        })
    }

    fn new_textarea(
        rows: usize,
        placeholder: &'static str,
        value: String,
        window: &mut Window,
        cx: &mut Context<ClaraGpuiApp>,
    ) -> Entity<TextareaState> {
        cx.new(|cx| {
            let mut s = TextareaState::new(window, cx)
                .rows(rows)
                .placeholder(placeholder);
            s.set_value(value, window, cx);
            s
        })
    }

    fn new(
        core_config: &ClaraConfig,
        ui_prefs: &UiPreferences,
        window: &mut Window,
        cx: &mut Context<ClaraGpuiApp>,
    ) -> Self {
        Self {
            persona_name_input: Self::new_input(
                "Clara Pennington",
                core_config.persona_name.clone(),
                window,
                cx,
            ),
            persona_bio_input: Self::new_textarea(
                4,
                "Clara biography / description",
                core_config.persona.bio.clone(),
                window,
                cx,
            ),
            chat_prompt_input: Self::new_textarea(
                5,
                "Chat system prompt",
                core_config.persona.chat_system_prompt.clone(),
                window,
                cx,
            ),
            cognitive_prompt_input: Self::new_textarea(
                5,
                "Autonomous / cognitive system prompt",
                core_config.persona.cognitive_system_prompt.clone(),
                window,
                cx,
            ),
            endpoint_input: Self::new_input(
                "http://127.0.0.1:8080 (empty = auto/llama-server)",
                core_config.inference.endpoint.clone().unwrap_or_default(),
                window,
                cx,
            ),
            model_input: Self::new_input(
                "Path or HF repo to target GGUF model (e.g. Qwen3.8-27B-IQ3_XXS.gguf)",
                core_config
                    .inference
                    .default_model
                    .clone()
                    .unwrap_or_default(),
                window,
                cx,
            ),
            draft_input: Self::new_input(
                "Optional draft GGUF model path",
                core_config
                    .inference
                    .draft_model
                    .clone()
                    .unwrap_or_default(),
                window,
                cx,
            ),
            portrait_input: Self::new_input(
                "Local path to Clara portrait image",
                ui_prefs.portrait_path.clone().unwrap_or_default(),
                window,
                cx,
            ),
            spec_depth_input: Self::new_input(
                "1..=7",
                core_config.inference.spec_depth.to_string(),
                window,
                cx,
            ),
            font_size_input: Self::new_input(
                "12..=24",
                format!("{:.0}", ui_prefs.font_size_px),
                window,
                cx,
            ),
            spec_enabled: core_config.inference.spec_enabled,
            auto_scroll: ui_prefs.auto_scroll,
            show_telemetry: ui_prefs.show_telemetry,
        }
    }

    fn sync_from(
        &mut self,
        core_config: &ClaraConfig,
        ui_prefs: &UiPreferences,
        window: &mut Window,
        cx: &mut Context<ClaraGpuiApp>,
    ) {
        self.spec_enabled = core_config.inference.spec_enabled;
        self.auto_scroll = ui_prefs.auto_scroll;
        self.show_telemetry = ui_prefs.show_telemetry;
        self.persona_name_input.update(cx, |s, cx| {
            s.set_value(core_config.persona_name.clone(), window, cx);
        });
        self.persona_bio_input.update(cx, |s, cx| {
            s.set_value(core_config.persona.bio.clone(), window, cx);
        });
        self.chat_prompt_input.update(cx, |s, cx| {
            s.set_value(core_config.persona.chat_system_prompt.clone(), window, cx);
        });
        self.cognitive_prompt_input.update(cx, |s, cx| {
            s.set_value(
                core_config.persona.cognitive_system_prompt.clone(),
                window,
                cx,
            );
        });
        self.endpoint_input.update(cx, |s, cx| {
            s.set_value(
                core_config.inference.endpoint.clone().unwrap_or_default(),
                window,
                cx,
            );
        });
        self.model_input.update(cx, |s, cx| {
            s.set_value(
                core_config
                    .inference
                    .default_model
                    .clone()
                    .unwrap_or_default(),
                window,
                cx,
            );
        });
        self.draft_input.update(cx, |s, cx| {
            s.set_value(
                core_config
                    .inference
                    .draft_model
                    .clone()
                    .unwrap_or_default(),
                window,
                cx,
            );
        });
        self.portrait_input.update(cx, |s, cx| {
            s.set_value(
                ui_prefs.portrait_path.clone().unwrap_or_default(),
                window,
                cx,
            );
        });
        self.spec_depth_input.update(cx, |s, cx| {
            s.set_value(core_config.inference.spec_depth.to_string(), window, cx);
        });
        self.font_size_input.update(cx, |s, cx| {
            s.set_value(format!("{:.0}", ui_prefs.font_size_px), window, cx);
        });
    }
}

const BENCH_FIRST_RENDER_PROMPT: &str =
    "Reply with one concise sentence confirming ClaraOS GPUI rendering works.";
const BENCH_FIRST_RENDER_TIMEOUT: Duration = Duration::from_secs(60);

enum BenchPhase {
    Disabled,
    WaitingForReady,
    InFlight {
        request_id: u64,
    },
    Terminal {
        request_id: u64,
        error: Option<String>,
    },
    Finished,
}

struct BenchFirstRenderState {
    phase: BenchPhase,
    succeeded: Arc<AtomicBool>,
    started_at: Instant,
}

impl BenchFirstRenderState {
    fn disabled() -> Self {
        Self {
            phase: BenchPhase::Disabled,
            succeeded: Arc::new(AtomicBool::new(false)),
            started_at: Instant::now(),
        }
    }

    fn enabled(succeeded: Arc<AtomicBool>) -> Self {
        Self {
            phase: BenchPhase::WaitingForReady,
            succeeded,
            started_at: Instant::now(),
        }
    }
}

/// Root GPUI view for Clara OS.
#[allow(clippy::struct_excessive_bools)]
pub struct ClaraGpuiApp {
    paths: ClaraPaths,
    core_config: ClaraConfig,
    ui_prefs: UiPreferences,
    core_config_malformed: bool,
    ui_prefs_malformed: bool,
    config_diagnostic: Option<String>,

    backend: Option<BackendBridge>,
    conversation: ConversationState,
    connection: ConnectionState,
    active_model_id: Option<String>,
    speculative_active: bool,
    spec_depth_active: usize,
    radix_hit_rate: Option<f64>,
    kv_free_pages: Option<usize>,
    kv_utilization_ratio: Option<f64>,
    emergency_stopped: bool,
    lifecycle_state: LifecycleState,
    resources: HostResources,

    composer_state: Entity<TextareaState>,
    reasoning_select: Entity<SelectState<SearchableVec<&'static str>>>,
    transcript_scroll: ScrollHandle,
    pinned_to_bottom: bool,
    show_preferences: bool,
    status_notice: Option<String>,
    last_copy_id: Option<u64>,

    prefs_form: PreferencesFormState,

    ui_model: Option<ClaraUiModel>,
    active_tab: DesktopTab,
    permissions_subtab: PermissionsSubTab,
    autonomy_control_state: AutonomyControlState,
    autonomy_projects: Vec<AutonomyProjectSummary>,
    autonomy_pending_approvals: Vec<PendingApprovalSummary>,
    autonomy_last_activity: String,
    autonomy_runtime_mode: String,
    expanded_project_details: HashSet<String>,
    todo_input: Entity<InputState>,
    event_input: Entity<InputState>,
    routine_input: Entity<InputState>,
    project_title_input: Entity<InputState>,
    project_goal_input: Entity<InputState>,
    memory_query_input: Entity<InputState>,
    diagnostics: DiagnosticsUiState,
    diagnostics_source_input: Entity<InputState>,
    context_governance: ContextGovernanceState,
    library: LibraryUiState,

    focus_handle: FocusHandle,
    scheduled_first_paint_request_id: Option<u64>,
    bench: BenchFirstRenderState,
    _poll_task: Task<()>,
    _subscriptions: Vec<gpui::Subscription>,
}

impl Focusable for ClaraGpuiApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl ClaraGpuiApp {
    /// Construct the root GPUI view, load XDG config safely, and start the off-thread runtime.
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        Self::new_with_bench(window, cx, BenchFirstRenderState::disabled())
    }

    /// Construct the root GPUI view in `--bench-first-render` mode.
    pub fn new_for_bench(
        window: &mut Window,
        cx: &mut Context<Self>,
        succeeded: Arc<AtomicBool>,
    ) -> Self {
        Self::new_with_bench(window, cx, BenchFirstRenderState::enabled(succeeded))
    }

    #[allow(clippy::too_many_lines)]
    fn new_with_bench(
        window: &mut Window,
        cx: &mut Context<Self>,
        bench: BenchFirstRenderState,
    ) -> Self {
        let mut startup_error: Option<String> = None;
        let paths = match ClaraPaths::resolve() {
            Ok(paths) => paths,
            Err(err) => {
                startup_error = Some(format!("Failed to resolve ClaraPaths: {err}"));
                let root = std::env::temp_dir().join("clara-os-fallback");
                ClaraPaths {
                    config_dir: root.join("config"),
                    data_dir: root.join("data"),
                    state_dir: root.join("state"),
                    cache_dir: root.join("cache"),
                    config_file: root.join("config").join("clara.toml"),
                }
            }
        };
        let loaded = load_settings_preserving_malformed(paths.clone()).unwrap_or_else(|err| {
            let fallback = ClaraConfig {
                paths: Some(paths.clone()),
                ..Default::default()
            };
            crate::state::LoadedSettings {
                paths: paths.clone(),
                core_config: fallback,
                ui_prefs: UiPreferences::default(),
                core_config_malformed: true,
                ui_prefs_malformed: false,
                diagnostic: Some(err),
            }
        });

        let (backend, connection) =
            match BackendBridge::spawn(loaded.paths.clone(), loaded.core_config.clone()) {
                Ok(bridge) => (Some(bridge), ConnectionState::Connecting),
                Err(err) => {
                    let msg = format!("Failed to start backend: {err}");
                    if startup_error.is_none() {
                        startup_error = Some(msg.clone());
                    }
                    (None, ConnectionState::Error(msg))
                }
            };

        let composer_state = cx.new(|cx| {
            let mut s = TextareaState::new(window, cx).rows(3).placeholder(
                "Write to Clara Pennington... (Enter to send, Shift+Enter for newline)",
            );
            s.set_submit_on_enter(true, cx);
            s
        });

        let prefs_form =
            PreferencesFormState::new(&loaded.core_config, &loaded.ui_prefs, window, cx);

        let (reasoning_select, sub_reasoning) =
            Self::init_reasoning_select(loaded.ui_prefs.reasoning_effort, window, cx);

        let sub_composer = cx.subscribe_in(
            &composer_state,
            window,
            |this, _state, event: &InputEvent, window, cx| {
                if let InputEvent::PressEnter {
                    secondary: false,
                    shift: false,
                } = event
                {
                    this.submit_chat(window, cx);
                }
            },
        );

        let poll_task = cx.spawn(async move |this, cx| {
            let mut tick_count: u64 = 0;
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(25))
                    .await;
                tick_count = tick_count.saturating_add(1);
                let alive = this
                    .update(cx, |app, cx| {
                        app.poll_backend_events(cx);
                        app.tick_bench(cx);
                        // Refresh health & host RAM/VRAM every ~4s when idle.
                        if tick_count % 160 == 0 {
                            app.send_backend(BackendCommand::RefreshHealth);
                            app.send_backend(BackendCommand::RefreshResources);
                        }
                    })
                    .is_ok();
                if !alive {
                    break;
                }
            }
        });

        let (ui_model, ui_model_error) = match ClaraUiModel::open(&loaded.paths) {
            Ok(model) => (Some(model), None),
            Err(err) => (None, Some(format!("Failed to open UI model store: {err}"))),
        };
        let initial_notice = match (startup_error.clone(), ui_model_error) {
            (Some(a), Some(b)) => Some(format!("{a}; {b}")),
            (a, b) => a.or(b),
        };
        let todo_input =
            PreferencesFormState::new_input("New task title...", String::new(), window, cx);
        let event_input = PreferencesFormState::new_input(
            "New calendar event title...",
            String::new(),
            window,
            cx,
        );
        let routine_input = PreferencesFormState::new_input(
            "New daily routine title...",
            String::new(),
            window,
            cx,
        );
        let project_title_input =
            PreferencesFormState::new_input("New project title...", String::new(), window, cx);
        let project_goal_input =
            PreferencesFormState::new_input("Goal...", String::new(), window, cx);
        let memory_query_input =
            PreferencesFormState::new_input("Search semantic memory...", String::new(), window, cx);
        let initial_source_root = std::env::current_dir()
            .ok()
            .filter(|dir| dir.join("Cargo.toml").is_file());
        let diagnostics_source_input = PreferencesFormState::new_input(
            "Optional Cargo workspace source root (leave empty for installed-only)",
            initial_source_root
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            window,
            cx,
        );
        if let Some(ref bridge) = backend {
            let _ = bridge.send(BackendCommand::LoadDiagnosticsHistory {
                source_root: initial_source_root.clone(),
            });
            let _ = bridge.send(BackendCommand::InspectMemorySources {
                query: None,
                limit: 15,
            });
            let _ = bridge.send(BackendCommand::RefreshLibrary);
        }

        let focus_handle = cx.focus_handle();
        let composer_focus = composer_state.read(cx).focus_handle(cx);
        window.focus(&composer_focus, cx);

        Self {
            paths: loaded.paths,
            active_model_id: loaded.core_config.inference.default_model.clone(),
            speculative_active: loaded.core_config.inference.spec_enabled,
            spec_depth_active: loaded.core_config.inference.spec_depth,
            core_config: loaded.core_config,
            ui_prefs: loaded.ui_prefs,
            core_config_malformed: loaded.core_config_malformed,
            ui_prefs_malformed: loaded.ui_prefs_malformed,
            config_diagnostic: loaded.diagnostic.or_else(|| startup_error.clone()),
            backend,
            conversation: ConversationState::new(),
            connection,
            radix_hit_rate: None,
            kv_free_pages: None,
            kv_utilization_ratio: None,
            emergency_stopped: false,
            lifecycle_state: LifecycleState::Idle,
            resources: HostResources::default(),
            composer_state,
            reasoning_select,
            transcript_scroll: ScrollHandle::new(),
            pinned_to_bottom: true,
            show_preferences: false,
            status_notice: initial_notice,
            last_copy_id: None,
            prefs_form,
            ui_model,
            active_tab: DesktopTab::Chat,
            permissions_subtab: PermissionsSubTab::Resources,
            autonomy_control_state: AutonomyControlState::Paused,
            autonomy_projects: Vec::new(),
            autonomy_pending_approvals: Vec::new(),
            autonomy_last_activity: "Autonomy standing by while ClaraOS is open.".to_string(),
            autonomy_runtime_mode: "Runs while ClaraOS is open".to_string(),
            expanded_project_details: HashSet::new(),
            todo_input,
            event_input,
            routine_input,
            project_title_input,
            project_goal_input,
            memory_query_input,
            diagnostics: DiagnosticsUiState::new(initial_source_root),
            diagnostics_source_input,
            context_governance: ContextGovernanceState::default(),
            library: LibraryUiState::default(),
            focus_handle,
            scheduled_first_paint_request_id: None,
            bench,
            _poll_task: poll_task,
            _subscriptions: vec![sub_composer, sub_reasoning],
        }
    }

    fn init_reasoning_select(
        initial: ReasoningEffort,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> (
        Entity<SelectState<SearchableVec<&'static str>>>,
        gpui::Subscription,
    ) {
        let reasoning_select = cx.new(|cx| {
            SelectState::new(
                SearchableVec::new(ReasoningEffort::ALL_LABELS.to_vec()),
                Some(IndexPath::default().row(initial.index())),
                window,
                cx,
            )
        });
        let sub_reasoning = cx.subscribe_in(
            &reasoning_select,
            window,
            |this, _state, event: &SelectEvent<SearchableVec<&'static str>>, _window, cx| {
                if let SelectEvent::Confirm(Some(label)) = event {
                    let effort = ReasoningEffort::from_label(label);
                    if this.ui_prefs.reasoning_effort != effort {
                        this.ui_prefs.reasoning_effort = effort;
                        let mut notice = format!("Reasoning effort: {}", effort.label());
                        if !this.core_config_malformed && !this.ui_prefs_malformed {
                            if let Err(err) = save_preferences_atomic(
                                &this.paths,
                                &this.core_config,
                                &this.ui_prefs,
                                false,
                                false,
                                false,
                            ) {
                                notice = format!(
                                    "Reasoning effort: {} (failed to save preferences: {err})",
                                    effort.label()
                                );
                            }
                        }
                        this.status_notice = Some(notice);
                        cx.notify();
                    }
                }
            },
        );
        (reasoning_select, sub_reasoning)
    }

    fn send_backend(&self, cmd: BackendCommand) -> bool {
        self.backend.as_ref().is_some_and(|b| b.send(cmd))
    }

    #[allow(clippy::too_many_lines)]
    fn poll_backend_events(&mut self, cx: &mut Context<Self>) {
        let Some(ref backend) = self.backend else {
            return;
        };
        let events = backend.drain_events();
        if events.is_empty() {
            return;
        }
        let mut changed = false;
        let mut should_scroll = false;

        for ev in events {
            match &ev {
                BackendEvent::HealthUpdated {
                    connected,
                    model_id,
                    speculative_enabled,
                    spec_depth,
                    radix_hit_rate,
                    kv_free_pages,
                    kv_utilization_ratio,
                    emergency_stopped,
                    lifecycle_state,
                    error,
                } => {
                    self.active_model_id.clone_from(model_id);
                    self.speculative_active = *speculative_enabled;
                    self.spec_depth_active = *spec_depth;
                    self.radix_hit_rate = *radix_hit_rate;
                    self.kv_free_pages = *kv_free_pages;
                    self.kv_utilization_ratio = *kv_utilization_ratio;
                    self.emergency_stopped = *emergency_stopped;
                    self.lifecycle_state = *lifecycle_state;
                    if self.conversation.active_request_id.is_none() {
                        self.connection = if *connected {
                            ConnectionState::Ready
                        } else if let Some(err) = error {
                            ConnectionState::Error(err.clone())
                        } else {
                            ConnectionState::Disconnected
                        };
                    }
                    changed = true;
                }
                BackendEvent::ResourcesUpdated(res) => {
                    self.resources = *res;
                    changed = true;
                }
                BackendEvent::EmergencyStopUpdated {
                    active,
                    lifecycle_state,
                    error,
                } => {
                    self.emergency_stopped = *active;
                    self.lifecycle_state = *lifecycle_state;
                    if let Some(err) = error {
                        self.status_notice = Some(format!("Supervisor error: {err}"));
                    } else if *active {
                        self.status_notice =
                            Some("Supervisor Emergency Stop activated.".to_string());
                    } else {
                        self.status_notice = Some("Supervisor Emergency Stop cleared.".to_string());
                    }
                    changed = true;
                }
                BackendEvent::StreamDelta { .. } => {
                    if self.conversation.apply_event(&ev) {
                        should_scroll = true;
                        changed = true;
                    }
                }
                BackendEvent::StreamCompleted { request_id, .. } => {
                    if self.conversation.apply_event(&ev) {
                        self.connection = ConnectionState::Ready;
                        should_scroll = true;
                        changed = true;
                    }
                    if matches!(self.bench.phase, BenchPhase::InFlight { request_id: id } if id == *request_id)
                    {
                        self.bench.phase = BenchPhase::Terminal {
                            request_id: *request_id,
                            error: None,
                        };
                    }
                }
                BackendEvent::StreamCancelled { request_id, .. } => {
                    if self.conversation.apply_event(&ev) {
                        self.connection = ConnectionState::Ready;
                        self.status_notice =
                            Some("Generation cancelled via Infer stream abort.".to_string());
                        changed = true;
                    }
                    if matches!(self.bench.phase, BenchPhase::InFlight { request_id: id } if id == *request_id)
                    {
                        self.bench.phase = BenchPhase::Terminal {
                            request_id: *request_id,
                            error: Some("Stream cancelled".to_string()),
                        };
                    }
                }
                BackendEvent::StreamFailed {
                    request_id, error, ..
                } => {
                    if self.conversation.apply_event(&ev) {
                        self.connection = if is_connection_failure(error) {
                            ConnectionState::Error(error.clone())
                        } else {
                            ConnectionState::Ready
                        };
                        self.status_notice = Some(format!("Inference error: {error}"));
                        changed = true;
                    }
                    if matches!(self.bench.phase, BenchPhase::InFlight { request_id: id } if id == *request_id)
                    {
                        self.bench.phase = BenchPhase::Terminal {
                            request_id: *request_id,
                            error: Some(error.clone()),
                        };
                    }
                }
                BackendEvent::AutonomySnapshot {
                    control_state,
                    projects,
                    pending_approvals,
                    last_activity_summary,
                    runtime_mode,
                } => {
                    self.autonomy_control_state = *control_state;
                    self.autonomy_projects.clone_from(projects);
                    self.autonomy_pending_approvals
                        .clone_from(pending_approvals);
                    self.autonomy_last_activity
                        .clone_from(last_activity_summary);
                    self.autonomy_runtime_mode.clone_from(runtime_mode);
                    changed = true;
                }
                BackendEvent::LibraryIngested { summary } => {
                    self.status_notice = Some(summary.clone());
                    self.autonomy_last_activity.clone_from(summary);
                    changed = true;
                }
                BackendEvent::LibraryStatusUpdated(_) | BackendEvent::LibraryError(_) => {
                    if let BackendEvent::LibraryError(ref err) = ev {
                        self.status_notice = Some(err.clone());
                        changed = true;
                    }
                    if self.library.apply_event(&ev) {
                        changed = true;
                    }
                }
                BackendEvent::OperationalStatus {
                    status_text,
                    verified,
                    ..
                } => {
                    self.status_notice = Some(status_text.clone());
                    if *verified {
                        self.autonomy_last_activity.clone_from(status_text);
                    }
                    changed = true;
                }
                BackendEvent::SessionRestored { session, turns } => {
                    self.conversation
                        .restore_from_session(session.as_ref(), turns.clone());
                    should_scroll = true;
                    changed = true;
                }
                BackendEvent::DiagnosticsHistoryLoaded { .. }
                | BackendEvent::DiagnosticsStarted { .. }
                | BackendEvent::DiagnosticsProgress { .. }
                | BackendEvent::DiagnosticsFinished { .. }
                | BackendEvent::DiagnosticsFailed { .. }
                | BackendEvent::RepairPreviewed { .. }
                | BackendEvent::RepairApplied { .. }
                | BackendEvent::DiagnosticReportExported { .. } => {
                    if self.diagnostics.apply_event(&ev) {
                        changed = true;
                    }
                }
                BackendEvent::ContextStatusUpdated(_)
                | BackendEvent::AffectiveStateUpdated { .. }
                | BackendEvent::MemorySourcesLoaded(_)
                | BackendEvent::MemoryActionCompleted { .. }
                | BackendEvent::RetentionPolicyUpdated(_)
                | BackendEvent::RetentionSweepPreviewed(_)
                | BackendEvent::RetentionSweepExecuted { .. }
                | BackendEvent::ContextCheckpointCreated { .. }
                | BackendEvent::ContextGovernanceError(_) => {
                    if let BackendEvent::ContextGovernanceError(ref err) = ev {
                        self.status_notice = Some(err.clone());
                        changed = true;
                    }
                    if self.context_governance.apply_event(&ev) {
                        if matches!(
                            ev,
                            BackendEvent::MemoryActionCompleted { .. }
                                | BackendEvent::RetentionSweepExecuted { .. }
                        ) {
                            if let Some(ref bridge) = self.backend {
                                let _ = bridge.send(BackendCommand::InspectMemorySources {
                                    query: None,
                                    limit: 15,
                                });
                            }
                        }
                        changed = true;
                    }
                }
            }
        }

        if should_scroll && self.ui_prefs.auto_scroll && self.pinned_to_bottom {
            self.transcript_scroll.scroll_to_bottom();
        }
        if changed {
            cx.notify();
        }
        if matches!(self.bench.phase, BenchPhase::WaitingForReady)
            && matches!(self.connection, ConnectionState::Ready)
        {
            self.bench_submit_prompt(cx);
        }
        self.maybe_finish_bench(cx);
    }

    fn bench_submit_prompt(&mut self, cx: &mut Context<Self>) {
        if !matches!(self.bench.phase, BenchPhase::WaitingForReady) {
            return;
        }
        match self.send_prompt_text(BENCH_FIRST_RENDER_PROMPT, cx) {
            Ok(req_id) => {
                self.bench.phase = BenchPhase::InFlight { request_id: req_id };
            }
            Err(err) => {
                eprintln!("bench-first-render failed to submit prompt: {err:?}");
                self.bench.phase = BenchPhase::Finished;
                cx.quit();
            }
        }
    }

    fn tick_bench(&mut self, cx: &mut Context<Self>) {
        if matches!(
            self.bench.phase,
            BenchPhase::Disabled | BenchPhase::Finished
        ) {
            return;
        }
        if self.bench.started_at.elapsed() >= BENCH_FIRST_RENDER_TIMEOUT {
            eprintln!(
                "bench-first-render timed out after {}s",
                BENCH_FIRST_RENDER_TIMEOUT.as_secs()
            );
            self.bench.phase = BenchPhase::Finished;
            cx.quit();
        }
    }

    fn maybe_finish_bench(&mut self, cx: &mut Context<Self>) {
        let BenchPhase::Terminal { request_id, error } = &self.bench.phase else {
            return;
        };
        let req_id = *request_id;
        if self.conversation.pending_first_paint_request_id() == Some(req_id) {
            return;
        }
        let error = error.clone();
        if let Some(msg) = self.conversation.assistant_message(req_id) {
            if let Some(first_rendered_text_ms) = msg.first_rendered_text_ms {
                let payload = serde_json::json!({
                    "first_rendered_text_ms": first_rendered_text_ms,
                    "user_ttft_ms": msg.ttft_ms,
                    "total_ms": msg.total_ms,
                    "completion_tokens": msg.tokens_generated,
                });
                println!("{payload}");
                if let Some(err) = &error {
                    eprintln!("bench-first-render failed: {err}");
                } else {
                    self.bench.succeeded.store(true, Ordering::SeqCst);
                }
                self.bench.phase = BenchPhase::Finished;
                cx.quit();
                return;
            }
        }
        if let Some(err) = &error {
            eprintln!("bench-first-render failed before first rendered text: {err}");
        } else {
            eprintln!("bench-first-render completed without rendered assistant text");
        }
        self.bench.phase = BenchPhase::Finished;
        cx.quit();
    }

    fn schedule_first_paint_if_pending(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(req_id) = self.conversation.pending_first_paint_request_id() else {
            return;
        };
        if self.scheduled_first_paint_request_id == Some(req_id) {
            return;
        }
        self.scheduled_first_paint_request_id = Some(req_id);
        cx.on_next_frame(window, move |this, _window, cx| {
            if this.scheduled_first_paint_request_id == Some(req_id) {
                this.scheduled_first_paint_request_id = None;
            }
            if let Some(ms) = this.conversation.mark_first_frame_painted(req_id) {
                tracing::info!(
                    request_id = req_id,
                    first_rendered_text_ms = ms,
                    "gpui first rendered text"
                );
                cx.notify();
            }
            this.maybe_finish_bench(cx);
        });
    }

    fn update_pin_state(&mut self) {
        let max_y = self.transcript_scroll.max_offset().y;
        if max_y <= px(1.0) {
            self.pinned_to_bottom = true;
            return;
        }
        let cur_y = self.transcript_scroll.offset().y;
        self.pinned_to_bottom = (cur_y + max_y).abs() <= px(28.0);
    }

    fn send_prompt_text(
        &mut self,
        draft: &str,
        cx: &mut Context<Self>,
    ) -> Result<u64, SendRejected> {
        let mut assembled_chat_prompt = self
            .core_config
            .persona
            .assemble_chat_system_prompt(&self.core_config.persona_name);
        if let Some(directive) = self.ui_prefs.reasoning_effort.prompt_directive() {
            assembled_chat_prompt.push_str("\n\n");
            assembled_chat_prompt.push_str(directive);
        }
        let (request_id, _messages) =
            self.conversation
                .begin_send(draft, &assembled_chat_prompt, self.emergency_stopped)?;
        let content = draft.trim().to_string();
        let session_id = self.conversation.current_session_id;
        let fresh_context = self.conversation.fresh_context;
        let durable_request_id = self.conversation.durable_request_id(request_id);
        self.connection = ConnectionState::Generating;
        self.status_notice = None;
        self.pinned_to_bottom = true;
        self.transcript_scroll.scroll_to_bottom();

        if !self.send_backend(BackendCommand::SendChat {
            session_id,
            request_id,
            durable_request_id: Some(durable_request_id),
            content,
            max_tokens: self.ui_prefs.reasoning_effort.max_tokens(),
            temperature: 0.4,
            fresh_context,
        }) {
            let _ = self.conversation.apply_event(&BackendEvent::StreamFailed {
                request_id,
                error: "Backend command queue full".to_string(),
                had_partial_output: false,
            });
            self.connection = ConnectionState::Error("Queue saturated".to_string());
        }
        cx.notify();
        Ok(request_id)
    }

    fn submit_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // Restore any pending draft first if composer was empty? No, user just hit Send.
        let draft = self.composer_state.read(cx).value().to_string();
        if matches!(self.connection, ConnectionState::Disconnected) {
            // Preserve unsent draft on recoverable connection failure!
            self.status_notice = Some("Infer is disconnected; unsent draft preserved.".to_string());
            self.send_backend(BackendCommand::RefreshHealth);
            cx.notify();
            return;
        }

        match self.send_prompt_text(&draft, cx) {
            Ok(_request_id) => {
                self.composer_state
                    .update(cx, |s, cx| s.set_value("", window, cx));
            }
            Err(SendRejected::EmptyDraft) => {}
            Err(SendRejected::RequestAlreadyInFlight) => {
                self.status_notice =
                    Some("Wait for the active response or press Stop.".to_string());
                cx.notify();
            }
            Err(SendRejected::EmergencyStopped) => {
                self.status_notice =
                    Some("Blocked: Supervisor Emergency Stop is active.".to_string());
                cx.notify();
            }
        }
    }

    fn stop_response(&mut self, cx: &mut Context<Self>) {
        if let Some(request_id) = self.conversation.active_request_id {
            self.connection = ConnectionState::Cancelling;
            self.send_backend(BackendCommand::CancelChat { request_id });
            cx.notify();
        }
    }

    fn browse_portrait(window: &mut Window, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Select Clara Portrait Image".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(first) = paths.into_iter().next() {
                    let path_str = first.to_string_lossy().into_owned();
                    let _ = this.update_in(cx, |app, window, cx| {
                        app.prefs_form
                            .portrait_input
                            .update(cx, |s, cx| s.set_value(path_str.clone(), window, cx));
                        app.ui_prefs.portrait_path = Some(path_str);
                        app.status_notice =
                            Some("Portrait selected (save preferences to persist).".to_string());
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    fn collect_persona_inputs(
        &self,
        cx: &Context<Self>,
    ) -> Result<(String, String, String, String), &'static str> {
        let name = self
            .prefs_form
            .persona_name_input
            .read(cx)
            .value()
            .trim()
            .to_string();
        if name.is_empty() {
            return Err("Persona Name cannot be empty.");
        }
        let bio = self
            .prefs_form
            .persona_bio_input
            .read(cx)
            .value()
            .trim()
            .to_string();
        let chat = self
            .prefs_form
            .chat_prompt_input
            .read(cx)
            .value()
            .trim()
            .to_string();
        if chat.is_empty() {
            return Err("Chat System Prompt cannot be empty.");
        }
        let cognitive = self
            .prefs_form
            .cognitive_prompt_input
            .read(cx)
            .value()
            .trim()
            .to_string();
        if cognitive.is_empty() {
            return Err("Autonomous / Cognitive System Prompt cannot be empty.");
        }
        Ok((name, bio, chat, cognitive))
    }

    fn build_saved_configs(
        &self,
        cx: &Context<Self>,
    ) -> Result<(ClaraConfig, UiPreferences), String> {
        let (persona_name, bio, chat_system_prompt, cognitive_system_prompt) =
            self.collect_persona_inputs(cx).map_err(str::to_string)?;

        let read_trimmed =
            |entity: &Entity<InputState>| -> String { entity.read(cx).value().trim().to_string() };
        let opt_non_empty = |entity: &Entity<InputState>| -> Option<String> {
            let s = read_trimmed(entity);
            (!s.is_empty()).then_some(s)
        };

        let spec_depth: usize = read_trimmed(&self.prefs_form.spec_depth_input)
            .parse()
            .map_err(|_| "Speculative depth must be an integer (1..=7).".to_string())?;
        if !(1..=7).contains(&spec_depth) {
            return Err("Speculative depth must be between 1 and 7.".to_string());
        }
        let font_size_px: f32 = read_trimmed(&self.prefs_form.font_size_input)
            .parse()
            .map_err(|_| {
                format!("Text size must be a number ({MIN_FONT_SIZE_PX}..={MAX_FONT_SIZE_PX}).")
            })?;

        let mut next_core = self.core_config.clone();
        next_core.persona_name = persona_name;
        next_core.persona.bio = bio;
        next_core.persona.chat_system_prompt = chat_system_prompt;
        next_core.persona.cognitive_system_prompt = cognitive_system_prompt;
        next_core.inference.endpoint = opt_non_empty(&self.prefs_form.endpoint_input);
        next_core.inference.default_model = opt_non_empty(&self.prefs_form.model_input);
        next_core.inference.draft_model = opt_non_empty(&self.prefs_form.draft_input);
        next_core.inference.spec_enabled = self.prefs_form.spec_enabled;
        next_core.inference.spec_depth = spec_depth;

        let next_ui = UiPreferences {
            portrait_path: opt_non_empty(&self.prefs_form.portrait_input),
            font_size_px,
            auto_scroll: self.prefs_form.auto_scroll,
            show_telemetry: self.prefs_form.show_telemetry,
            reasoning_effort: self.ui_prefs.reasoning_effort,
        };
        Ok((next_core, next_ui))
    }

    fn save_preferences(&mut self, allow_overwrite_malformed: bool, cx: &mut Context<Self>) {
        let (next_core, next_ui) = match self.build_saved_configs(cx) {
            Ok(pair) => pair,
            Err(msg) => {
                self.status_notice = Some(msg);
                cx.notify();
                return;
            }
        };

        match save_preferences_atomic(
            &self.paths,
            &next_core,
            &next_ui,
            allow_overwrite_malformed,
            self.core_config_malformed,
            self.ui_prefs_malformed,
        ) {
            Ok(()) => {
                self.core_config = next_core.clone();
                self.ui_prefs = next_ui;
                self.core_config_malformed = false;
                self.ui_prefs_malformed = false;
                self.config_diagnostic = None;
                self.status_notice =
                    Some("Preferences saved atomically to XDG config.".to_string());
                self.send_backend(BackendCommand::Configure {
                    core_config: Box::new(next_core),
                });
            }
            Err(err) => {
                self.status_notice = Some(err);
            }
        }
        cx.notify();
    }

    fn reload_preferences(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match load_settings_preserving_malformed(self.paths.clone()) {
            Ok(loaded) => {
                self.core_config = loaded.core_config.clone();
                self.ui_prefs = loaded.ui_prefs.clone();
                self.core_config_malformed = loaded.core_config_malformed;
                self.ui_prefs_malformed = loaded.ui_prefs_malformed;
                self.config_diagnostic = loaded.diagnostic;
                self.prefs_form
                    .sync_from(&self.core_config, &self.ui_prefs, window, cx);
                self.reasoning_select.update(cx, |s, cx| {
                    s.set_selected_index(
                        Some(IndexPath::default().row(self.ui_prefs.reasoning_effort.index())),
                        window,
                        cx,
                    );
                });
                self.status_notice = Some("Reloaded configuration from disk.".to_string());
                self.send_backend(BackendCommand::Configure {
                    core_config: Box::new(loaded.core_config),
                });
            }
            Err(err) => {
                self.status_notice = Some(err);
            }
        }
        cx.notify();
    }

    fn render_sidebar_telemetry(&self, p: ClaraPalette) -> gpui::Div {
        let fmt_mib =
            |v: Option<u64>| v.map_or_else(|| "Unavailable".to_string(), |m| format!("{m} MiB"));
        let model_display = self
            .active_model_id
            .as_deref()
            .and_then(|s| Path::new(s).file_name().and_then(|f| f.to_str()))
            .or(self.active_model_id.as_deref())
            .unwrap_or("Unavailable");

        let status_color = match &self.connection {
            ConnectionState::Ready | ConnectionState::Generating => p.accent,
            ConnectionState::Connecting | ConnectionState::Cancelling => p.warn_amber,
            ConnectionState::Disconnected | ConnectionState::Error(_) => p.error_rose,
        };

        let mut status_col = div()
            .flex()
            .flex_col()
            .gap_1()
            .text_xs()
            .text_color(p.ink_primary)
            .child(
                div()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(status_color)
                    .child(format!("Status: {}", self.connection.label())),
            )
            .child(format!("Model: {model_display}"))
            .child(format!(
                "Speculative: {}",
                if self.speculative_active {
                    format!("enabled (depth {})", self.spec_depth_active)
                } else {
                    "disabled".to_string()
                }
            ))
            .child(format!("Supervisor: {:?}", self.lifecycle_state));

        if self.ui_prefs.show_telemetry {
            status_col = status_col
                .child(format!(
                    "Host RAM: {} used / {} avail",
                    fmt_mib(self.resources.ram_used_mib),
                    fmt_mib(self.resources.ram_available_mib)
                ))
                .child(format!(
                    "GPU VRAM: {} used / {} free",
                    fmt_mib(self.resources.vram_used_mib),
                    fmt_mib(self.resources.vram_free_mib)
                ));
            if let (Some(free), Some(util)) = (self.kv_free_pages, self.kv_utilization_ratio) {
                status_col =
                    status_col.child(format!("KV Pages: {free} free ({:.1}% used)", util * 100.0));
            }
            if let Some(hit) = self.radix_hit_rate {
                status_col = status_col.child(format!("Radix Hit: {:.1}%", hit * 100.0));
            }
        }
        status_col
    }

    fn render_sidebar(&self, p: ClaraPalette, cx: &mut Context<Self>) -> AnyElement {
        let status_col = self.render_sidebar_telemetry(p);

        let stop_label = if self.emergency_stopped {
            "Clear Emergency Stop"
        } else {
            "Emergency Stop"
        };

        div()
            .w(px(280.0))
            .flex_shrink_0()
            .h_full()
            .bg(p.surface)
            .border_r_1()
            .border_color(p.border)
            .p_4()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .text_xl()
                    .font_weight(gpui::FontWeight::BOLD)
                    .text_color(p.ink_primary)
                    .child(self.core_config.persona_name.clone()),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(p.ink_secondary)
                    .child("Direct Infer adapter (session-only history)"),
            )
            .child(
                div()
                    .p_2()
                    .rounded_md()
                    .border_1()
                    .border_color(p.border)
                    .bg(p.surface_elevated)
                    .child(status_col),
            )
            .child(
                Button::new("emergency-stop-btn")
                    .label(stop_label)
                    .danger()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.send_backend(BackendCommand::ToggleEmergencyStop);
                        cx.notify();
                    })),
            )
            .into_any_element()
    }

    #[allow(clippy::too_many_lines)]
    fn render_message_bubble(
        &self,
        msg: &TranscriptMessage,
        p: ClaraPalette,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let is_user = msg.role == MessageRole::User;
        let bg = if is_user {
            p.surface_elevated
        } else {
            p.surface
        };
        let accent_border_col = if matches!(msg.status, MessageStatus::Error(_)) {
            p.error_rose
        } else if matches!(msg.status, MessageStatus::Interrupted) {
            p.warn_amber
        } else if is_user {
            p.secondary_accent
        } else {
            p.accent
        };

        let mut meta = match &msg.status {
            MessageStatus::Streaming => "Streaming…".to_string(),
            MessageStatus::Complete => msg.timestamp.format("%H:%M:%S").to_string(),
            MessageStatus::Interrupted => "Interrupted".to_string(),
            MessageStatus::Error(err) => format!("Error: {err}"),
        };
        if let Some(ttft) = msg.ttft_ms {
            let _ = write!(meta, " · TTFT {ttft:.0} ms");
        }
        if let Some(first_render) = msg.first_rendered_text_ms {
            let _ = write!(meta, " · Rendered {first_render:.0} ms");
        }
        if let Some(toks) = msg.tokens_generated {
            if toks > 0 {
                let _ = write!(meta, " · {toks} tok");
            }
        }
        if let Some(total) = msg.total_ms {
            if let Some(toks) = msg.tokens_generated {
                if total > 0.0 && toks > 0 {
                    #[allow(clippy::cast_precision_loss)]
                    let tps = (toks as f64) / (total / 1000.0);
                    let _ = write!(meta, " ({tps:.1} tok/s)");
                }
            }
        }

        let copy_id = msg.id;
        // One real copy per render; SharedString clones below are refcount bumps.
        let content_shared = SharedString::from(msg.content.clone());
        let copy_text: SharedString = content_shared.clone();
        let copy_label = if self.last_copy_id == Some(copy_id) {
            "Copied"
        } else {
            "Copy"
        };

        let role_label = if is_user {
            msg.role.label()
        } else {
            &self.core_config.persona_name
        };
        let header_row = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(if is_user {
                                p.secondary_accent
                            } else {
                                p.accent
                            })
                            .child(role_label.to_string()),
                    )
                    .child(
                        div()
                            .text_color(p.ink_secondary)
                            .child(format!("·  {meta}")),
                    ),
            )
            .child(
                Button::new(("copy-msg", copy_id))
                    .label(copy_label)
                    .ghost()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        // Clipboard API needs an owned String; this only copies on click.
                        cx.write_to_clipboard(ClipboardItem::new_string(copy_text.to_string()));
                        this.last_copy_id = Some(copy_id);
                        cx.notify();
                    })),
            );

        let body_text: SharedString =
            if msg.content.is_empty() && msg.status == MessageStatus::Streaming {
                "…".into()
            } else {
                content_shared
            };

        let body = div()
            .text_size(px(self.ui_prefs.font_size_px))
            .text_color(p.ink_primary)
            .line_height(px(self.ui_prefs.font_size_px * 1.45))
            .child(TextView::markdown(("msg-md", copy_id), body_text).selectable(true));

        let card = div()
            .max_w(px(760.0))
            .w_full()
            .p_4()
            .rounded_lg()
            .border_l_2()
            .border_color(accent_border_col)
            .bg(bg)
            .flex()
            .flex_col()
            .gap_2()
            .child(header_row)
            .child(body);

        if is_user {
            div()
                .w_full()
                .flex()
                .justify_end()
                .child(card)
                .into_any_element()
        } else {
            div()
                .w_full()
                .flex()
                .justify_start()
                .child(card)
                .into_any_element()
        }
    }

    fn pref_label(text: impl Into<SharedString>, p: ClaraPalette) -> impl IntoElement {
        div().text_xs().text_color(p.ink_primary).child(text.into())
    }

    fn render_persona_prefs(&self, p: ClaraPalette) -> gpui::Div {
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(Self::pref_label("Persona Name", p))
            .child(Input::new(&self.prefs_form.persona_name_input))
            .child(Self::pref_label("Biography / Description", p))
            .child(Textarea::new(&self.prefs_form.persona_bio_input).h(px(96.0)))
            .child(Self::pref_label("Chat System Prompt", p))
            .child(Textarea::new(&self.prefs_form.chat_prompt_input).h(px(110.0)))
            .child(Self::pref_label("Autonomous / Cognitive System Prompt", p))
            .child(Textarea::new(&self.prefs_form.cognitive_prompt_input).h(px(110.0)))
    }

    fn render_inference_prefs(&self, p: ClaraPalette, cx: &mut Context<Self>) -> gpui::Div {
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(Self::pref_label("Infer URL", p))
            .child(Input::new(&self.prefs_form.endpoint_input))
            .child(Self::pref_label("Target GGUF Model", p))
            .child(Input::new(&self.prefs_form.model_input))
            .child(Self::pref_label("Draft GGUF Model", p))
            .child(Input::new(&self.prefs_form.draft_input))
            .child(
                Checkbox::new("pref-spec-enabled")
                    .label("Enable speculative decoding")
                    .checked(self.prefs_form.spec_enabled)
                    .on_click(cx.listener(|this, checked: &bool, _, cx| {
                        this.prefs_form.spec_enabled = *checked;
                        cx.notify();
                    })),
            )
            .child(Self::pref_label("Speculative Depth (1..=7)", p))
            .child(Input::new(&self.prefs_form.spec_depth_input))
    }

    fn render_appearance_prefs(&self, p: ClaraPalette, cx: &mut Context<Self>) -> gpui::Div {
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(Self::pref_label("Clara Portrait Path", p))
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(
                        div()
                            .flex_1()
                            .child(Input::new(&self.prefs_form.portrait_input)),
                    )
                    .child(
                        Button::new("browse-portrait-btn")
                            .label("Browse…")
                            .on_click(cx.listener(|_, _, window, cx| {
                                Self::browse_portrait(window, cx);
                            })),
                    ),
            )
            .child(Self::pref_label(
                format!("Text Size ({MIN_FONT_SIZE_PX:.0}–{MAX_FONT_SIZE_PX:.0} px)"),
                p,
            ))
            .child(Input::new(&self.prefs_form.font_size_input))
            .child(
                Checkbox::new("pref-auto-scroll")
                    .label("Auto-scroll transcript when at bottom")
                    .checked(self.prefs_form.auto_scroll)
                    .on_click(cx.listener(|this, checked: &bool, _, cx| {
                        this.prefs_form.auto_scroll = *checked;
                        cx.notify();
                    })),
            )
            .child(
                Checkbox::new("pref-show-telemetry")
                    .label("Show RAM / VRAM & KV telemetry")
                    .checked(self.prefs_form.show_telemetry)
                    .on_click(cx.listener(|this, checked: &bool, _, cx| {
                        this.prefs_form.show_telemetry = *checked;
                        cx.notify();
                    })),
            )
    }

    fn render_preferences_panel(&self, p: ClaraPalette, cx: &mut Context<Self>) -> AnyElement {
        div()
            .w(px(360.0))
            .flex_shrink_0()
            .h_full()
            .bg(p.surface)
            .border_l_1()
            .border_color(p.border)
            .p_4()
            .overflow_y_scrollbar()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_lg()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(p.ink_primary)
                            .child("Preferences"),
                    )
                    .child(Button::new("close-prefs").label("Close").ghost().on_click(
                        cx.listener(|this, _, _, cx| {
                            this.show_preferences = false;
                            cx.notify();
                        }),
                    )),
            )
            .child(self.render_persona_prefs(p))
            .child(self.render_inference_prefs(p, cx))
            .child(self.render_appearance_prefs(p, cx))
            .child(
                div()
                    .flex()
                    .gap_2()
                    .pt_2()
                    .child(
                        Button::new("save-prefs-btn")
                            .label("Save")
                            .primary()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.save_preferences(false, cx);
                            })),
                    )
                    .child(
                        Button::new("reload-prefs-btn")
                            .label("Reload")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.reload_preferences(window, cx);
                            })),
                    ),
            )
            .when(
                self.core_config_malformed || self.ui_prefs_malformed,
                |el| {
                    el.child(
                        Button::new("overwrite-malformed-btn")
                            .label("Replace Malformed Config")
                            .danger()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.save_preferences(true, cx);
                            })),
                    )
                },
            )
            .into_any_element()
    }

    fn render_transcript_column(&self, p: ClaraPalette, cx: &mut Context<Self>) -> gpui::Div {
        let hidden_count = self.conversation.hidden_message_count();
        // Borrow the render window directly; cloning the full transcript per frame
        // would copy every message's content String on each redraw.
        let visible = self.conversation.visible_messages();

        let mut transcript_col = div().flex().flex_col().gap_4().p_5().w_full();
        if hidden_count > 0 {
            transcript_col = transcript_col.child(
                div().w_full().flex().justify_center().child(
                    Button::new("show-earlier-btn")
                        .label(format!("Show earlier messages ({hidden_count} hidden)"))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.conversation.reveal_earlier_messages();
                            cx.notify();
                        })),
                ),
            );
        }

        if let Some(logo_path) = self
            .ui_prefs
            .portrait_path
            .clone()
            .or_else(default_portrait_candidate)
            .filter(|path| Path::new(path).is_file())
        {
            let is_svg = Path::new(&logo_path)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("svg"));
            let logo_el = if is_svg {
                svg()
                    .path(SharedString::from(logo_path))
                    .h(px(140.0))
                    .w(px(360.0))
                    .into_any_element()
            } else {
                img(PathBuf::from(logo_path))
                    .h(px(140.0))
                    .max_w(px(360.0))
                    .object_fit(ObjectFit::Contain)
                    .into_any_element()
            };
            transcript_col =
                transcript_col.child(div().w_full().flex().justify_center().py_2().child(logo_el));
        }

        if visible.is_empty() {
            transcript_col = transcript_col.child(
                div()
                    .p_4()
                    .rounded_lg()
                    .border_1()
                    .border_color(p.border)
                    .bg(p.surface)
                    .text_color(p.ink_secondary)
                    .text_size(px(self.ui_prefs.font_size_px))
                    .child(
                        "Session ready. Enter a message below to converse with Clara via Infer.",
                    ),
            );
        } else {
            for msg in visible {
                transcript_col = transcript_col.child(self.render_message_bubble(msg, p, cx));
            }
        }
        transcript_col
    }

    #[allow(clippy::too_many_lines)]
    fn render_header(
        &self,
        is_generating: bool,
        p: ClaraPalette,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let status_dot_color = match &self.connection {
            ConnectionState::Ready | ConnectionState::Generating => p.border,
            ConnectionState::Connecting | ConnectionState::Cancelling => p.warn_amber,
            ConnectionState::Disconnected | ConnectionState::Error(_) => p.error_rose,
        };
        div()
            .w_full()
            .px_4()
            .py_2()
            .bg(p.accent)
            .border_b_1()
            .border_color(p.border)
            .text_color(p.ink_primary)
            .flex()
            .items_center()
            .justify_between()
            .gap_3()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .w(px(8.0))
                            .h(px(8.0))
                            .rounded_full()
                            .bg(status_dot_color),
                    )
                    .child(
                        div()
                            .text_base()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(p.ink_primary)
                            .child("Clara OS"),
                    )
                    .child(
                        div()
                            .px_2()
                            .py_0p5()
                            .rounded_full()
                            .bg(p.secondary_accent)
                            .border_1()
                            .border_color(p.border)
                            .text_xs()
                            .text_color(p.ink_on_dark)
                            .child(self.connection.label()),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(Button::new("refresh-health-btn").label("Refresh").on_click(
                        cx.listener(|this, _, _, cx| {
                            this.send_backend(BackendCommand::RefreshHealth);
                            this.send_backend(BackendCommand::RefreshResources);
                            this.send_backend(BackendCommand::RestoreSession);
                            if let Some(ref mut model) = this.ui_model {
                                if let Err(err) = refresh_ui_model_stores(model) {
                                    this.status_notice = Some(format!("Refresh failed: {err}"));
                                } else {
                                    this.status_notice = Some(model.status_banner.clone());
                                }
                            }
                            cx.notify();
                        }),
                    ))
                    .child(
                        Button::new("new-session-btn")
                            .label("New Session")
                            .disabled(is_generating)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.send_backend(BackendCommand::NewSession {
                                    title: None,
                                    fresh_context: false,
                                });
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("fresh-session-btn")
                            .label("Fresh Context")
                            .disabled(is_generating)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.send_backend(BackendCommand::NewSession {
                                    title: None,
                                    fresh_context: true,
                                });
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("toggle-prefs-btn")
                            .label(if self.show_preferences {
                                "Hide Preferences"
                            } else {
                                "Preferences"
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.show_preferences = !this.show_preferences;
                                cx.notify();
                            })),
                    ),
            )
    }

    fn render_tab_bar(&self, p: ClaraPalette, cx: &mut Context<Self>) -> gpui::Div {
        let mut bar = div()
            .w_full()
            .px_4()
            .py_2()
            .bg(p.surface)
            .border_b_1()
            .border_color(p.border)
            .flex()
            .flex_row()
            .flex_wrap()
            .items_center()
            .gap_2();
        for (idx, tab) in DesktopTab::ALL.into_iter().enumerate() {
            let active = self.active_tab == tab;
            let btn = Button::new(("nav-tab", idx)).small().label(tab.label());
            let btn = if active { btn.primary() } else { btn.ghost() };
            let pill = div()
                .rounded_full()
                .overflow_hidden()
                .border_1()
                .border_color(p.border)
                .bg(if active { p.accent } else { p.canvas })
                .child(btn.on_click(cx.listener(move |this, _, _, cx| {
                    this.active_tab = tab;
                    if tab == DesktopTab::Library {
                        this.library.in_flight = true;
                        this.send_backend(BackendCommand::RefreshLibrary);
                    }
                    if tab == DesktopTab::Autonomy {
                        this.send_backend(BackendCommand::RefreshAutonomy);
                    }
                    if tab == DesktopTab::Permissions {
                        this.send_backend(BackendCommand::RefreshResources);
                    }
                    if let Some(ref mut model) = this.ui_model {
                        if let Err(err) = refresh_ui_model_stores(model) {
                            this.status_notice =
                                Some(format!("Failed to refresh UI stores: {err}"));
                        }
                    }
                    cx.notify();
                })));
            bar = bar.child(pill);
        }
        bar
    }

    #[allow(clippy::too_many_lines)]
    fn render_library_tab(&self, p: ClaraPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let library_dir_label = if self.library.library_dir.is_empty() {
            "Resolving library folder...".to_string()
        } else {
            self.library.library_dir.clone()
        };
        let status_label = self.library.status_message.clone().unwrap_or_else(|| {
            "Drop files into the square to ingest into Clara's library.".to_string()
        });
        let dropzone_caption = if self.library.in_flight {
            "Ingesting / scanning library..."
        } else {
            "Drop files here"
        };

        div()
            .flex_1()
            .w_full()
            .p_5()
            .flex()
            .flex_col()
            .gap_4()
            .overflow_y_scrollbar()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .text_lg()
                                                    .font_weight(gpui::FontWeight::BOLD)
                                    .child("Library"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(p.ink_secondary)
                                    .child(format!("Folder: {library_dir_label}")),
                            ),
                    )
                    .child(
                        Button::new("refresh-library-btn")
                            .small()
                            .primary()
                            .disabled(self.library.in_flight)
                            .label("Refresh / Rescan Library")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.library.in_flight = true;
                                this.library.status_message = Some("Scanning library...".to_string());
                                if !this.send_backend(BackendCommand::RefreshLibrary) {
                                    this.library.in_flight = false;
                                    this.library.status_message =
                                        Some("Backend unavailable; could not refresh library.".to_string());
                                }
                                cx.notify();
                            })),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_wrap()
                    .items_start()
                    .gap_5()
                    .child(
                        div()
                            .id("library-dropzone")
                            .w(px(260.))
                            .h(px(260.))
                            .p_4()
                            .border_2()
                            .border_dashed()
                            .border_color(p.border)
                            .rounded_lg()
                            .bg(p.surface)
                            .flex()
                            .flex_col()
                            .items_center()
                            .justify_center()
                            .gap_2()
                            .drag_over::<gpui::ExternalPaths>(move |style, _paths, _window, _cx| {
                                style.bg(p.accent_soft).border_color(p.link_hover)
                            })
                            .on_drop::<gpui::ExternalPaths>(cx.listener(
                                |this, paths: &gpui::ExternalPaths, _window, cx| {
                                    let dropped: Vec<PathBuf> = paths.0.iter().cloned().collect();
                                    let (files, skipped): (Vec<PathBuf>, Vec<PathBuf>) =
                                        dropped.into_iter().partition(|path| path.is_file());
                                    if files.is_empty() {
                                        this.library.in_flight = false;
                                        this.library.status_message = Some(
                                            "Only files can be ingested; folders are skipped."
                                                .to_string(),
                                        );
                                        cx.notify();
                                        return;
                                    }
                                    this.library.in_flight = true;
                                    this.library.status_message = Some(if skipped.is_empty() {
                                        format!("Ingesting {} dropped file(s)...", files.len())
                                    } else {
                                        format!(
                                            "Ingesting {} file(s); skipped {} folder(s) (only files can be ingested).",
                                            files.len(),
                                            skipped.len()
                                        )
                                    });
                                    if !this.send_backend(BackendCommand::IngestLibraryFiles {
                                        paths: files,
                                    }) {
                                        this.library.in_flight = false;
                                        this.library.status_message = Some(
                                            "Backend unavailable; could not ingest dropped files."
                                                .to_string(),
                                        );
                                    }
                                    cx.notify();
                                },
                            ))
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(p.ink_primary)
                                    .child(dropzone_caption),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(p.ink_secondary)
                                    .child("Only individual files are supported; they are copied into the library folder and indexed for semantic recall."),
                            ),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(260.))
                            .p_4()
                            .rounded_md()
                            .bg(p.surface)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_col()
                            .gap_2()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .child("Ingestion Summary"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(p.ink_primary)
                                    .child(status_label),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(p.ink_secondary)
                                    .child(format!(
                                        "Last run: {} ingested • {} chunk(s) created • {} skipped",
                                        self.library.last_ingested_files,
                                        self.library.last_chunks_created,
                                        self.library.last_skipped_files,
                                    )),
                            )
                            .when(!self.library.warnings.is_empty(), |el| {
                                el.child(
                                    div()
                                        .mt_1()
                                        .flex()
                                        .flex_col()
                                        .gap_1()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::BOLD)
                                                .text_color(p.warn_amber)
                                                .child("Warnings:"),
                                        )
                                        .children(self.library.warnings.iter().map(|warn| {
                                            div()
                                                .text_xs()
                                                .text_color(p.warn_amber)
                                                .child(format!("• {warn}"))
                                        })),
                                )
                            }),
                    ),
            )
            .child(
                div()
                    .p_4()
                    .rounded_md()
                    .bg(p.surface)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::BOLD)
                            .child(format!("Library Files ({})", self.library.files.len())),
                    )
                    .when(self.library.files.is_empty(), |el| {
                        el.child(
                            div()
                                .text_xs()
                                .text_color(p.ink_secondary)
                                .child("No files in the library yet."),
                        )
                    })
                    .children(self.library.files.iter().map(|file| {
                        div()
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .bg(p.surface_elevated)
                            .border_1()
                            .border_color(p.accent)
                            .text_xs()
                            .text_color(p.ink_primary)
                            .child(file.clone())
                    })),
            )
    }

    #[allow(clippy::too_many_lines)]
    fn render_autonomy_tab(&self, p: ClaraPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let (status_label, status_color) = match self.autonomy_control_state {
            AutonomyControlState::Enabled => ("Enabled", p.ink_primary),
            AutonomyControlState::Paused => ("Paused", p.warn_amber),
            AutonomyControlState::Stopped => ("Stopped", p.error_rose),
        };
        let is_enabled = self.autonomy_control_state == AutonomyControlState::Enabled;
        let toggle_label = if is_enabled { "Pause" } else { "Resume" };
        let toggle_target = if is_enabled {
            AutonomyControlState::Paused
        } else {
            AutonomyControlState::Enabled
        };

        div()
            .flex_1()
            .w_full()
            .p_5()
            .flex()
            .flex_col()
            .gap_4()
            .overflow_y_scrollbar()
            .child(
                div()
                    .p_4()
                    .rounded_md()
                    .bg(p.surface)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_3()
                                    .child(
                                        div()
                                            .text_lg()
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .child("Autonomy & Initiative"),
                                    )
                                    .child(
                                        div()
                                            .px_2()
                                            .py_1()
                                            .rounded_sm()
                                            .bg(p.surface_elevated)
                                            .border_1()
                                            .border_color(status_color)
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(status_color)
                                            .child(status_label),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(p.ink_secondary)
                                            .child(self.autonomy_runtime_mode.clone()),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        Button::new("autonomy-toggle-btn")
                                            .small()
                                            .primary()
                                            .label(toggle_label)
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.send_backend(
                                                    BackendCommand::SetAutonomyState(toggle_target),
                                                );
                                                cx.notify();
                                            })),
                                    )
                                    .child(
                                        Button::new("autonomy-stop-btn")
                                            .small()
                                            .danger()
                                            .label("Stop")
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.send_backend(
                                                    BackendCommand::SetAutonomyState(
                                                        AutonomyControlState::Stopped,
                                                    ),
                                                );
                                                cx.notify();
                                            })),
                                    )
                                    .child(
                                        Button::new("autonomy-refresh-btn")
                                            .small()
                                            .ghost()
                                            .label("Refresh")
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.send_backend(BackendCommand::RefreshAutonomy);
                                                cx.notify();
                                            })),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(p.ink_primary)
                            .child(self.autonomy_last_activity.clone()),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .text_base()
                            .font_weight(gpui::FontWeight::BOLD)
                            .child(format!(
                                "Pending Approvals ({})",
                                self.autonomy_pending_approvals.len()
                            )),
                    )
                    .when(self.autonomy_pending_approvals.is_empty(), |el| {
                        el.child(
                            div()
                                .px_3()
                                .py_2()
                                .rounded_md()
                                .bg(p.surface)
                                .border_1()
                                .border_color(p.border)
                                .text_xs()
                                .text_color(p.ink_secondary)
                                .child("No pending approvals."),
                        )
                    })
                    .children(self.autonomy_pending_approvals.iter().enumerate().map(
                        |(idx, req)| {
                            let approval_id = req.id.clone();
                            let approval_id_decline = req.id.clone();
                            let categories_text = if req.categories.is_empty() {
                                "APPROVAL".to_string()
                            } else {
                                req.categories.join(" / ")
                            };
                            let effects_text = if req.proposed_effects.is_empty() {
                                req.action_kind.clone()
                            } else {
                                req.proposed_effects.join("; ")
                            };
                            div()
                                .px_3()
                                .py_3()
                                .rounded_md()
                                .bg(p.surface)
                                .border_1()
                                .border_color(p.warn_amber)
                                .flex()
                                .flex_col()
                                .gap_2()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .gap_2()
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap_2()
                                                .child(
                                                    div()
                                                        .px_2()
                                                        .py_1()
                                                        .rounded_sm()
                                                        .bg(p.surface_elevated)
                                                        .border_1()
                                                        .border_color(p.error_rose)
                                                        .text_xs()
                                                        .font_weight(gpui::FontWeight::BOLD)
                                                        .text_color(p.error_rose)
                                                        .child(categories_text),
                                                )
                                                .child(
                                                    div()
                                                        .text_sm()
                                                        .font_weight(gpui::FontWeight::BOLD)
                                                        .child(req.purpose.clone()),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap_2()
                                                .child(
                                                    Button::new(("approve-btn", idx))
                                                        .xsmall()
                                                        .primary()
                                                        .label("Approve")
                                                        .on_click(cx.listener(
                                                            move |this, _, _, cx| {
                                                                this.send_backend(
                                                                    BackendCommand::DecideApproval {
                                                                        approval_id: approval_id
                                                                            .clone(),
                                                                        approve: true,
                                                                    },
                                                                );
                                                                cx.notify();
                                                            },
                                                        )),
                                                )
                                                .child(
                                                    Button::new(("decline-btn", idx))
                                                        .xsmall()
                                                        .danger()
                                                        .label("Decline")
                                                        .on_click(cx.listener(
                                                            move |this, _, _, cx| {
                                                                this.send_backend(
                                                                    BackendCommand::DecideApproval {
                                                                        approval_id:
                                                                            approval_id_decline
                                                                                .clone(),
                                                                        approve: false,
                                                                    },
                                                                );
                                                                cx.notify();
                                                            },
                                                        )),
                                                ),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(p.ink_primary)
                                        .child(format!("Proposed effects: {effects_text}")),
                                )
                        },
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .text_base()
                            .font_weight(gpui::FontWeight::BOLD)
                            .child(format!("Projects ({})", self.autonomy_projects.len())),
                    )
                    .when(self.autonomy_projects.is_empty(), |el| {
                        el.child(
                            div()
                                .px_3()
                                .py_2()
                                .rounded_md()
                                .bg(p.surface)
                                .border_1()
                                .border_color(p.border)
                                .text_xs()
                                .text_color(p.ink_secondary)
                                .child("No autonomous or requested projects yet."),
                        )
                    })
                    .children(
                        self.autonomy_projects
                            .iter()
                            .enumerate()
                            .map(|(idx, proj)| {
                                let proj_id_toggle = proj.id.clone();
                                let proj_id_stop = proj.id.clone();
                                let proj_id_resume = proj.id.clone();
                                let is_expanded = self.expanded_project_details.contains(&proj.id);
                                let can_stop = proj.status == "Active";
                                let can_resume = proj.status == "Stopped";
                                let mut card = div()
                                    .px_3()
                                    .py_3()
                                    .rounded_md()
                                    .bg(p.surface)
                                    .border_1()
                                    .border_color(p.border)
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .gap_2()
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .gap_2()
                                                    .child(
                                                        div()
                                                            .text_sm()
                                                            .font_weight(gpui::FontWeight::BOLD)
                                                            .child(proj.title.clone()),
                                                    )
                                                    .child(
                                                        div()
                                                            .px_2()
                                                            .py_1()
                                                            .rounded_sm()
                                                            .bg(p.surface_elevated)
                                                            .border_1()
                                                            .border_color(p.accent)
                                                            .text_xs()
                                                            .child(proj.ownership_label.clone()),
                                                    )
                                                    .child(
                                                        div()
                                                            .px_2()
                                                            .py_1()
                                                            .rounded_sm()
                                                            .bg(p.surface_elevated)
                                                            .border_1()
                                                            .border_color(p.border)
                                                            .text_xs()
                                                            .child(proj.status.clone()),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .gap_2()
                                                    .child(
                                                        Button::new(("proj-details-btn", idx))
                                                            .xsmall()
                                                            .ghost()
                                                            .label(if is_expanded {
                                                                "Hide Details"
                                                            } else {
                                                                "Details / Evidence"
                                                            })
                                                            .on_click(
                                                                cx.listener(
                                                                    move |this, _, _, cx| {
                                                                        if !this
                                                                .expanded_project_details
                                                                .remove(&proj_id_toggle)
                                                            {
                                                                this.expanded_project_details
                                                                    .insert(proj_id_toggle.clone());
                                                            }
                                                                        cx.notify();
                                                                    },
                                                                ),
                                                            ),
                                                    )
                                                    .when(can_stop, |el| {
                                                        el.child(
                                                            Button::new(("proj-stop-btn", idx))
                                                                .xsmall()
                                                                .danger()
                                                                .label("Stop Project")
                                                                .on_click(cx.listener(
                                                                    move |this, _, _, cx| {
                                                                        this.send_backend(
                                                                    BackendCommand::StopProject(
                                                                        proj_id_stop.clone(),
                                                                    ),
                                                                );
                                                                        cx.notify();
                                                                    },
                                                                )),
                                                        )
                                                    })
                                                    .when(can_resume, |el| {
                                                        el.child(
                                                            Button::new(("proj-resume-btn", idx))
                                                                .xsmall()
                                                                .primary()
                                                                .label("Resume Project")
                                                                .on_click(cx.listener(
                                                                    move |this, _, _, cx| {
                                                                        this.send_backend(
                                                                    BackendCommand::ResumeProject(
                                                                        proj_id_resume.clone(),
                                                                    ),
                                                                );
                                                                        cx.notify();
                                                                    },
                                                                )),
                                                        )
                                                    }),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(p.ink_primary)
                                            .child(format!("Next action: {}", proj.next_action)),
                                    );

                                if let Some(ref res) = proj.last_verified_result {
                                    card = card.child(
                                        div()
                                            .text_xs()
                                            .text_color(p.ink_secondary)
                                            .child(format!("Last verified result: {res}")),
                                    );
                                }
                                if !proj.artifact_paths.is_empty() {
                                    card = card.child(
                                        div().text_xs().text_color(p.ink_secondary).child(format!(
                                            "Artifacts: {}",
                                            proj.artifact_paths.join(", ")
                                        )),
                                    );
                                }
                                if is_expanded {
                                    card = card.child(
                                        div()
                                            .mt_1()
                                            .p_2()
                                            .rounded_sm()
                                            .bg(p.surface_elevated)
                                            .border_1()
                                            .border_color(p.border)
                                            .flex()
                                            .flex_col()
                                            .gap_1()
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .child(format!("Goal: {}", proj.goal)),
                                            )
                                            .when_some(proj.evidence_summary.clone(), |el, ev| {
                                                el.child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(p.ink_secondary)
                                                        .child(ev),
                                                )
                                            }),
                                    );
                                }
                                card
                            }),
                    ),
            )
    }

    fn render_todo_tab(&self, p: ClaraPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let tasks = self
            .ui_model
            .as_ref()
            .map(|m| m.tasks_snapshot.clone())
            .unwrap_or_default();
        div()
            .flex_1()
            .w_full()
            .p_5()
            .flex()
            .flex_col()
            .gap_3()
            .overflow_y_scrollbar()
            .child(
                div()
                    .text_lg()
                    .font_weight(gpui::FontWeight::BOLD)
                    .child("TODO / Task List (Shared UTO Store)"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().flex_1().child(Input::new(&self.todo_input)))
                    .child(
                        Button::new("add-task-btn")
                            .label("Add Task")
                            .primary()
                            .on_click(cx.listener(|this, _, window, cx| {
                                let title = this.todo_input.read(cx).value().to_string();
                                if let Some(ref mut model) = this.ui_model {
                                    model.new_task_title = title;
                                    match model.add_user_task() {
                                        Ok(()) => {
                                            this.status_notice = Some(model.status_banner.clone());
                                            this.todo_input
                                                .update(cx, |s, cx| s.set_value("", window, cx));
                                        }
                                        Err(err) => {
                                            this.status_notice =
                                                Some(format!("Add task failed: {err}"));
                                        }
                                    }
                                }
                                cx.notify();
                            })),
                    ),
            )
            .children(tasks.into_iter().map(|t| {
                div()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(p.surface)
                    .border_1()
                    .border_color(p.border)
                    .text_sm()
                    .child(format!("• {t}"))
            }))
    }

    fn render_calendar_tab(&self, p: ClaraPalette, cx: &mut Context<Self>) -> AnyElement {
        let Some(ref model) = self.ui_model else {
            return div()
                .p_5()
                .child("Temporal store unavailable.")
                .into_any_element();
        };
        let mut container = div()
            .flex_1()
            .w_full()
            .p_5()
            .flex()
            .flex_col()
            .gap_3()
            .overflow_y_scrollbar()
            .child(
                div()
                    .text_lg()
                    .font_weight(gpui::FontWeight::BOLD)
                    .child("Calendar — Full Week View (Monday–Sunday)"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().flex_1().child(Input::new(&self.event_input)))
                    .child(
                        Button::new("add-event-btn")
                            .label("Add Event")
                            .primary()
                            .on_click(cx.listener(|this, _, window, cx| {
                                let title = this.event_input.read(cx).value().to_string();
                                if let Some(ref mut model) = this.ui_model {
                                    model.new_event_title = title;
                                    match model.add_user_event() {
                                        Ok(()) => {
                                            this.status_notice = Some(model.status_banner.clone());
                                            this.event_input
                                                .update(cx, |s, cx| s.set_value("", window, cx));
                                        }
                                        Err(err) => {
                                            this.status_notice =
                                                Some(format!("Add event failed: {err}"));
                                        }
                                    }
                                }
                                cx.notify();
                            })),
                    ),
            );

        for day_idx in 0..7usize {
            let day_offset = i64::try_from(day_idx).unwrap_or(0);
            let day_start = model.week_start + ChronoDuration::days(day_offset);
            container = container.child(Self::render_calendar_day(
                day_idx,
                day_start,
                &model.events_snapshot,
                p,
                cx,
            ));
        }
        container.into_any_element()
    }

    fn render_calendar_day(
        day_idx: usize,
        day_start: chrono::DateTime<chrono::Utc>,
        events: &[clara_core::temporal::CalendarEvent],
        p: ClaraPalette,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let day_end = day_start + ChronoDuration::days(1);
        let day_label = day_start.format("%A %Y-%m-%d").to_string();
        let mut day_box = div()
            .p_3()
            .rounded_md()
            .bg(p.surface)
            .border_1()
            .border_color(p.border)
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .text_sm()
                    .font_weight(gpui::FontWeight::BOLD)
                    .child(day_label),
            );

        let mut any = false;
        for (idx, ev) in events.iter().enumerate() {
            if ev.ends_at > day_start && ev.starts_at < day_end {
                any = true;
                let ev_id = ev.meta.id;
                let summary = format!(
                    "[{}] {} ({} .. {})",
                    ev.meta.ownership,
                    ev.title,
                    ev.starts_at.format("%H:%M"),
                    ev.ends_at.format("%H:%M")
                );
                day_box = day_box.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(div().text_xs().child(summary))
                        .child(
                            Button::new(SharedString::from(format!(
                                "delete-event-btn-{day_idx}-{idx}"
                            )))
                            .xsmall()
                            .danger()
                            .label("Delete")
                            .on_click(cx.listener(
                                move |this, _, _, cx| {
                                    if let Some(ref mut model) = this.ui_model {
                                        match model.delete_event(ev_id) {
                                            Ok(()) => {
                                                this.status_notice =
                                                    Some(model.status_banner.clone());
                                            }
                                            Err(err) => {
                                                this.status_notice =
                                                    Some(format!("Delete failed: {err}"));
                                            }
                                        }
                                    }
                                    cx.notify();
                                },
                            )),
                        ),
                );
            }
        }
        if !any {
            day_box = day_box.child(
                div()
                    .text_xs()
                    .text_color(p.ink_secondary)
                    .child("(No events)"),
            );
        }
        day_box
    }

    fn render_routines_tab(&self, p: ClaraPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let routines = self
            .ui_model
            .as_ref()
            .map(|m| m.routines_snapshot.clone())
            .unwrap_or_default();
        div()
            .flex_1()
            .w_full()
            .p_5()
            .flex()
            .flex_col()
            .gap_3()
            .overflow_y_scrollbar()
            .child(
                div()
                    .text_lg()
                    .font_weight(gpui::FontWeight::BOLD)
                    .child("Daily Routines (Shared UTO Store)"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().flex_1().child(Input::new(&self.routine_input)))
                    .child(
                        Button::new("add-routine-btn")
                            .label("Add Routine")
                            .primary()
                            .on_click(cx.listener(|this, _, window, cx| {
                                let title = this.routine_input.read(cx).value().to_string();
                                if let Some(ref mut model) = this.ui_model {
                                    model.new_routine_title = title;
                                    match model.add_user_routine() {
                                        Ok(()) => {
                                            this.status_notice = Some(model.status_banner.clone());
                                            this.routine_input
                                                .update(cx, |s, cx| s.set_value("", window, cx));
                                        }
                                        Err(err) => {
                                            this.status_notice =
                                                Some(format!("Add routine failed: {err}"));
                                        }
                                    }
                                }
                                cx.notify();
                            })),
                    ),
            )
            .children(routines.into_iter().enumerate().map(|(idx, r)| {
                let r_id = r.meta.id;
                let summary = format!(
                    "[{}] {} ({}–{} min, tz={})",
                    r.meta.ownership,
                    r.title,
                    r.min_duration_minutes,
                    r.max_duration_minutes,
                    r.timezone
                );
                div()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(p.surface)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(div().text_sm().child(summary))
                    .child(
                        Button::new(("delete-routine-btn", idx))
                            .xsmall()
                            .danger()
                            .label("Delete")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(ref mut model) = this.ui_model {
                                    match model.delete_routine(r_id) {
                                        Ok(()) => {
                                            this.status_notice = Some(model.status_banner.clone());
                                        }
                                        Err(err) => {
                                            this.status_notice =
                                                Some(format!("Delete failed: {err}"));
                                        }
                                    }
                                }
                                cx.notify();
                            })),
                    )
            }))
    }

    fn render_projects_tab(&self, p: ClaraPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let projects = self
            .ui_model
            .as_ref()
            .map(|m| m.projects_snapshot.clone())
            .unwrap_or_default();
        div()
            .flex_1()
            .w_full()
            .p_5()
            .flex()
            .flex_col()
            .gap_3()
            .overflow_y_scrollbar()
            .child(
                div()
                    .text_lg()
                    .font_weight(gpui::FontWeight::BOLD)
                    .child("Projects (Shared UTO Store)"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().flex_1().child(Input::new(&self.project_title_input)))
                    .child(div().flex_1().child(Input::new(&self.project_goal_input)))
                    .child(
                        Button::new("add-project-btn")
                            .label("Add Project")
                            .primary()
                            .on_click(cx.listener(|this, _, window, cx| {
                                let title = this.project_title_input.read(cx).value().to_string();
                                let goal = this.project_goal_input.read(cx).value().to_string();
                                if let Some(ref mut model) = this.ui_model {
                                    model.new_project_title = title;
                                    model.new_project_goal = goal;
                                    match model.add_user_project() {
                                        Ok(()) => {
                                            this.status_notice = Some(model.status_banner.clone());
                                            this.project_title_input
                                                .update(cx, |s, cx| s.set_value("", window, cx));
                                            this.project_goal_input
                                                .update(cx, |s, cx| s.set_value("", window, cx));
                                        }
                                        Err(err) => {
                                            this.status_notice =
                                                Some(format!("Add project failed: {err}"));
                                        }
                                    }
                                }
                                cx.notify();
                            })),
                    ),
            )
            .children(projects.into_iter().enumerate().map(|(idx, proj)| {
                let p_id = proj.meta.id;
                let summary = format!("[{}] {} — {}", proj.meta.ownership, proj.title, proj.goal);
                div()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(p.surface)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(div().text_sm().child(summary))
                    .child(
                        Button::new(("delete-project-btn", idx))
                            .xsmall()
                            .danger()
                            .label("Delete")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(ref mut model) = this.ui_model {
                                    match model.delete_project(p_id) {
                                        Ok(()) => {
                                            this.status_notice = Some(model.status_banner.clone());
                                        }
                                        Err(err) => {
                                            this.status_notice =
                                                Some(format!("Delete failed: {err}"));
                                        }
                                    }
                                }
                                cx.notify();
                            })),
                    )
            }))
    }

    fn render_memory_tab(&self, p: ClaraPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let hits = self
            .ui_model
            .as_ref()
            .map(|m| m.memory_results.clone())
            .unwrap_or_default();
        div()
            .flex_1()
            .w_full()
            .p_5()
            .flex()
            .flex_col()
            .gap_3()
            .overflow_y_scrollbar()
            .child(
                div()
                    .text_lg()
                    .font_weight(gpui::FontWeight::BOLD)
                    .child("Memory Inspection (SQLite + USearch + petgraph)"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().flex_1().child(Input::new(&self.memory_query_input)))
                    .child(
                        Button::new("search-memory-btn")
                            .label("Search")
                            .primary()
                            .on_click(cx.listener(|this, _, _, cx| {
                                let query = this.memory_query_input.read(cx).value().to_string();
                                if let Some(ref mut model) = this.ui_model {
                                    model.memory_query = query;
                                    if let Err(err) = model.search_memory() {
                                        this.status_notice = Some(format!("Search failed: {err}"));
                                    }
                                }
                                cx.notify();
                            })),
                    ),
            )
            .child(self.render_context_governance_section(p, cx))
            .children(hits.into_iter().map(|hit| {
                div()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(p.surface)
                    .border_1()
                    .border_color(p.border)
                    .text_sm()
                    .child(hit)
            }))
    }

    #[allow(clippy::too_many_lines)]
    fn render_context_governance_section(
        &self,
        p: ClaraPalette,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let gov = &self.context_governance;
        let status_block = if let Some(ref s) = gov.status {
            let last_save = s
                .last_committed_save
                .map_or_else(|| "None".to_string(), |ts| ts.to_rfc3339());
            let trace_line = if let Some(ref tr) = s.last_context_trace {
                format!(
                    "Last Trace: {}/{} tokens (exact={}) | selected {} memories (omitted {}), {} turns (omitted {}), summary={}, fresh={}",
                    tr.prompt_tokens,
                    tr.budget_tokens,
                    tr.exact_token_count,
                    tr.selected_memory_ids.len(),
                    tr.omitted_memory_ids.len(),
                    tr.selected_turn_count,
                    tr.omitted_turn_count,
                    tr.summary_included,
                    tr.fresh_context
                )
            } else {
                "Last Trace: none recorded yet".to_string()
            };
            div()
                .flex()
                .flex_col()
                .gap_1()
                .text_xs()
                .child(format!(
                    "Persistence: {} | Restore: {} | Last Save: {}",
                    s.persistence_health, s.restore_status, last_save
                ))
                .child(format!(
                    "Learning Outbox: {} pending (cursor seq {}) | Protected Records: {}",
                    s.learning_pending, s.learning_cursor_seq, s.protected_count
                ))
                .child(format!(
                    "Storage: {} logical B / {} physical B (ratio {:.2}x)",
                    s.logical_bytes, s.physical_bytes, s.compression_ratio
                ))
                .child(format!(
                    "Retention Policy: enabled={} (v{}) | 24h Quota: used {} B, reserved {} B, remaining {} B / max {} B",
                    s.retention_policy.enabled,
                    s.retention_policy.policy_version,
                    s.quota_status.used_bytes_24h,
                    s.quota_status.reserved_bytes_24h,
                    s.quota_status.remaining_bytes_24h,
                    s.quota_status.max_bytes_24h
                ))
                .child(trace_line)
                .into_any_element()
        } else {
            div()
                .text_xs()
                .text_color(p.ink_secondary)
                .child("Context status not loaded yet — click Refresh Context Status.")
                .into_any_element()
        };

        let affective_line = if let Some(ref aff) = gov.affective_state {
            let label = gov.emotion_label.unwrap_or_else(|| aff.label());
            format!(
                "Affective State: {} | valence={:.2}, arousal={:.2}, warmth={:.2}, curiosity={:.2}, concern={:.2}",
                label.as_str(),
                aff.valence,
                aff.arousal,
                aff.warmth,
                aff.curiosity,
                aff.concern,
            )
        } else {
            "Affective State: not loaded yet".to_string()
        };

        let mut card = div()
            .p_3()
            .rounded_md()
            .bg(p.surface)
            .border_1()
            .border_color(p.border)
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .text_sm()
                    .font_weight(gpui::FontWeight::BOLD)
                    .child("Context & Memory Governance"),
            )
            .child(status_block)
            .child(div().text_xs().child(affective_line))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap_2()
                    .child(
                        Button::new("ctx-refresh-btn")
                            .small()
                            .label("Refresh Context Status")
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Some(ref bridge) = this.backend {
                                    let _ = bridge.send(BackendCommand::RefreshContextStatus);
                                    let _ = bridge.send(BackendCommand::InspectMemorySources {
                                        query: None,
                                        limit: 15,
                                    });
                                }
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("ctx-checkpoint-btn")
                            .small()
                            .label("Create Checkpoint")
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Some(ref bridge) = this.backend {
                                    let _ = bridge.send(BackendCommand::CreateContextCheckpoint);
                                }
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("ctx-preview-sweep-btn")
                            .small()
                            .label("Preview Retention Sweep")
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Some(ref bridge) = this.backend {
                                    let _ = bridge.send(BackendCommand::PreviewRetentionSweep {
                                        reason: "GPUI governance preview".to_string(),
                                        explicit_forget: false,
                                        target_ids: Vec::new(),
                                    });
                                }
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("ctx-revoke-policy-btn")
                            .small()
                            .label("Revoke Retention Policy")
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Some(ref bridge) = this.backend {
                                    let _ = bridge.send(BackendCommand::RevokeRetentionPolicy);
                                }
                                cx.notify();
                            })),
                    ),
            );

        if let Some(ref plan) = gov.preview_plan {
            let plan_for_exec = plan.clone();
            card = card.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .p_2()
                    .rounded_sm()
                    .bg(p.surface_elevated)
                    .border_1()
                    .border_color(p.warn_amber)
                    .text_xs()
                    .child(format!(
                        "Sweep Plan {}: {} item(s), {} B (excluded {})",
                        plan.plan_id,
                        plan.items.len(),
                        plan.total_uncompressed_bytes,
                        plan.excluded_ids.len()
                    ))
                    .child(
                        Button::new("ctx-exec-sweep-btn")
                            .xsmall()
                            .label("Execute Retention Sweep")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(ref bridge) = this.backend {
                                    let _ = bridge.send(BackendCommand::ExecuteRetentionSweep {
                                        plan: plan_for_exec.clone(),
                                        explicit_grant: None,
                                    });
                                }
                                cx.notify();
                            })),
                    ),
            );
        }

        if let Some(ref err) = gov.last_error {
            card = card.child(div().text_xs().text_color(p.error_rose).child(err.clone()));
        } else if let Some(ref notice) = gov.last_notice {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(p.ink_secondary)
                    .child(notice.clone()),
            );
        }

        if !gov.memory_sources.is_empty() {
            card = card.child(
                div()
                    .text_xs()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .child(format!("Memory Sources ({})", gov.memory_sources.len())),
            );
            for rec in gov.memory_sources.iter().take(15) {
                let rec_id = rec.id;
                let next_pinned = !rec.pinned;
                let is_tombstoned = rec.tombstoned_at.is_some();
                let snippet: String = rec.content.chars().take(90).collect();
                let mut row = div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .bg(p.surface_elevated)
                    .text_xs()
                    .child(div().flex_1().child(format!(
                        "[{:?}{}{}] {}",
                        rec.memory_class,
                        if rec.pinned { " | PINNED" } else { "" },
                        if is_tombstoned { " | TOMBSTONED" } else { "" },
                        snippet
                    )))
                    .child(
                        Button::new(SharedString::from(format!("mem-pin-{}", rec_id.0)))
                            .xsmall()
                            .label(if rec.pinned { "Unpin" } else { "Pin" })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(ref bridge) = this.backend {
                                    let _ = bridge.send(BackendCommand::PinMemory {
                                        memory_id: rec_id,
                                        pinned: next_pinned,
                                    });
                                }
                                cx.notify();
                            })),
                    );
                if is_tombstoned {
                    row = row.child(
                        Button::new(SharedString::from(format!("mem-restore-{}", rec_id.0)))
                            .xsmall()
                            .label("Restore")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(ref bridge) = this.backend {
                                    let _ = bridge.send(BackendCommand::RestoreTombstoned {
                                        memory_id: rec_id,
                                    });
                                }
                                cx.notify();
                            })),
                    );
                }
                card = card.child(row);
            }
        }

        card.into_any_element()
    }

    fn render_observatory_tab(&self, p: ClaraPalette) -> AnyElement {
        let Some(ref model) = self.ui_model else {
            return div()
                .p_5()
                .child("Observatory store unavailable.")
                .into_any_element();
        };
        let s = &model.observatory_summary;
        div()
            .flex_1()
            .w_full()
            .p_5()
            .flex()
            .flex_col()
            .gap_2()
            .overflow_y_scrollbar()
            .child(
                div()
                    .text_lg()
                    .font_weight(gpui::FontWeight::BOLD)
                    .child("Emergence Observatory (Append-Only Hash Chain)"),
            )
            .child(
                div()
                    .p_4()
                    .rounded_md()
                    .bg(p.surface)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap_2()
                    .text_sm()
                    .child(format!("Total records: {}", s.total_records))
                    .child(format!("Chain verified: {}", s.chain_verified))
                    .child(format!("Autonomous choices: {}", s.autonomous_choices))
                    .child(format!("Emergent patterns: {}", s.emergent_patterns))
                    .child(format!("User interventions: {}", s.user_interventions))
                    .child(format!(
                        "Idle periods: {} | Failures: {}",
                        s.idle_periods, s.failures
                    ))
                    .child(format!("Total tokens accounted: {}", s.total_tokens_cost)),
            )
            .into_any_element()
    }

    fn render_permissions_tab(&self, p: ClaraPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let sub_nav = div()
            .flex()
            .items_center()
            .gap_2()
            .child({
                let b = Button::new("perm-subtab-resources")
                    .small()
                    .label("Resources & Safety");
                if self.permissions_subtab == PermissionsSubTab::Resources {
                    b.primary()
                } else {
                    b.ghost()
                }
                .on_click(cx.listener(|this, _, _, cx| {
                    this.permissions_subtab = PermissionsSubTab::Resources;
                    cx.notify();
                }))
            })
            .child({
                let b = Button::new("perm-subtab-persona")
                    .small()
                    .label("Persona & System Prompts");
                if self.permissions_subtab == PermissionsSubTab::Persona {
                    b.primary()
                } else {
                    b.ghost()
                }
                .on_click(cx.listener(|this, _, _, cx| {
                    this.permissions_subtab = PermissionsSubTab::Persona;
                    cx.notify();
                }))
            });

        let body = match self.permissions_subtab {
            PermissionsSubTab::Resources => self.render_permissions_resources_tab(p),
            PermissionsSubTab::Persona => self.render_permissions_persona_tab(p, cx),
        };

        div()
            .flex_1()
            .w_full()
            .p_5()
            .flex()
            .flex_col()
            .gap_3()
            .overflow_y_scrollbar()
            .child(sub_nav)
            .child(body)
    }

    fn render_permissions_resources_tab(&self, p: ClaraPalette) -> gpui::Div {
        let fmt_mib = |v: Option<u64>| v.map_or_else(|| "N/A".to_string(), |m| format!("{m} MiB"));
        div()
            .p_4()
            .rounded_md()
            .bg(p.surface)
            .border_1()
            .border_color(p.border)
            .flex()
            .flex_col()
            .gap_2()
            .text_sm()
            .child(
                div()
                    .text_base()
                    .font_weight(gpui::FontWeight::BOLD)
                    .child("Resources & Safety Permissions"),
            )
            .child(format!(
                "Inference Engine: {}",
                self.core_config.inference.engine
            ))
            .child(format!(
                "Allow Paid APIs: {}",
                self.core_config.limits.allow_paid_apis
            ))
            .child(format!(
                "Max RAM Budget: {} MiB",
                self.core_config.limits.max_ram_mib
            ))
            .child(format!(
                "Host RAM — Used: {} | Available: {} | Total: {}",
                fmt_mib(self.resources.ram_used_mib),
                fmt_mib(self.resources.ram_available_mib),
                fmt_mib(self.resources.ram_total_mib)
            ))
            .child(format!(
                "GPU VRAM — Used: {} | Available: {} | Total: {}",
                fmt_mib(self.resources.vram_used_mib),
                fmt_mib(
                    self.resources
                        .vram_total_mib
                        .zip(self.resources.vram_used_mib)
                        .map(|(tot, used)| tot.saturating_sub(used))
                ),
                fmt_mib(self.resources.vram_total_mib)
            ))
            .child(format!("Emergency Stop Active: {}", self.emergency_stopped))
    }

    fn render_permissions_persona_tab(&self, p: ClaraPalette, cx: &mut Context<Self>) -> gpui::Div {
        let inf = &self.core_config.inference;
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .p_4()
                    .rounded_md()
                    .bg(p.surface)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap_1()
                    .text_sm()
                    .child(
                        div()
                            .text_base()
                            .font_weight(gpui::FontWeight::BOLD)
                            .child("Clara Persona Details"),
                    )
                    .child(format!("Executive Name: {}", self.core_config.persona_name))
                    .child(format!(
                        "Main Model: {}",
                        inf.default_model.as_deref().unwrap_or("(none)")
                    ))
                    .child(format!(
                        "Draft Model: {} (spec_enabled={}, depth={})",
                        inf.draft_model.as_deref().unwrap_or("(none)"),
                        inf.spec_enabled,
                        inf.spec_depth
                    )),
            )
            .child(if self.show_preferences {
                div()
                    .p_3()
                    .rounded_md()
                    .bg(p.surface)
                    .border_1()
                    .border_color(p.border)
                    .text_sm()
                    .text_color(p.ink_primary)
                    .child("Persona & System Prompts are currently open in the Preferences drawer.")
                    .into_any_element()
            } else {
                self.render_persona_prefs(p).into_any_element()
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        Button::new("save-persona-btn")
                            .label("Save Persona & Prompts")
                            .primary()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.save_preferences(false, cx);
                            })),
                    )
                    .child(
                        Button::new("reset-persona-defaults-btn")
                            .label("Reset Defaults")
                            .on_click(cx.listener(|this, _, window, cx| {
                                let defaults = ClaraConfig::default();
                                this.prefs_form.persona_name_input.update(cx, |s, cx| {
                                    s.set_value(defaults.persona_name.clone(), window, cx);
                                });
                                this.prefs_form.persona_bio_input.update(cx, |s, cx| {
                                    s.set_value(defaults.persona.bio.clone(), window, cx);
                                });
                                this.prefs_form.chat_prompt_input.update(cx, |s, cx| {
                                    s.set_value(
                                        defaults.persona.chat_system_prompt.clone(),
                                        window,
                                        cx,
                                    );
                                });
                                this.prefs_form.cognitive_prompt_input.update(cx, |s, cx| {
                                    s.set_value(
                                        defaults.persona.cognitive_system_prompt.clone(),
                                        window,
                                        cx,
                                    );
                                });
                                this.status_notice = Some(
                                    "Persona fields reset to defaults (click Save to persist)."
                                        .to_string(),
                                );
                                cx.notify();
                            })),
                    ),
            )
    }

    fn effective_diagnostics_source_root(&self, cx: &Context<Self>) -> Option<PathBuf> {
        let raw = self.diagnostics_source_input.read(cx).value().to_string();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(PathBuf::from(trimmed))
        }
    }

    fn start_diagnostics_run(&mut self, profile: RunProfile, cx: &mut Context<Self>) {
        let source_root = self.effective_diagnostics_source_root(cx);
        self.diagnostics.source_root.clone_from(&source_root);
        let run_id = uuid::Uuid::now_v7().to_string();
        if !self.diagnostics.begin_run(run_id.clone(), profile) {
            self.diagnostics.status_message =
                Some("A diagnostic run is already in progress.".to_string());
            cx.notify();
            return;
        }
        let selected_checks = if profile == RunProfile::Selected {
            self.diagnostics.selected_checks.clone()
        } else {
            Vec::new()
        };
        if !self.send_backend(BackendCommand::StartDiagnostics {
            run_id,
            profile,
            source_root,
            selected_checks,
        }) {
            self.diagnostics.is_running = false;
            self.diagnostics.active_run_id = None;
            self.diagnostics.status_message =
                Some("Backend unavailable; could not start diagnostics.".to_string());
        }
        cx.notify();
    }

    #[allow(clippy::too_many_lines)]
    fn render_maintenance_tab(&self, p: ClaraPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let diag = &self.diagnostics;
        let is_running = diag.is_running;
        let has_selected = !diag.selected_checks.is_empty();
        let has_latest = diag.latest_run.is_some();

        div()
            .flex_1()
            .w_full()
            .p_5()
            .flex()
            .flex_col()
            .gap_4()
            .overflow_y_scrollbar()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .text_lg()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(p.ink_primary)
                            .child("Maintenance & Repair"),
                    )
                    .child(div().text_xs().text_color(p.ink_secondary).child(
                        if diag.source_root.is_some() {
                            "Source checkout detected"
                        } else {
                            "Installed-only mode (no source_root)"
                        },
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(p.ink_primary)
                            .child("Source Root:"),
                    )
                    .child(
                        div()
                            .flex_1()
                            .child(Input::new(&self.diagnostics_source_input)),
                    )
                    .child(
                        Button::new("diag-apply-source-root")
                            .small()
                            .label("Reload Scope")
                            .disabled(is_running)
                            .on_click(cx.listener(|this, _, _, cx| {
                                let root = this.effective_diagnostics_source_root(cx);
                                this.diagnostics.source_root.clone_from(&root);
                                this.send_backend(BackendCommand::LoadDiagnosticsHistory {
                                    source_root: root,
                                });
                                cx.notify();
                            })),
                    ),
            )
            .child(self.render_maintenance_summary_card(p))
            .child(self.render_maintenance_action_bar(p, is_running, has_selected, has_latest, cx))
            .when(is_running || !diag.live_log.is_empty(), |d| {
                d.child(self.render_maintenance_progress_card(p))
            })
            .child(self.render_maintenance_checks_section(p, cx))
            .child(self.render_maintenance_repairs_section(p, cx))
            .child(self.render_maintenance_history_section(p, cx))
    }

    #[allow(clippy::too_many_lines)]
    fn render_maintenance_summary_card(&self, p: ClaraPalette) -> gpui::Div {
        let diag = &self.diagnostics;
        let stale = diag.is_latest_run_stale(None);
        let source_status = diag.source_root.as_ref().map_or_else(
            || "Installed-only (source checks blocked/skipped)".to_string(),
            |sr| format!("Source root: {}", sr.display()),
        );

        let mut card = div()
            .p_4()
            .rounded_md()
            .bg(p.surface)
            .border_1()
            .border_color(p.border)
            .flex()
            .flex_col()
            .gap_2();

        if let Some(ref run) = diag.latest_run {
            let passed = run
                .results
                .iter()
                .filter(|r| r.outcome == CheckOutcome::Pass)
                .count();
            let failed = run
                .results
                .iter()
                .filter(|r| {
                    matches!(
                        r.outcome,
                        CheckOutcome::Fail | CheckOutcome::Error | CheckOutcome::TimedOut
                    )
                })
                .count();
            let warnings = run
                .results
                .iter()
                .filter(|r| r.outcome == CheckOutcome::Warning)
                .count();
            let blocked = run
                .results
                .iter()
                .filter(|r| matches!(r.outcome, CheckOutcome::Blocked | CheckOutcome::NotRun))
                .count();
            let age_secs = (Utc::now() - run.ended_at.unwrap_or(run.started_at))
                .num_seconds()
                .max(0);
            let age_label = if age_secs < 60 {
                format!("{age_secs}s ago")
            } else if age_secs < 3600 {
                format!("{}m ago", age_secs / 60)
            } else {
                format!("{}h ago", age_secs / 3600)
            };
            let agg_color = match run.aggregate {
                RunAggregate::Passed => p.ink_primary,
                RunAggregate::PassedWithWarnings | RunAggregate::Incomplete => p.warn_amber,
                RunAggregate::Failed | RunAggregate::Cancelled => p.error_rose,
            };

            card = card
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(
                            div()
                                .text_sm()
                                .font_weight(gpui::FontWeight::BOLD)
                                .text_color(agg_color)
                                .child(format!("Latest Run: {} ({})", run.aggregate, run.profile)),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(p.ink_secondary)
                                .child(format!("Age: {age_label} | Elapsed: {} ms", run.elapsed_ms)),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(p.ink_primary)
                        .child(format!(
                            "Counts: {passed} passed, {failed} failed, {warnings} warnings, {blocked} blocked / {} planned",
                            run.planned_checks.len()
                        )),
                )
                .child(div().text_xs().text_color(p.ink_secondary).child(source_status))
                .when(stale, |d| {
                    d.child(
                        div()
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .bg(p.surface_elevated)
                            .border_1()
                            .border_color(p.warn_amber)
                            .text_xs()
                            .text_color(p.warn_amber)
                            .child("Stale warning: latest run differs from current source root or was interrupted."),
                    )
                });
        } else {
            card = card
                .child(
                    div()
                        .text_sm()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(p.ink_primary)
                        .child("No diagnostic runs recorded yet."),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(p.ink_secondary)
                        .child(source_status),
                );
        }

        if let Some(ref msg) = diag.status_message {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(p.ink_primary)
                    .child(format!("Status: {msg}")),
            );
        }

        card
    }

    #[allow(clippy::too_many_lines)]
    fn render_maintenance_action_bar(
        &self,
        p: ClaraPalette,
        is_running: bool,
        has_selected: bool,
        has_latest: bool,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        div()
            .p_3()
            .rounded_md()
            .bg(p.surface)
            .border_1()
            .border_color(p.border)
            .flex()
            .flex_wrap()
            .items_center()
            .gap_2()
            .child(
                Button::new("diag-quick-check")
                    .small()
                    .primary()
                    .label("Quick Check")
                    .disabled(is_running)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.start_diagnostics_run(RunProfile::QuickCheck, cx);
                    })),
            )
            .child(
                Button::new("diag-offline-tests")
                    .small()
                    .label("Offline Tests")
                    .disabled(is_running)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.start_diagnostics_run(RunProfile::OfflineTests, cx);
                    })),
            )
            .child(
                Button::new("diag-full-test")
                    .small()
                    .label("Run Full Test")
                    .disabled(is_running)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.start_diagnostics_run(RunProfile::FullTest, cx);
                    })),
            )
            .child(
                Button::new("diag-performance")
                    .small()
                    .label("Performance")
                    .disabled(is_running)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.start_diagnostics_run(RunProfile::Performance, cx);
                    })),
            )
            .child(
                Button::new("diag-run-selected")
                    .small()
                    .label("Run Selected")
                    .disabled(is_running || !has_selected)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.start_diagnostics_run(RunProfile::Selected, cx);
                    })),
            )
            .child(
                Button::new("diag-rerun-failed")
                    .small()
                    .label("Rerun Failed")
                    .disabled(is_running || !has_latest)
                    .on_click(cx.listener(|this, _, _, cx| {
                        let Some(prior_run_id) = this
                            .diagnostics
                            .latest_run
                            .as_ref()
                            .map(|r| r.run_id.clone())
                        else {
                            return;
                        };
                        let source_root = this.effective_diagnostics_source_root(cx);
                        this.diagnostics.source_root.clone_from(&source_root);
                        let run_id = uuid::Uuid::now_v7().to_string();
                        if !this
                            .diagnostics
                            .begin_run(run_id.clone(), RunProfile::RerunFailures)
                        {
                            return;
                        }
                        if !this.send_backend(BackendCommand::RerunFailedDiagnostics {
                            run_id,
                            prior_run_id,
                            source_root,
                        }) {
                            this.diagnostics.is_running = false;
                            this.diagnostics.active_run_id = None;
                            this.diagnostics.status_message = Some(
                                "Backend unavailable; could not rerun failed diagnostics."
                                    .to_string(),
                            );
                        }
                        cx.notify();
                    })),
            )
            .child(
                Button::new("diag-cancel")
                    .small()
                    .danger()
                    .label("Cancel")
                    .disabled(!is_running || self.diagnostics.is_cancelling)
                    .on_click(cx.listener(|this, _, _, cx| {
                        if let Some(ref run_id) = this.diagnostics.active_run_id {
                            this.diagnostics.is_cancelling = true;
                            this.diagnostics.status_message =
                                Some("Cancelling diagnostic run...".to_string());
                            this.send_backend(BackendCommand::CancelDiagnostics {
                                run_id: run_id.clone(),
                            });
                            cx.notify();
                        }
                    })),
            )
            .child(
                Button::new("diag-export-md")
                    .small()
                    .label("Export Markdown")
                    .disabled(!has_latest)
                    .on_click(cx.listener(|this, _, _, cx| {
                        if let Some(ref run) = this.diagnostics.latest_run {
                            this.send_backend(BackendCommand::ExportDiagnosticReport {
                                run_id: run.run_id.clone(),
                                format: ExportFormat::Markdown,
                            });
                            cx.notify();
                        }
                    })),
            )
            .child(
                Button::new("diag-export-json")
                    .small()
                    .label("Export JSON")
                    .disabled(!has_latest)
                    .on_click(cx.listener(|this, _, _, cx| {
                        if let Some(ref run) = this.diagnostics.latest_run {
                            this.send_backend(BackendCommand::ExportDiagnosticReport {
                                run_id: run.run_id.clone(),
                                format: ExportFormat::Json,
                            });
                            cx.notify();
                        }
                    })),
            )
    }

    fn render_maintenance_progress_card(&self, p: ClaraPalette) -> gpui::Div {
        let diag = &self.diagnostics;
        let current = diag.current_check.as_deref().unwrap_or("Preparing...");
        div()
            .p_3()
            .rounded_md()
            .bg(p.surface)
            .border_1()
            .border_color(p.border)
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div().flex().items_center().justify_between().child(
                    div()
                        .text_xs()
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(p.ink_primary)
                        .child(format!(
                            "Progress: {} / {} | Current: {current}",
                            diag.progress_completed, diag.progress_total
                        )),
                ),
            )
            .when(!diag.live_log.is_empty(), |d| {
                d.child(
                    div()
                        .max_h(px(140.0))
                        .p_2()
                        .rounded_sm()
                        .bg(p.surface_elevated)
                        .border_1()
                        .border_color(p.border)
                        .overflow_y_scrollbar()
                        .flex()
                        .flex_col()
                        .gap_0p5()
                        .children(diag.live_log.iter().map(|line| {
                            div()
                                .text_xs()
                                .text_color(p.ink_primary)
                                .child(line.clone())
                        })),
                )
            })
    }

    #[allow(clippy::too_many_lines)]
    fn render_maintenance_checks_section(
        &self,
        p: ClaraPalette,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let diag = &self.diagnostics;
        let results: &[clara_diagnostics::CheckResult] = if diag.is_running {
            &diag.live_results
        } else if let Some(ref run) = diag.latest_run {
            &run.results
        } else {
            &[]
        };

        let mut section = div().flex().flex_col().gap_2().child(
            div()
                .text_sm()
                .font_weight(gpui::FontWeight::BOLD)
                .text_color(p.ink_primary)
                .child(format!(
                    "Checks & Subsystems ({} results, {} selected)",
                    results.len(),
                    diag.selected_checks.len()
                )),
        );

        if results.is_empty() && diag.manifest.is_empty() {
            return section.child(
                div()
                    .text_xs()
                    .text_color(p.ink_secondary)
                    .child("No checks loaded yet."),
            );
        }

        if results.is_empty() {
            for (idx, def) in diag.manifest.iter().enumerate() {
                let check_id = def.id.clone();
                let is_checked = diag.selected_checks.contains(&check_id);
                let toggle_id = check_id.clone();
                section = section.child(
                    div()
                        .px_3()
                        .py_2()
                        .rounded_md()
                        .bg(p.surface)
                        .border_1()
                        .border_color(p.border)
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(
                                    Checkbox::new(("diag-sel-def", idx))
                                        .checked(is_checked)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            if let Some(pos) = this
                                                .diagnostics
                                                .selected_checks
                                                .iter()
                                                .position(|id| id == &toggle_id)
                                            {
                                                this.diagnostics.selected_checks.remove(pos);
                                            } else {
                                                this.diagnostics
                                                    .selected_checks
                                                    .push(toggle_id.clone());
                                            }
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(p.ink_primary)
                                        .child(format!("[{}] {}", def.subsystem, def.id)),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(p.ink_secondary)
                                        .child(def.description.clone()),
                                ),
                        ),
                );
            }
            return section;
        }

        for (idx, res) in results.iter().enumerate() {
            let check_id = res.check_id.clone();
            let is_checked = diag.selected_checks.contains(&check_id);
            let is_expanded = diag.expanded_check_id.as_deref() == Some(check_id.as_str());
            let toggle_sel_id = check_id.clone();
            let toggle_exp_id = check_id.clone();
            let outcome_color = match res.outcome {
                CheckOutcome::Pass => p.ink_primary,
                CheckOutcome::Warning => p.warn_amber,
                CheckOutcome::Fail | CheckOutcome::Error | CheckOutcome::TimedOut => p.error_rose,
                _ => p.ink_secondary,
            };

            let mut card = div()
                .px_3()
                .py_2()
                .rounded_md()
                .bg(p.surface)
                .border_1()
                .border_color(p.border)
                .flex()
                .flex_col()
                .gap_1()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(
                                    Checkbox::new(("diag-sel-res", idx))
                                        .checked(is_checked)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            if let Some(pos) = this
                                                .diagnostics
                                                .selected_checks
                                                .iter()
                                                .position(|id| id == &toggle_sel_id)
                                            {
                                                this.diagnostics.selected_checks.remove(pos);
                                            } else {
                                                this.diagnostics
                                                    .selected_checks
                                                    .push(toggle_sel_id.clone());
                                            }
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(outcome_color)
                                        .child(format!("[{}]", res.outcome)),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(p.ink_primary)
                                        .child(res.check_id.clone()),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(p.ink_secondary)
                                        .child(format!("{} ms", res.duration_ms)),
                                ),
                        )
                        .child(
                            Button::new(("diag-expand", idx))
                                .xsmall()
                                .label(if is_expanded { "Collapse" } else { "Details" })
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if this.diagnostics.expanded_check_id.as_deref()
                                        == Some(toggle_exp_id.as_str())
                                    {
                                        this.diagnostics.expanded_check_id = None;
                                    } else {
                                        this.diagnostics.expanded_check_id =
                                            Some(toggle_exp_id.clone());
                                    }
                                    cx.notify();
                                })),
                        ),
                );

            if is_expanded {
                card = card.child(
                    div()
                        .mt_1()
                        .p_2()
                        .rounded_sm()
                        .bg(p.surface_elevated)
                        .border_1()
                        .border_color(p.border)
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .text_xs()
                                .text_color(p.ink_primary)
                                .child(format!("Observed: {}", res.observed)),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(p.ink_secondary)
                                .child(format!("Expected: {}", res.expected)),
                        )
                        .child(div().text_xs().text_color(p.ink_secondary).child(format!(
                            "Evidence: {:?} | Duration: {} ms",
                            res.evidence_kind, res.duration_ms
                        )))
                        .when_some(res.next_action.clone(), |d, next| {
                            d.child(
                                div()
                                    .text_xs()
                                    .text_color(p.warn_amber)
                                    .child(format!("Next action: {next}")),
                            )
                        })
                        .when(!res.redacted_output.is_empty(), |d| {
                            d.child(
                                div()
                                    .text_xs()
                                    .text_color(p.ink_primary)
                                    .child(format!("Output: {}", res.redacted_output)),
                            )
                        }),
                );
            }
            section = section.child(card);
        }

        section
    }

    #[allow(clippy::too_many_lines)]
    fn render_maintenance_repairs_section(
        &self,
        p: ClaraPalette,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let diag = &self.diagnostics;
        let has_source = diag.source_root.is_some();

        let mut section = div().flex().flex_col().gap_2().child(
            div()
                .text_sm()
                .font_weight(gpui::FontWeight::BOLD)
                .text_color(p.ink_primary)
                .child("Maintenance & Repair Actions"),
        );

        for (idx, desc) in diag.available_actions.iter().enumerate() {
            let applicable = !desc.requires_source || has_source;
            let action = desc.action;
            section = section.child(
                div()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(p.surface)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .flex_col()
                            .gap_0p5()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(p.ink_primary)
                                            .child(desc.name.clone()),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(if applicable {
                                                p.ink_primary
                                            } else {
                                                p.warn_amber
                                            })
                                            .child(if applicable {
                                                "Applicable"
                                            } else {
                                                "Requires source_root"
                                            }),
                                    )
                                    .child(div().text_xs().text_color(p.ink_secondary).child(
                                        if desc.mutates_state {
                                            "Mutates state"
                                        } else {
                                            "Read-only"
                                        },
                                    )),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(p.ink_secondary)
                                    .child(desc.description.clone()),
                            ),
                    )
                    .child(
                        Button::new(("repair-preview", idx))
                            .small()
                            .label("Preview")
                            .disabled(!applicable)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let source_root = this.effective_diagnostics_source_root(cx);
                                this.send_backend(BackendCommand::PreviewRepair {
                                    action,
                                    finding_id: None,
                                    source_root,
                                    target_arg: None,
                                });
                                cx.notify();
                            })),
                    ),
            );
        }

        if let Some(ref plan) = diag.pending_plan {
            let plan_id = plan.plan_id.clone();
            let backup_text = plan.preserved_backup_path.as_ref().map_or_else(
                || "Created on apply".to_string(),
                |b| b.display().to_string(),
            );
            section = section.child(
                div()
                    .p_3()
                    .rounded_md()
                    .bg(p.surface_elevated)
                    .border_1()
                    .border_color(p.warn_amber)
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(p.ink_primary)
                            .child(format!("Repair Plan Preview: {}", plan.proposed_summary)),
                    )
                    .child(div().text_xs().text_color(p.ink_secondary).child(format!(
                        "Target: {} | Backup: {}",
                        plan.target_path.display(),
                        backup_text
                    )))
                    .children(plan.effects.iter().map(|eff| {
                        div()
                            .text_xs()
                            .text_color(p.ink_primary)
                            .child(format!("• {eff}"))
                    }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                Button::new("repair-apply-btn")
                                    .small()
                                    .primary()
                                    .label("Apply Repair")
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let source_root =
                                            this.effective_diagnostics_source_root(cx);
                                        this.send_backend(BackendCommand::ApplyRepair {
                                            plan_id: plan_id.clone(),
                                            source_root,
                                        });
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("repair-dismiss-btn")
                                    .small()
                                    .ghost()
                                    .label("Dismiss")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.diagnostics.pending_plan = None;
                                        cx.notify();
                                    })),
                            ),
                    ),
            );
        }

        if !diag.repair_history.is_empty() {
            section = section
                .child(
                    div()
                        .text_xs()
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(p.ink_primary)
                        .child("Recent Repair History"),
                )
                .children(diag.repair_history.iter().take(10).map(|outcome| {
                    let status_color = match outcome.status {
                        RepairPlanStatus::Repaired | RepairPlanStatus::Applied => p.ink_primary,
                        RepairPlanStatus::Failed
                        | RepairPlanStatus::RolledBack
                        | RepairPlanStatus::ConflictDetected => p.error_rose,
                        RepairPlanStatus::Planned => p.ink_secondary,
                    };
                    div()
                        .px_3()
                        .py_1()
                        .rounded_sm()
                        .bg(p.surface)
                        .border_1()
                        .border_color(p.border)
                        .text_xs()
                        .text_color(status_color)
                        .child(format!(
                            "[{:?}] {}: {}",
                            outcome.status,
                            outcome.plan.action.as_str(),
                            outcome.message
                        ))
                }));
        }

        section
    }

    fn render_maintenance_history_section(
        &self,
        p: ClaraPalette,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let diag = &self.diagnostics;
        let mut section = div().flex().flex_col().gap_2().child(
            div()
                .text_sm()
                .font_weight(gpui::FontWeight::BOLD)
                .text_color(p.ink_primary)
                .child(format!(
                    "Past Diagnostic Runs ({})",
                    diag.history_runs.len()
                )),
        );

        if diag.history_runs.is_empty() {
            return section.child(
                div()
                    .text_xs()
                    .text_color(p.ink_secondary)
                    .child("No past runs found in DiagnosticsStore."),
            );
        }

        for (idx, run) in diag.history_runs.iter().take(20).enumerate() {
            let passed = run
                .results
                .iter()
                .filter(|r| r.outcome == CheckOutcome::Pass)
                .count();
            let run_clone = run.clone();
            section = section.child(
                div()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(p.surface)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(div().text_xs().text_color(p.ink_primary).child(format!(
                        "{} | {} | {} | {passed}/{} passed | {} ms",
                        run.started_at.format("%Y-%m-%d %H:%M UTC"),
                        run.profile,
                        run.aggregate,
                        run.planned_checks.len(),
                        run.elapsed_ms
                    )))
                    .child(
                        Button::new(("diag-view-run", idx))
                            .xsmall()
                            .label("Inspect")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.diagnostics.latest_run = Some(run_clone.clone());
                                this.diagnostics.expanded_check_id = None;
                                cx.notify();
                            })),
                    ),
            );
        }

        section
    }

    fn render_composer(
        &self,
        is_generating: bool,
        p: ClaraPalette,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        div()
            .w_full()
            .px_4()
            .pb_4()
            .pt_3()
            .bg(p.surface)
            .border_t_1()
            .border_color(p.border)
            .child(
                div()
                    .w_full()
                    .p_3()
                    .bg(p.canvas)
                    .border_1()
                    .border_color(p.border)
                    .rounded_lg()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div().w_full().child(
                            Textarea::new(&self.composer_state)
                                .h(px(88.0))
                                .aria_label("Message Clara Pennington"),
                        ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_3()
                                    .child(
                                        Select::new(&self.reasoning_select)
                                            .small()
                                            .title_prefix("Reasoning: ")
                                            .accessibility_label("Reasoning effort")
                                            .w(px(172.0))
                                            .menu_width(px(140.0)),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(p.ink_secondary)
                                            .child("Enter sends · Shift+Enter inserts newline"),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_2()
                                    .when(!self.pinned_to_bottom, |el| {
                                        el.child(
                                            Button::new("jump-latest-btn")
                                                .label("Jump to Latest")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.pinned_to_bottom = true;
                                                    this.transcript_scroll.scroll_to_bottom();
                                                    cx.notify();
                                                })),
                                        )
                                    })
                                    .child(
                                        Button::new("stop-response-btn")
                                            .label(
                                                if matches!(
                                                    self.connection,
                                                    ConnectionState::Cancelling
                                                ) {
                                                    "Cancelling…"
                                                } else {
                                                    "Stop Response"
                                                },
                                            )
                                            .danger()
                                            .disabled(!is_generating)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.stop_response(cx);
                                            })),
                                    )
                                    .child(
                                        Button::new("send-btn")
                                            .label("Send")
                                            .primary()
                                            .disabled(is_generating || self.emergency_stopped)
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.submit_chat(window, cx);
                                            })),
                                    ),
                            ),
                    ),
            )
    }
}

impl Render for ClaraGpuiApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = ClaraPalette::parchment();
        self.update_pin_state();
        self.schedule_first_paint_if_pending(window, cx);

        // Restore draft into composer if a pre-stream failure returned it.
        if let Some(restored) = self.conversation.pending_restored_draft.take() {
            if self.composer_state.read(cx).value().trim().is_empty() {
                self.composer_state
                    .update(cx, |s, cx| s.set_value(restored, window, cx));
            }
        }

        let is_generating = self.conversation.active_request_id.is_some();
        let transcript_col = self.render_transcript_column(p, cx);
        let header = self.render_header(is_generating, p, cx);
        let tab_bar = self.render_tab_bar(p, cx);
        let composer = self.render_composer(is_generating, p, cx);

        let banner: Option<SharedString> = self
            .config_diagnostic
            .as_ref()
            .or(self.status_notice.as_ref())
            .map(|s| SharedString::from(s.clone()));

        let mut main_col = div()
            .flex_1()
            .h_full()
            .min_w(px(360.0))
            .bg(p.canvas)
            .flex()
            .flex_col()
            .when_some(banner, |el, msg| {
                el.child(
                    div()
                        .w_full()
                        .px_4()
                        .py_2()
                        .bg(p.surface_elevated)
                        .border_b_1()
                        .border_color(p.warn_amber)
                        .text_xs()
                        .text_color(p.ink_primary)
                        .child(msg),
                )
            });

        main_col = match self.active_tab {
            DesktopTab::Chat => main_col
                .child(
                    div()
                        .id("transcript-scroller")
                        .flex_1()
                        .w_full()
                        .overflow_y_scroll()
                        .track_scroll(&self.transcript_scroll)
                        .child(transcript_col),
                )
                .child(composer),
            DesktopTab::Library => main_col.child(self.render_library_tab(p, cx)),
            DesktopTab::Autonomy => main_col.child(self.render_autonomy_tab(p, cx)),
            DesktopTab::Todo => main_col.child(self.render_todo_tab(p, cx)),
            DesktopTab::Calendar => main_col.child(self.render_calendar_tab(p, cx)),
            DesktopTab::DailyRoutine => main_col.child(self.render_routines_tab(p, cx)),
            DesktopTab::Projects => main_col.child(self.render_projects_tab(p, cx)),
            DesktopTab::Memory => main_col.child(self.render_memory_tab(p, cx)),
            DesktopTab::Observatory => main_col.child(self.render_observatory_tab(p)),
            DesktopTab::Permissions => main_col.child(self.render_permissions_tab(p, cx)),
            DesktopTab::Maintenance => main_col.child(self.render_maintenance_tab(p, cx)),
        };

        div()
            .size_full()
            .track_focus(&self.focus_handle)
            .bg(cx.theme().background)
            .text_color(cx.theme().foreground)
            .flex()
            .flex_col()
            .child(header)
            .child(tab_bar)
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .min_h(px(0.0))
                    .flex()
                    .flex_row()
                    .child(self.render_sidebar(p, cx))
                    .child(main_col)
                    .when(self.show_preferences, |el| {
                        el.child(self.render_preferences_panel(p, cx))
                    }),
            )
    }
}

fn is_connection_failure(error: &str) -> bool {
    const NEEDLES: [&str; 9] = [
        "connect",
        "timeout",
        "timed out",
        "unreachable",
        "refused",
        "broken pipe",
        "reset by peer",
        "transport",
        "http",
    ];
    let bytes = error.as_bytes();
    NEEDLES.iter().any(|needle| {
        let needle_bytes = needle.as_bytes();
        bytes
            .windows(needle_bytes.len())
            .any(|window| window.eq_ignore_ascii_case(needle_bytes))
    })
}
