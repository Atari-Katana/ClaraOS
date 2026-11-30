//! Entrypoint for the `clara-ui` native Rust desktop application (Iced).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, OnceLock};
use std::time::Duration as StdDuration;

use chrono::{Duration, Utc};
use clara_core::temporal::{Actor, RecordId};
use clara_core::ClaraPaths;
use clara_inference::{
    ChatMessage, GenerateRequest, InferenceScheduler, LlamaCppBackend, LlamaCppConfig,
};
use clara_memory::{AccessClass, MemoryClass, NewMemory, VerificationStatus};
use clara_ui::{ClaraUiModel, PermissionsSubTab, ResourceTelemetry, UiTab};
use iced::widget::{
    button, column, container, horizontal_space, row, scrollable, text, text_input,
};
use iced::{Background, Border, Color, Element, Font, Length, Task, Theme};
use tokio::sync::watch;

/// 1894–1895 Gilded Age editorial serif (Century / URW C059) for body & UI copy.
const GILDED_SERIF_FONT: Font = Font::with_name("C059");
/// Victorian display titling font (Girassol) for headings and masthead titles.
const VICTORIAN_TITLE_FONT: Font = Font::with_name("Girassol");

/// Light sand parchment background (`#F2EAD9`).
const LIGHT_SAND: Color = Color::from_rgb(0.949, 0.918, 0.851);
/// Iron gall black ink (`#1C1714`).
const IRON_GALL_INK: Color = Color::from_rgb(0.110, 0.090, 0.078);

fn sand_and_iron_gall_theme() -> Theme {
    Theme::custom(
        "Gilded Sand".to_string(),
        iced::theme::Palette {
            background: LIGHT_SAND,
            text: IRON_GALL_INK,
            primary: Color::from_rgb(0.24, 0.19, 0.14),
            success: Color::from_rgb(0.22, 0.42, 0.25),
            danger: Color::from_rgb(0.62, 0.16, 0.14),
        },
    )
}

fn victorian_title<'a>(
    label: impl iced::widget::text::IntoFragment<'a>,
    size: f32,
) -> iced::widget::Text<'a> {
    text(label).font(VICTORIAN_TITLE_FONT).size(size)
}

#[derive(Debug, Clone)]
enum Message {
    SelectTab(UiTab),
    ChatInputChanged(String),
    SendChat,
    ChatReplyReceived {
        user_msg: String,
        res: std::result::Result<String, String>,
    },
    TaskTitleChanged(String),
    AddTask,
    EventTitleChanged(String),
    AddEvent,
    DeleteEvent(RecordId),
    RoutineTitleChanged(String),
    AddRoutine,
    DeleteRoutine(RecordId),
    ProjectTitleChanged(String),
    ProjectGoalChanged(String),
    AddProject,
    DeleteProject(RecordId),
    MemoryQueryChanged(String),
    SearchMemory,
    ToggleEmergencyStop,
    Refresh,
    ResourcesLoaded(ResourceTelemetry),
    SelectPermissionsSubTab(PermissionsSubTab),
    PersonaNameChanged(String),
    PersonaBioChanged(String),
    ChatPromptChanged(String),
    CognitivePromptChanged(String),
    SavePersona,
    ResetPersonaDefaults,
}

struct ClaraApp {
    model: ClaraUiModel,
    backend: Arc<LlamaCppBackend>,
    scheduler: Arc<InferenceScheduler>,
    _scheduler_shutdown: watch::Sender<bool>,
    thinking: bool,
}

impl ClaraApp {
    fn try_new() -> std::result::Result<(Self, Task<Message>), String> {
        let paths =
            ClaraPaths::resolve().map_err(|e| format!("failed to resolve ClaraPaths: {e}"))?;
        let model =
            ClaraUiModel::open(&paths).map_err(|e| format!("failed to open ClaraUiModel: {e}"))?;
        let backend = Arc::new(resolve_llamacpp_backend(&paths, &model));
        let scheduler = Arc::new(InferenceScheduler::new(
            Arc::clone(&backend),
            model.config.inference.max_queued_requests.max(8),
        ));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        if let Some(rt) = tokio_rt() {
            let worker_sched = Arc::clone(&scheduler);
            rt.spawn(async move {
                worker_sched.run_worker(shutdown_rx).await;
            });
        }
        Ok((
            Self {
                model,
                backend,
                scheduler,
                _scheduler_shutdown: shutdown_tx,
                thinking: false,
            },
            Task::none(),
        ))
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::SelectTab(tab) => self.model.active_tab = tab,
            Message::ChatInputChanged(s) => self.model.chat_input = s,
            Message::SendChat => return self.handle_send_chat(),
            Message::ChatReplyReceived { user_msg, res } => {
                self.handle_chat_reply(&user_msg, res);
            }
            Message::TaskTitleChanged(s) => self.model.new_task_title = s,
            Message::AddTask => {
                if let Err(err) = self.model.add_user_task() {
                    self.model.status_banner = format!("Task error: {err}");
                }
            }
            Message::EventTitleChanged(s) => self.model.new_event_title = s,
            Message::AddEvent => {
                if let Err(err) = self.model.add_user_event() {
                    self.model.status_banner = format!("Event error: {err}");
                }
            }
            Message::DeleteEvent(id) => {
                if let Err(err) = self.model.delete_event(id) {
                    self.model.status_banner = format!("Delete event error: {err}");
                }
            }
            Message::RoutineTitleChanged(s) => self.model.new_routine_title = s,
            Message::AddRoutine => {
                if let Err(err) = self.model.add_user_routine() {
                    self.model.status_banner = format!("Routine error: {err}");
                }
            }
            Message::DeleteRoutine(id) => {
                if let Err(err) = self.model.delete_routine(id) {
                    self.model.status_banner = format!("Delete routine error: {err}");
                }
            }
            Message::ProjectTitleChanged(s) => self.model.new_project_title = s,
            Message::ProjectGoalChanged(s) => self.model.new_project_goal = s,
            Message::AddProject => {
                if let Err(err) = self.model.add_user_project() {
                    self.model.status_banner = format!("Project error: {err}");
                }
            }
            Message::DeleteProject(id) => {
                if let Err(err) = self.model.delete_project(id) {
                    self.model.status_banner = format!("Delete project error: {err}");
                }
            }
            Message::MemoryQueryChanged(s) => self.model.memory_query = s,
            Message::SearchMemory => {
                if let Err(err) = self.model.search_memory() {
                    self.model.status_banner = format!("Memory error: {err}");
                }
            }
            Message::ToggleEmergencyStop => {
                if let Err(err) = self.model.toggle_emergency_stop() {
                    self.model.status_banner = format!("Stop error: {err}");
                }
            }
            Message::Refresh => {
                if let Err(err) = self.model.refresh_stores_only() {
                    self.model.status_banner = format!("Refresh error: {err}");
                }
                return Task::perform(sample_resources_async(), Message::ResourcesLoaded);
            }
            Message::ResourcesLoaded(resources) => {
                self.model.resources = resources;
            }
            Message::SelectPermissionsSubTab(sub) => self.model.permissions_subtab = sub,
            Message::PersonaNameChanged(s) => self.model.persona_name_input = s,
            Message::PersonaBioChanged(s) => self.model.persona_bio_input = s,
            Message::ChatPromptChanged(s) => self.model.chat_prompt_input = s,
            Message::CognitivePromptChanged(s) => self.model.cognitive_prompt_input = s,
            Message::SavePersona => {
                if let Err(err) = self.model.save_persona() {
                    self.model.status_banner = format!("Persona save error: {err}");
                }
            }
            Message::ResetPersonaDefaults => self.model.reset_persona_defaults(),
        }
        Task::none()
    }

    fn handle_send_chat(&mut self) -> Task<Message> {
        if self.thinking {
            return Task::none();
        }
        let msg = self.model.chat_input.trim().to_string();
        if msg.is_empty() {
            return Task::none();
        }
        self.model.push_chat_entry("User", msg.clone());
        self.model.chat_input.clear();

        if self.model.emergency_stopped {
            self.model.push_chat_entry(
                self.model.config.persona_name.clone(),
                "System is in EMERGENCY STOP (Suspended). Clear emergency stop to resume.",
            );
            return Task::none();
        }

        let mem_hits = self
            .model
            .memory_engine
            .search_semantic(&msg, 4, AccessClass::PrivateUser, false, Some(Utc::now()))
            .unwrap_or_default();
        let mut sys_prompt = self
            .model
            .config
            .persona
            .assemble_chat_system_prompt(&self.model.config.persona_name);
        if !mem_hits.is_empty() {
            sys_prompt.push_str("\nRelevant memories:\n");
            for h in mem_hits {
                sys_prompt.push_str("- ");
                sys_prompt.push_str(&h.record.content);
                sys_prompt.push('\n');
            }
        }

        self.thinking = true;
        self.model.status_banner = "Thinking via Dreadnought...".to_string();
        let scheduler = Arc::clone(&self.scheduler);
        let backend = Arc::clone(&self.backend);
        let model_name = self
            .model
            .config
            .inference
            .default_model
            .clone()
            .unwrap_or_else(|| "default".to_string());

        let user_msg = msg.clone();
        Task::perform(
            async move {
                let res = query_dreadnought(scheduler, backend, model_name, sys_prompt, msg).await;
                (user_msg, res)
            },
            |(user_msg, res)| Message::ChatReplyReceived { user_msg, res },
        )
    }

    fn handle_chat_reply(&mut self, user_msg: &str, res: std::result::Result<String, String>) {
        self.thinking = false;
        match res {
            Ok(reply) => {
                let now = Utc::now();
                let _ = self.model.memory_engine.write_record(NewMemory {
                    memory_class: MemoryClass::Episodic,
                    content: format!("User: {user_msg}"),
                    subject_key: None,
                    actor: Actor::User,
                    source_provenance: "clara_ui_chat".into(),
                    untrusted_source: false,
                    observed_at: now,
                    valid_from: Some(now),
                    valid_until: None,
                    confidence: 1.0,
                    verification_status: VerificationStatus::Verified,
                    access_class: AccessClass::Internal,
                    project_id: None,
                    event_id: None,
                    idempotency_key: None,
                });
                let _ = self.model.memory_engine.write_record(NewMemory {
                    memory_class: MemoryClass::Episodic,
                    content: format!("Clara: {reply}"),
                    subject_key: None,
                    actor: Actor::Clara,
                    source_provenance: "clara_ui_chat".into(),
                    untrusted_source: false,
                    observed_at: now,
                    valid_from: Some(now),
                    valid_until: None,
                    confidence: 1.0,
                    verification_status: VerificationStatus::Verified,
                    access_class: AccessClass::Internal,
                    project_id: None,
                    event_id: None,
                    idempotency_key: None,
                });
                self.model
                    .push_chat_entry(self.model.config.persona_name.clone(), reply);
                self.model.status_banner = "Synchronized".to_string();
            }
            Err(err) => {
                self.model.push_chat_entry(
                    self.model.config.persona_name.clone(),
                    format!("[Inference error] {err}"),
                );
                self.model.status_banner = "Inference unavailable".to_string();
            }
        }
    }

    fn view(&self) -> Element<'_, Message> {
        let stop_label = if self.model.emergency_stopped {
            "RESUME FROM EMERGENCY STOP"
        } else {
            "EMERGENCY STOP"
        };

        // Single-persona portrait header + live state + Emergency Stop
        let header = row![
            container(victorian_title("CP", 24.0)).padding(10),
            column![
                victorian_title(&self.model.config.persona_name, 24.0),
                text(format!(
                    "State: {} | Engine: {} | {}",
                    self.model.lifecycle_state,
                    self.model.config.inference.engine,
                    self.model.status_banner
                ))
                .size(13),
            ]
            .spacing(2)
            .width(Length::Fill),
            button(text("Refresh")).on_press(Message::Refresh),
            button(text(stop_label)).on_press(Message::ToggleEmergencyStop),
        ]
        .spacing(12)
        .padding(12);

        let mut nav = row![].spacing(6).padding([0, 12]);
        for tab in UiTab::ALL {
            nav = nav.push(button(text(tab.label())).on_press(Message::SelectTab(tab)));
        }

        let body: Element<'_, Message> = match self.model.active_tab {
            UiTab::Chat => self.view_chat(),
            UiTab::Todo => self.view_todo(),
            UiTab::Calendar => self.view_calendar(),
            UiTab::DailyRoutine => self.view_routines(),
            UiTab::Projects => self.view_projects(),
            UiTab::Memory => self.view_memory(),
            UiTab::Observatory => self.view_observatory(),
            UiTab::Permissions => self.view_permissions(),
        };

        column![
            header,
            nav,
            container(body).padding(16).height(Length::Fill)
        ]
        .spacing(8)
        .into()
    }

    fn view_chat(&self) -> Element<'_, Message> {
        let mut msgs = column![].spacing(10).width(Length::Fill);
        for (speaker, body) in &self.model.chat_log {
            let is_user = speaker == "User";
            let bubble = container(column![text(speaker).size(12), text(body).size(15)].spacing(4))
                .padding([10, 18])
                .max_width(720)
                .style(move |_theme: &Theme| {
                    let (bg, border_color) = if is_user {
                        (
                            Color::from_rgb(0.898, 0.847, 0.745),
                            Color::from_rgb(0.55, 0.47, 0.36),
                        )
                    } else {
                        (
                            Color::from_rgb(0.980, 0.961, 0.914),
                            Color::from_rgb(0.71, 0.63, 0.51),
                        )
                    };
                    container::Style {
                        background: Some(Background::Color(bg)),
                        text_color: Some(IRON_GALL_INK),
                        border: Border {
                            color: border_color,
                            width: 1.2,
                            radius: 20.0.into(),
                        },
                        ..Default::default()
                    }
                });

            let line = if is_user {
                row![
                    horizontal_space().width(Length::FillPortion(1)),
                    container(bubble).width(Length::FillPortion(1)),
                ]
                .width(Length::Fill)
            } else {
                row![bubble, horizontal_space()].width(Length::Fill)
            };
            msgs = msgs.push(line);
        }
        column![
            scrollable(msgs).width(Length::Fill).height(Length::Fill),
            row![
                text_input("Message Clara Pennington...", &self.model.chat_input)
                    .on_input(Message::ChatInputChanged)
                    .on_submit(Message::SendChat)
                    .width(Length::Fill),
                button(text("Send")).on_press(Message::SendChat),
            ]
            .spacing(8)
        ]
        .spacing(10)
        .into()
    }

    fn view_todo(&self) -> Element<'_, Message> {
        let mut list = column![].spacing(4);
        for t in &self.model.tasks_snapshot {
            list = list.push(text(format!("- {t}")).size(14));
        }
        column![
            victorian_title("TODO / Task List (Shared UTO Store)", 22.0),
            row![
                text_input("New task title...", &self.model.new_task_title)
                    .on_input(Message::TaskTitleChanged)
                    .on_submit(Message::AddTask)
                    .width(Length::Fill),
                button(text("Add Task")).on_press(Message::AddTask),
            ]
            .spacing(8),
            scrollable(list).height(Length::Fill),
        ]
        .spacing(10)
        .into()
    }

    fn view_calendar(&self) -> Element<'_, Message> {
        let mut week_col = column![].spacing(10);
        for day_offset in 0..7i64 {
            let day_start = self.model.week_start + Duration::days(day_offset);
            let day_end = day_start + Duration::days(1);
            let day_label = day_start.format("%A %Y-%m-%d").to_string();
            let mut day_box = column![text(day_label).size(15)].spacing(4);

            let mut any = false;
            for ev in &self.model.events_snapshot {
                if ev.ends_at > day_start && ev.starts_at < day_end {
                    any = true;
                    let ev_id = ev.meta.id;
                    day_box = day_box.push(
                        row![
                            text(format!(
                                "  [{}] {} ({} .. {})",
                                ev.meta.ownership,
                                ev.title,
                                ev.starts_at.format("%H:%M"),
                                ev.ends_at.format("%H:%M")
                            ))
                            .size(13)
                            .width(Length::Fill),
                            button(text("Delete")).on_press(Message::DeleteEvent(ev_id)),
                        ]
                        .spacing(8),
                    );
                }
            }
            if !any {
                day_box = day_box.push(text("  (No events)").size(12));
            }
            week_col = week_col.push(day_box);
        }

        column![
            victorian_title("Calendar — Full Week View (Monday–Sunday)", 22.0),
            row![
                text_input("New calendar event title...", &self.model.new_event_title)
                    .on_input(Message::EventTitleChanged)
                    .on_submit(Message::AddEvent)
                    .width(Length::Fill),
                button(text("Add Event")).on_press(Message::AddEvent),
            ]
            .spacing(8),
            scrollable(week_col).height(Length::Fill),
        ]
        .spacing(10)
        .into()
    }

    fn view_routines(&self) -> Element<'_, Message> {
        let mut list = column![].spacing(6);
        for r in &self.model.routines_snapshot {
            let r_id = r.meta.id;
            list = list.push(
                row![
                    text(format!(
                        "[{}] {} ({}–{} min, tz={})",
                        r.meta.ownership,
                        r.title,
                        r.min_duration_minutes,
                        r.max_duration_minutes,
                        r.timezone
                    ))
                    .size(14)
                    .width(Length::Fill),
                    button(text("Delete")).on_press(Message::DeleteRoutine(r_id)),
                ]
                .spacing(8),
            );
        }
        column![
            victorian_title("Daily Routines (Shared UTO Store)", 22.0),
            row![
                text_input("New daily routine title...", &self.model.new_routine_title)
                    .on_input(Message::RoutineTitleChanged)
                    .on_submit(Message::AddRoutine)
                    .width(Length::Fill),
                button(text("Add Routine")).on_press(Message::AddRoutine),
            ]
            .spacing(8),
            scrollable(list).height(Length::Fill),
        ]
        .spacing(10)
        .into()
    }

    fn view_projects(&self) -> Element<'_, Message> {
        let mut list = column![].spacing(6);
        for p in &self.model.projects_snapshot {
            let p_id = p.meta.id;
            list = list.push(
                row![
                    text(format!("[{}] {} — {}", p.meta.ownership, p.title, p.goal))
                        .size(14)
                        .width(Length::Fill),
                    button(text("Delete")).on_press(Message::DeleteProject(p_id)),
                ]
                .spacing(8),
            );
        }
        column![
            victorian_title("Projects (Shared UTO Store)", 22.0),
            row![
                text_input("New project title...", &self.model.new_project_title)
                    .on_input(Message::ProjectTitleChanged)
                    .width(Length::Fill),
                text_input("Goal...", &self.model.new_project_goal)
                    .on_input(Message::ProjectGoalChanged)
                    .on_submit(Message::AddProject)
                    .width(Length::Fill),
                button(text("Add Project")).on_press(Message::AddProject),
            ]
            .spacing(8),
            scrollable(list).height(Length::Fill),
        ]
        .spacing(10)
        .into()
    }

    fn view_memory(&self) -> Element<'_, Message> {
        let mut list = column![].spacing(6);
        for hit in &self.model.memory_results {
            list = list.push(text(hit).size(14));
        }
        column![
            victorian_title("Memory Inspection (SQLite + USearch + petgraph)", 22.0),
            row![
                text_input("Search semantic memory...", &self.model.memory_query)
                    .on_input(Message::MemoryQueryChanged)
                    .on_submit(Message::SearchMemory)
                    .width(Length::Fill),
                button(text("Search")).on_press(Message::SearchMemory),
            ]
            .spacing(8),
            scrollable(list).height(Length::Fill),
        ]
        .spacing(10)
        .into()
    }

    fn view_observatory(&self) -> Element<'_, Message> {
        let s = &self.model.observatory_summary;
        column![
            victorian_title("Emergence Observatory (Append-Only Hash Chain)", 22.0),
            text(format!("Total records: {}", s.total_records)),
            text(format!("Chain verified: {}", s.chain_verified)),
            text(format!("Autonomous choices: {}", s.autonomous_choices)),
            text(format!("Emergent patterns: {}", s.emergent_patterns)),
            text(format!("User interventions: {}", s.user_interventions)),
            text(format!(
                "Idle periods: {} | Failures: {}",
                s.idle_periods, s.failures
            )),
            text(format!("Total tokens accounted: {}", s.total_tokens_cost)),
        ]
        .spacing(6)
        .into()
    }

    fn view_permissions(&self) -> Element<'_, Message> {
        let sub_nav = row![
            button(text("Resources & Safety")).on_press(Message::SelectPermissionsSubTab(
                PermissionsSubTab::Resources
            )),
            button(text("Persona & System Prompts"))
                .on_press(Message::SelectPermissionsSubTab(PermissionsSubTab::Persona)),
        ]
        .spacing(8);

        let content: Element<'_, Message> = match self.model.permissions_subtab {
            PermissionsSubTab::Resources => self.view_permissions_resources(),
            PermissionsSubTab::Persona => self.view_persona_page(),
        };

        column![sub_nav, content].spacing(12).into()
    }

    fn view_permissions_resources(&self) -> Element<'_, Message> {
        let r = &self.model.resources;
        let fmt_mib = |v: Option<u64>| v.map_or_else(|| "N/A".to_string(), |m| format!("{m} MiB"));

        column![
            victorian_title("Resources & Safety Permissions", 22.0),
            text(format!(
                "Mandatory Inference Engine: {}",
                self.model.config.inference.engine
            )),
            text(format!(
                "Allow Paid APIs: {}",
                self.model.config.limits.allow_paid_apis
            )),
            text(format!(
                "Max RAM Budget: {} MiB",
                self.model.config.limits.max_ram_mib
            )),
            text(format!(
                "Host RAM — Used: {} | Available: {} | Total: {}",
                fmt_mib(r.ram_used_mib),
                fmt_mib(r.ram_available_mib),
                fmt_mib(r.ram_total_mib)
            )),
            text(format!(
                "GPU VRAM — Used: {} | Available: {} | Total: {}",
                fmt_mib(r.vram_used_mib),
                fmt_mib(r.vram_available_mib),
                fmt_mib(r.vram_total_mib)
            )),
            text(format!(
                "Emergency Stop Active: {}",
                self.model.emergency_stopped
            )),
        ]
        .spacing(6)
        .into()
    }

    fn view_persona_page(&self) -> Element<'_, Message> {
        let id = &self.model.persona_identity;
        let inf = &self.model.config.inference;

        let mut principles = column![].spacing(4);
        for p in &id.immutable_principles {
            principles = principles.push(text(format!("• {p}")).size(14));
        }

        let details = container(
            column![
                victorian_title("Clara Persona Details", 19.0),
                text(format!(
                    "Executive Name: {}",
                    self.model.config.persona_name
                ))
                .size(14),
                text(format!("Identity UUID: {}", id.id)).size(14),
                text(format!(
                    "Initialized: {}",
                    id.created_at.format("%Y-%m-%d %H:%M UTC")
                ))
                .size(14),
                text(format!(
                    "Main Model: {}",
                    inf.default_model.as_deref().unwrap_or("(none)")
                ))
                .size(14),
                text(format!(
                    "Draft Model: {} (spec_enabled={}, depth={})",
                    inf.draft_model.as_deref().unwrap_or("(none)"),
                    inf.spec_enabled,
                    inf.spec_depth
                ))
                .size(14),
                text("Immutable Principles:").size(14),
                principles,
            ]
            .spacing(4),
        )
        .padding(12)
        .style(container::rounded_box);

        let editor = column![
            victorian_title("Persona & System Prompts", 19.0),
            text("Persona Name:").size(14),
            text_input("Persona Name", &self.model.persona_name_input)
                .on_input(Message::PersonaNameChanged)
                .width(Length::Fill),
            text("Biography / Description:").size(14),
            text_input("Clara biography...", &self.model.persona_bio_input)
                .on_input(Message::PersonaBioChanged)
                .width(Length::Fill),
            text(format!(
                "Chat System Prompt ({} chars):",
                self.model.chat_prompt_input.len()
            ))
            .size(14),
            text_input(
                "Primary chat system prompt...",
                &self.model.chat_prompt_input
            )
            .on_input(Message::ChatPromptChanged)
            .width(Length::Fill),
            text(format!(
                "Autonomous / Cognitive System Prompt ({} chars):",
                self.model.cognitive_prompt_input.len()
            ))
            .size(14),
            text_input(
                "Autonomous reflection system prompt...",
                &self.model.cognitive_prompt_input
            )
            .on_input(Message::CognitivePromptChanged)
            .width(Length::Fill),
            row![
                button(text("Save Persona & Prompts")).on_press(Message::SavePersona),
                button(text("Reset Defaults")).on_press(Message::ResetPersonaDefaults),
            ]
            .spacing(8),
        ]
        .spacing(8);

        scrollable(column![details, editor].spacing(14))
            .height(Length::Fill)
            .into()
    }
}

fn resolve_llamacpp_backend(paths: &ClaraPaths, model: &ClaraUiModel) -> LlamaCppBackend {
    let max_ctx = model.config.inference.max_context_tokens.max(512);
    let model_path = std::env::var("CLARA_MODEL")
        .or_else(|_| std::env::var("CLARA_TEST_MODEL"))
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| model.config.inference.default_model.clone())
        .map(PathBuf::from);
    let draft_path = model
        .config
        .inference
        .draft_model
        .as_ref()
        .map(PathBuf::from);

    if let Ok(url) = std::env::var("LLAMA_SERVER_URL")
        .or_else(|_| std::env::var("MINIVLLM_URL"))
        .or_else(|_| std::env::var("DREADNOUGHT_URL"))
    {
        if !url.trim().is_empty() {
            return LlamaCppBackend::connect_existing(url, max_ctx).with_model_info(
                model_path,
                draft_path,
                model.config.inference.spec_enabled,
                model.config.inference.spec_depth,
            );
        }
    }
    if let Some(ref endpoint) = model.config.inference.endpoint {
        if !endpoint.trim().is_empty() {
            return LlamaCppBackend::connect_existing(endpoint.clone(), max_ctx).with_model_info(
                model_path,
                draft_path,
                model.config.inference.spec_enabled,
                model.config.inference.spec_depth,
            );
        }
    }

    if let Ok(mut cfg) = LlamaCppConfig::isolated(&paths.state_dir, model_path.clone(), max_ctx) {
        cfg.draft_model.clone_from(&draft_path);
        cfg.spec_enabled = model.config.inference.spec_enabled;
        cfg.spec_depth = model.config.inference.spec_depth;
        if cfg.binary_path.exists() {
            return LlamaCppBackend::new(cfg);
        }
    }
    LlamaCppBackend::connect_existing("http://127.0.0.1:8080", max_ctx).with_model_info(
        model_path,
        draft_path,
        model.config.inference.spec_enabled,
        model.config.inference.spec_depth,
    )
}

static TOKIO_RT: OnceLock<Option<tokio::runtime::Runtime>> = OnceLock::new();

fn tokio_rt() -> Option<&'static tokio::runtime::Runtime> {
    TOKIO_RT
        .get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .ok()
        })
        .as_ref()
}

async fn sample_resources_async() -> ResourceTelemetry {
    let Some(rt) = tokio_rt() else {
        return ResourceTelemetry::default();
    };
    rt.spawn_blocking(ResourceTelemetry::sample)
        .await
        .unwrap_or_default()
}

async fn query_dreadnought(
    scheduler: Arc<InferenceScheduler>,
    backend: Arc<LlamaCppBackend>,
    model_name: String,
    sys_prompt: String,
    user_msg: String,
) -> std::result::Result<String, String> {
    let Some(rt) = tokio_rt() else {
        return Err("failed to initialize tokio runtime".to_string());
    };
    let handle = rt.spawn(async move {
        let (_tx, rx) = watch::channel(false);
        let req = GenerateRequest {
            model: model_name,
            messages: vec![ChatMessage::system(sys_prompt), ChatMessage::user(user_msg)],
            max_tokens: 256,
            temperature: 0.4,
            stop_token_ids: Vec::new(),
            priority: clara_inference::InferencePriority::UserInterrupt,
            timeout: StdDuration::from_secs(120),
        };

        match scheduler.submit(req.clone(), rx.clone()).await {
            Ok(resp) => Ok(resp.content),
            Err(first_err) => {
                if backend.start().await.is_ok() {
                    scheduler
                        .submit(req, rx)
                        .await
                        .map(|r| r.content)
                        .map_err(|e| e.to_string())
                } else {
                    Err(format!(
                        "{first_err}. Start Dreadnought (or set DREADNOUGHT_URL / DREADNOUGHT_BIN + CLARA_MODEL)."
                    ))
                }
            }
        }
    });

    handle
        .await
        .map_err(|e| format!("inference task join error: {e}"))?
}

fn main() -> ExitCode {
    if std::env::args().any(|a| a == "--headless-check") {
        match ClaraPaths::resolve().and_then(|p| {
            ClaraUiModel::open(&p).map_err(|e| clara_core::ClaraError::InvalidConfig(e.to_string()))
        }) {
            Ok(model) => {
                println!(
                    "OK: clara-ui headless check passed (persona='{}', state={})",
                    model.config.persona_name, model.lifecycle_state
                );
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("clara-ui headless check failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let init = match ClaraApp::try_new() {
        Ok(init) => init,
        Err(err) => {
            eprintln!("clara-ui startup error: {err}");
            return ExitCode::FAILURE;
        }
    };

    match iced::application("Clara OS", ClaraApp::update, ClaraApp::view)
        .default_font(GILDED_SERIF_FONT)
        .theme(|_| sand_and_iron_gall_theme())
        .run_with(move || init)
    {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("clara-ui error: {err}");
            ExitCode::FAILURE
        }
    }
}
