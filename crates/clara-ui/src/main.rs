//! Entrypoint for the `clara-ui` native Rust desktop application (Iced).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, OnceLock};
use std::time::Duration as StdDuration;

use chrono::{Duration, Utc};
use clara_core::temporal::{Actor, RecordId};
use clara_core::ClaraPaths;
use clara_inference::{ChatMessage, DreadnoughtBackend, DreadnoughtConfig, GenerateRequest};
use clara_memory::{AccessClass, MemoryClass, NewMemory, VerificationStatus};
use clara_ui::{ClaraUiModel, UiTab};
use iced::widget::{button, column, container, row, scrollable, text, text_input};
use iced::{Element, Length, Task, Theme};
use tokio::sync::watch;

#[derive(Debug, Clone)]
enum Message {
    SelectTab(UiTab),
    ChatInputChanged(String),
    SendChat,
    ChatReplyReceived(std::result::Result<String, String>),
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
}

struct ClaraApp {
    model: ClaraUiModel,
    backend: Arc<DreadnoughtBackend>,
    thinking: bool,
}

impl ClaraApp {
    fn new() -> (Self, Task<Message>) {
        let paths = ClaraPaths::resolve().expect("failed to resolve ClaraPaths");
        let model = ClaraUiModel::open(&paths).expect("failed to open ClaraUiModel");
        let backend = Arc::new(resolve_dreadnought_backend(&paths, &model));
        (
            Self {
                model,
                backend,
                thinking: false,
            },
            Task::none(),
        )
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::SelectTab(tab) => self.model.active_tab = tab,
            Message::ChatInputChanged(s) => self.model.chat_input = s,
            Message::SendChat => return self.handle_send_chat(),
            Message::ChatReplyReceived(res) => self.handle_chat_reply(res),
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
                if let Err(err) = self.model.refresh() {
                    self.model.status_banner = format!("Refresh error: {err}");
                }
            }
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
        self.model.chat_log.push(("User".to_string(), msg.clone()));
        self.model.chat_input.clear();

        if self.model.emergency_stopped {
            self.model.chat_log.push((
                "Clara Pennington".to_string(),
                "System is in EMERGENCY STOP (Suspended). Clear emergency stop to resume."
                    .to_string(),
            ));
            return Task::none();
        }

        let mem_hits = self
            .model
            .memory_engine
            .search_semantic(&msg, 4, AccessClass::Internal, false, None)
            .unwrap_or_default();
        let mut sys_prompt = String::from(
            "You are Clara Pennington, a persistent autonomous cognitive system running locally on Clara OS. Be concise, honest, and helpful.",
        );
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
        let backend = Arc::clone(&self.backend);
        let model_name = self
            .model
            .config
            .inference
            .default_model
            .clone()
            .unwrap_or_else(|| "default".to_string());

        Task::perform(
            async move { query_dreadnought(backend, model_name, sys_prompt, msg).await },
            Message::ChatReplyReceived,
        )
    }

    fn handle_chat_reply(&mut self, res: std::result::Result<String, String>) {
        self.thinking = false;
        match res {
            Ok(reply) => {
                let _ = self.model.memory_engine.write_record(NewMemory {
                    memory_class: MemoryClass::Episodic,
                    content: format!("Clara: {reply}"),
                    subject_key: None,
                    actor: Actor::Clara,
                    source_provenance: "clara_ui_chat".into(),
                    untrusted_source: false,
                    observed_at: Utc::now(),
                    valid_from: None,
                    valid_until: None,
                    confidence: 1.0,
                    verification_status: VerificationStatus::Verified,
                    access_class: AccessClass::Internal,
                    project_id: None,
                    event_id: None,
                    idempotency_key: None,
                });
                self.model
                    .chat_log
                    .push(("Clara Pennington".to_string(), reply));
                self.model.status_banner = "Synchronized".to_string();
            }
            Err(err) => {
                self.model.chat_log.push((
                    "Clara Pennington".to_string(),
                    format!("[Inference error] {err}"),
                ));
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
            container(text("CP").size(22)).padding(10),
            column![
                text(&self.model.config.persona_name).size(20),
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
        let mut msgs = column![].spacing(6);
        for (speaker, body) in &self.model.chat_log {
            msgs = msgs.push(text(format!("{speaker}: {body}")).size(14));
        }
        column![
            scrollable(msgs).height(Length::Fill),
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
            text("TODO / Task List (Shared UTO Store)").size(18),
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
            text("Calendar — Full Week View (Monday–Sunday)").size(18),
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
            text("Daily Routines (Shared UTO Store)").size(18),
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
            text("Projects (Shared UTO Store)").size(18),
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
            text("Memory Inspection (SQLite + USearch + petgraph)").size(18),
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
            text("Emergence Observatory (Append-Only Hash Chain)").size(18),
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
        let r = &self.model.resources;
        let fmt_mib = |v: Option<u64>| v.map_or_else(|| "N/A".to_string(), |m| format!("{m} MiB"));

        column![
            text("Resources & Safety Permissions").size(18),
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
}

fn resolve_dreadnought_backend(paths: &ClaraPaths, model: &ClaraUiModel) -> DreadnoughtBackend {
    if let Ok(url) = std::env::var("DREADNOUGHT_URL") {
        if !url.trim().is_empty() {
            return DreadnoughtBackend::connect_existing(url, 4096);
        }
    }
    if let Some(ref endpoint) = model.config.inference.dreadnought_endpoint {
        if !endpoint.trim().is_empty() {
            return DreadnoughtBackend::connect_existing(endpoint.clone(), 4096);
        }
    }
    let model_path = std::env::var("CLARA_MODEL")
        .or_else(|_| std::env::var("CLARA_TEST_MODEL"))
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            model
                .config
                .inference
                .default_model
                .as_ref()
                .map(PathBuf::from)
        });

    if let Ok(mut cfg) = DreadnoughtConfig::isolated(&paths.state_dir, model_path.clone(), 4096) {
        cfg.draft_model = model
            .config
            .inference
            .draft_model
            .as_ref()
            .map(PathBuf::from);
        cfg.spec_enabled = model.config.inference.spec_enabled;
        cfg.spec_depth = model.config.inference.spec_depth;
        if let Ok(bin) = std::env::var("DREADNOUGHT_BIN") {
            if !bin.trim().is_empty() {
                cfg.binary_path = PathBuf::from(bin);
                return DreadnoughtBackend::new(cfg);
            }
        }
        if model_path.as_ref().is_some_and(|p| p.exists()) {
            return DreadnoughtBackend::new(cfg);
        }
    }
    DreadnoughtBackend::connect_existing("http://127.0.0.1:8080", 4096)
}

static TOKIO_RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();

fn tokio_rt() -> &'static tokio::runtime::Runtime {
    TOKIO_RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("failed to initialize tokio runtime")
    })
}

async fn query_dreadnought(
    backend: Arc<DreadnoughtBackend>,
    model_name: String,
    sys_prompt: String,
    user_msg: String,
) -> std::result::Result<String, String> {
    let handle = tokio_rt().spawn(async move {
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

        match backend.generate(&req, rx.clone()).await {
            Ok(resp) => Ok(resp.content),
            Err(first_err) => {
                if backend.start().await.is_ok() {
                    backend
                        .generate(&req, rx)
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

    match iced::application("Clara OS", ClaraApp::update, ClaraApp::view)
        .theme(|_| Theme::Dark)
        .run_with(ClaraApp::new)
    {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("clara-ui error: {err}");
            ExitCode::FAILURE
        }
    }
}
