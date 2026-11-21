//! Entrypoint for the `clara-ui` native Rust desktop application (Iced).

use std::process::ExitCode;

use chrono::Duration;
use clara_core::temporal::RecordId;
use clara_core::ClaraPaths;
use clara_ui::{ClaraUiModel, UiTab};
use iced::widget::{button, column, container, row, scrollable, text, text_input};
use iced::{Element, Length, Task, Theme};

#[derive(Debug, Clone)]
enum Message {
    SelectTab(UiTab),
    ChatInputChanged(String),
    SendChat,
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
}

impl ClaraApp {
    fn new() -> (Self, Task<Message>) {
        let paths = ClaraPaths::resolve().expect("failed to resolve ClaraPaths");
        let model = ClaraUiModel::open(&paths).expect("failed to open ClaraUiModel");
        (Self { model }, Task::none())
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::SelectTab(tab) => self.model.active_tab = tab,
            Message::ChatInputChanged(s) => self.model.chat_input = s,
            Message::SendChat => self.model.send_chat(),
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
