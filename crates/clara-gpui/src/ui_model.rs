//! Synchronized UI state backed by real Clara OS stores (`SupervisorStore`,
//! `TemporalStore`, `MemoryEngine`, `ObservatoryStore`).

use std::sync::Arc;

use chrono::{Datelike, Duration, NaiveTime, TimeZone, Utc, Weekday};
use clara_core::config::PersonaConfig;
use clara_core::temporal::{
    Actor, CalendarEvent, Ownership, Project, RecordId, RecordMeta, RoutineDefinition, Task,
};
use clara_core::{ClaraConfig, ClaraPaths, PersonaIdentity};
use clara_memory::{AccessClass, LexicalHashEmbedder, MemoryEngine};
use clara_observatory::{LongitudinalSummary, ObservatoryStore};
use clara_supervisor::{LifecycleState, SupervisorStore};
use clara_uto::{RecurrencePattern, TemporalStore};

/// Navigation tabs in the Clara OS desktop interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiTab {
    Chat,
    Todo,
    Calendar,
    DailyRoutine,
    Projects,
    Memory,
    Observatory,
    Permissions,
}

impl UiTab {
    /// All tabs in keyboard/visual order.
    pub const ALL: [Self; 8] = [
        Self::Chat,
        Self::Todo,
        Self::Calendar,
        Self::DailyRoutine,
        Self::Projects,
        Self::Memory,
        Self::Observatory,
        Self::Permissions,
    ];

    /// Display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Chat => "Chat",
            Self::Todo => "TODO",
            Self::Calendar => "Calendar",
            Self::DailyRoutine => "Daily Routine",
            Self::Projects => "Projects",
            Self::Memory => "Memory",
            Self::Observatory => "Observatory",
            Self::Permissions => "Permissions",
        }
    }
}

/// Sub-pages inside the Permissions tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionsSubTab {
    Resources,
    Persona,
}

/// Live host RAM and GPU VRAM telemetry (in MiB).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResourceTelemetry {
    pub ram_used_mib: Option<u64>,
    pub ram_available_mib: Option<u64>,
    pub ram_total_mib: Option<u64>,
    pub vram_used_mib: Option<u64>,
    pub vram_available_mib: Option<u64>,
    pub vram_total_mib: Option<u64>,
}

impl ResourceTelemetry {
    /// Sample current host RAM from `/proc/meminfo` and GPU VRAM from `nvidia-smi`.
    #[must_use]
    pub fn sample() -> Self {
        let (ram_used_mib, ram_available_mib, ram_total_mib) = read_proc_meminfo_mib();
        let (vram_used_mib, vram_available_mib, vram_total_mib) = query_nvidia_vram_mib();
        Self {
            ram_used_mib,
            ram_available_mib,
            ram_total_mib,
            vram_used_mib,
            vram_available_mib,
            vram_total_mib,
        }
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
                .and_then(|v| v.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok());
        }
    }
    match (total_kib, avail_kib) {
        (Some(tot), Some(avail)) => {
            let used_mib = tot.saturating_sub(avail) / 1024;
            (Some(used_mib), Some(avail / 1024), Some(tot / 1024))
        }
        (Some(tot), None) => (None, None, Some(tot / 1024)),
        _ => (None, None, None),
    }
}

fn query_nvidia_vram_mib() -> (Option<u64>, Option<u64>, Option<u64>) {
    let Ok(out) = std::process::Command::new("timeout")
        .args([
            "2",
            "nvidia-smi",
            "--query-gpu=memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return (None, None, None);
    };
    if !out.status.success() {
        return (None, None, None);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(first_line) = text.lines().next() else {
        return (None, None, None);
    };
    let mut parts = first_line.split(',').map(|s| s.trim().parse::<u64>().ok());
    let used = parts.next().flatten();
    let free = parts.next().flatten();
    let total = parts.next().flatten();
    (used, free, total)
}

/// Maximum number of entries retained in `ClaraUiModel::chat_log`.
pub const MAX_CHAT_LOG_ENTRIES: usize = 500;

/// Live synchronized UI model.
pub struct ClaraUiModel {
    pub config: ClaraConfig,
    pub supervisor_store: SupervisorStore,
    pub temporal_store: TemporalStore,
    pub memory_engine: MemoryEngine,
    pub observatory_store: ObservatoryStore,

    pub active_tab: UiTab,
    pub permissions_subtab: PermissionsSubTab,
    pub lifecycle_state: LifecycleState,
    pub emergency_stopped: bool,

    pub persona_identity: PersonaIdentity,
    pub persona_name_input: String,
    pub persona_bio_input: String,
    pub chat_prompt_input: String,
    pub cognitive_prompt_input: String,

    pub chat_input: String,
    pub chat_log: Vec<(String, String)>,

    pub new_task_title: String,
    pub tasks_snapshot: Vec<String>,

    pub new_event_title: String,
    pub events_snapshot: Vec<CalendarEvent>,
    pub week_start: chrono::DateTime<Utc>,

    pub new_routine_title: String,
    pub routines_snapshot: Vec<RoutineDefinition>,

    pub new_project_title: String,
    pub new_project_goal: String,
    pub projects_snapshot: Vec<Project>,

    pub memory_query: String,
    pub memory_results: Vec<String>,

    pub observatory_summary: LongitudinalSummary,
    pub resources: ResourceTelemetry,
    pub status_banner: String,
}

impl ClaraUiModel {
    /// Hydrate UI model from `paths` (`$CLARA_DATA_HOME`).
    pub fn open(paths: &ClaraPaths) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        paths.ensure_dirs()?;
        let config = ClaraConfig::load_or_default(paths.clone())?;
        let supervisor_store = SupervisorStore::open(&paths.data_dir.join("supervisor.sqlite3"))?;
        let temporal_store = TemporalStore::open(&paths.data_dir.join("uto.sqlite3"))?;
        let memory_engine = MemoryEngine::open(
            &paths.data_dir.join("memory.sqlite3"),
            Arc::new(LexicalHashEmbedder::default()),
        )?;
        let observatory_store =
            ObservatoryStore::open(&paths.data_dir.join("observatory.sqlite3"))?;

        let persona_identity = PersonaIdentity::default();
        let persona_name_input = config.persona_name.clone();
        let persona_bio_input = config.persona.bio.clone();
        let chat_prompt_input = config.persona.chat_system_prompt.clone();
        let cognitive_prompt_input = config.persona.cognitive_system_prompt.clone();

        let mut model = Self {
            config,
            supervisor_store,
            temporal_store,
            memory_engine,
            observatory_store,
            active_tab: UiTab::Chat,
            permissions_subtab: PermissionsSubTab::Resources,
            lifecycle_state: LifecycleState::Idle,
            emergency_stopped: false,
            persona_identity,
            persona_name_input,
            persona_bio_input,
            chat_prompt_input,
            cognitive_prompt_input,
            chat_input: String::new(),
            chat_log: vec![(
                "Clara Pennington".to_string(),
                "Clara OS desktop ready. All schedules and stores synchronized.".to_string(),
            )],
            new_task_title: String::new(),
            tasks_snapshot: Vec::new(),
            new_event_title: String::new(),
            events_snapshot: Vec::new(),
            week_start: current_week_start(Utc::now()),
            new_routine_title: String::new(),
            routines_snapshot: Vec::new(),
            new_project_title: String::new(),
            new_project_goal: String::new(),
            projects_snapshot: Vec::new(),
            memory_query: String::new(),
            memory_results: Vec::new(),
            observatory_summary: LongitudinalSummary::default(),
            resources: ResourceTelemetry::default(),
            status_banner: "Synchronized".to_string(),
        };
        model.refresh_stores_only()?;
        Ok(model)
    }

    /// Append a chat entry and trim the oldest entries beyond `MAX_CHAT_LOG_ENTRIES`.
    pub fn push_chat_entry(&mut self, speaker: impl Into<String>, body: impl Into<String>) {
        self.chat_log.push((speaker.into(), body.into()));
        if self.chat_log.len() > MAX_CHAT_LOG_ENTRIES {
            let excess = self.chat_log.len() - MAX_CHAT_LOG_ENTRIES;
            self.chat_log.drain(..excess);
        }
    }

    /// Synchronize UI state from durable `SQLite` stores without polling `nvidia-smi`.
    pub fn refresh_stores_only(&mut self) -> std::result::Result<(), Box<dyn std::error::Error>> {
        self.lifecycle_state = self
            .supervisor_store
            .get_lifecycle_state()?
            .unwrap_or(LifecycleState::Idle);
        self.emergency_stopped = self.supervisor_store.is_emergency_stopped()?;

        let now = Utc::now();
        self.week_start = current_week_start(now);
        self.tasks_snapshot = self
            .temporal_store
            .list_tasks(50)?
            .into_iter()
            .map(|t| t.title)
            .collect();
        self.events_snapshot = self
            .temporal_store
            .query_events_in_range(self.week_start, self.week_start + Duration::days(7))?;
        self.routines_snapshot = self.temporal_store.list_routines()?;
        self.projects_snapshot = self.temporal_store.list_projects()?;
        self.observatory_summary = self.observatory_store.longitudinal_summary()?;
        let _ = self.memory_engine.reindex_vectors();
        Ok(())
    }

    /// Synchronize UI state from durable `SQLite` stores and sample host/GPU telemetry.
    pub fn refresh(&mut self) -> std::result::Result<(), Box<dyn std::error::Error>> {
        self.refresh_stores_only()?;
        self.resources = ResourceTelemetry::sample();
        Ok(())
    }

    /// Create a user TODO directly in the shared `TemporalStore`.
    pub fn add_user_task(&mut self) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let title = self.new_task_title.trim().to_string();
        if title.is_empty() {
            return Ok(());
        }
        let now = Utc::now();
        let task = Task {
            meta: RecordMeta::new(Ownership::Shared, Actor::User, now),
            title: title.clone(),
            description: None,
            priority: 1,
            due_at: Some(now + Duration::hours(24)),
            estimated_minutes: Some(30),
            tags: vec!["ui".into()],
            linked_event_id: None,
        };
        self.temporal_store.create_task(&task)?;
        self.tasks_snapshot.push(title);
        self.new_task_title.clear();
        self.status_banner = format!("Created task {}", task.meta.id);
        Ok(())
    }

    /// Create a user calendar event in the shared `TemporalStore`.
    pub fn add_user_event(&mut self) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let title = self.new_event_title.trim().to_string();
        if title.is_empty() {
            return Ok(());
        }
        let now = Utc::now();
        let event = CalendarEvent {
            meta: RecordMeta::new(Ownership::ProtectedUser, Actor::User, now),
            title,
            starts_at: now + Duration::hours(1),
            ends_at: now + Duration::hours(2),
            all_day: false,
            timezone: "UTC".to_string(),
            location: None,
            recurrence_rule: None,
            linked_task_id: None,
        };
        self.temporal_store.create_event(&event)?;
        self.new_event_title.clear();
        self.refresh_stores_only()?;
        self.status_banner = format!("Added calendar event {}", event.meta.id);
        Ok(())
    }

    /// Delete a calendar event by ID.
    pub fn delete_event(
        &mut self,
        id: RecordId,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        self.temporal_store.delete_event(id, &Actor::User)?;
        self.refresh_stores_only()?;
        self.status_banner = format!("Deleted calendar event {id}");
        Ok(())
    }

    /// Create a daily routine and materialize its occurrences for the current week.
    pub fn add_user_routine(&mut self) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let title = self.new_routine_title.trim().to_string();
        if title.is_empty() {
            return Ok(());
        }
        let now = Utc::now();
        let routine = RoutineDefinition {
            meta: RecordMeta::new(Ownership::Shared, Actor::User, now),
            title,
            pattern: "daily".to_string(),
            timezone: "UTC".to_string(),
            flexible: true,
            min_duration_minutes: 30,
            max_duration_minutes: 60,
            linked_task_id: None,
        };
        self.temporal_store
            .create_routine(&routine, &RecurrencePattern::Daily)?;
        let _ = self.temporal_store.materialize_routine_occurrences(
            routine.meta.id,
            NaiveTime::from_hms_opt(9, 0, 0).unwrap_or_default(),
            self.week_start,
            self.week_start + Duration::days(7),
            &std::collections::HashSet::new(),
        )?;
        self.new_routine_title.clear();
        self.refresh_stores_only()?;
        self.status_banner = format!("Added daily routine {}", routine.meta.id);
        Ok(())
    }

    /// Delete a daily routine by ID.
    pub fn delete_routine(
        &mut self,
        id: RecordId,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        self.temporal_store.delete_routine(id, &Actor::User)?;
        self.refresh_stores_only()?;
        self.status_banner = format!("Deleted daily routine {id}");
        Ok(())
    }

    /// Create a project in the shared `TemporalStore`.
    pub fn add_user_project(&mut self) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let title = self.new_project_title.trim().to_string();
        if title.is_empty() {
            return Ok(());
        }
        let goal = if self.new_project_goal.trim().is_empty() {
            title.clone()
        } else {
            self.new_project_goal.trim().to_string()
        };
        let now = Utc::now();
        let project = Project {
            meta: RecordMeta::new(Ownership::Shared, Actor::User, now),
            title,
            goal,
            termination_condition: None,
        };
        self.temporal_store.create_project(&project)?;
        self.new_project_title.clear();
        self.new_project_goal.clear();
        self.refresh_stores_only()?;
        self.status_banner = format!("Added project {}", project.meta.id);
        Ok(())
    }

    /// Delete a project by ID.
    pub fn delete_project(
        &mut self,
        id: RecordId,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        self.temporal_store.delete_project(id, &Actor::User)?;
        self.refresh_stores_only()?;
        self.status_banner = format!("Deleted project {id}");
        Ok(())
    }

    /// Toggle persistent emergency stop in `SupervisorStore`.
    pub fn toggle_emergency_stop(&mut self) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let next = !self.emergency_stopped;
        let now = Utc::now();
        self.supervisor_store.set_emergency_stop(next, now)?;
        if next {
            self.supervisor_store.cancel_all_active_events()?;
            self.supervisor_store.set_lifecycle_state(
                Some(self.lifecycle_state),
                LifecycleState::Suspended,
                Some("ui emergency stop"),
                now,
            )?;
        } else {
            self.supervisor_store.set_lifecycle_state(
                Some(self.lifecycle_state),
                LifecycleState::Idle,
                Some("ui emergency stop cleared"),
                now,
            )?;
        }
        self.refresh_stores_only()?;
        self.status_banner = if next {
            "EMERGENCY STOP ACTIVE".to_string()
        } else {
            "Emergency stop cleared".to_string()
        };
        Ok(())
    }

    /// Search `MemoryEngine` from the Memory Inspection tab.
    pub fn search_memory(&mut self) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let q = self.memory_query.trim();
        if q.is_empty() {
            self.memory_results.clear();
            return Ok(());
        }
        let hits = self.memory_engine.search_semantic(
            q,
            10,
            AccessClass::PrivateUser,
            false,
            Some(Utc::now()),
        )?;
        self.memory_results = hits
            .into_iter()
            .map(|h| {
                format!(
                    "[{:?} | {:.2}] {} (src: {})",
                    h.record.memory_class, h.score, h.record.content, h.record.source_provenance
                )
            })
            .collect();
        Ok(())
    }

    /// Persist Clara's editable persona name, biography, and system prompts to `clara.toml`.
    pub fn save_persona(&mut self) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let name = self.persona_name_input.trim().to_string();
        if name.is_empty() {
            return Err("Persona name cannot be empty".into());
        }
        let chat_prompt = self.chat_prompt_input.trim().to_string();
        if chat_prompt.is_empty() {
            return Err("Chat system prompt cannot be empty".into());
        }
        let cognitive_prompt = self.cognitive_prompt_input.trim().to_string();
        if cognitive_prompt.is_empty() {
            return Err("Autonomous system prompt cannot be empty".into());
        }
        self.config.persona_name = name;
        self.config.persona.bio = self.persona_bio_input.trim().to_string();
        self.config.persona.chat_system_prompt = chat_prompt;
        self.config.persona.cognitive_system_prompt = cognitive_prompt;
        self.config.validate()?;
        if let Some(ref paths) = self.config.paths {
            self.config.save_to(&paths.config_file)?;
        }
        self.status_banner = "Saved Clara persona & system prompts".to_string();
        Ok(())
    }

    /// Reset Clara's biography and system prompts to their built-in defaults in the editor.
    pub fn reset_persona_defaults(&mut self) {
        let defaults = PersonaConfig::default();
        self.persona_bio_input = defaults.bio;
        self.chat_prompt_input = defaults.chat_system_prompt;
        self.cognitive_prompt_input = defaults.cognitive_system_prompt;
        self.status_banner = "Loaded default persona prompts (click Save to persist)".to_string();
    }
}

fn current_week_start(now: chrono::DateTime<Utc>) -> chrono::DateTime<Utc> {
    let days_from_mon = match now.weekday() {
        Weekday::Mon => 0,
        Weekday::Tue => 1,
        Weekday::Wed => 2,
        Weekday::Thu => 3,
        Weekday::Fri => 4,
        Weekday::Sat => 5,
        Weekday::Sun => 6,
    };
    let mon_date = now.date_naive() - Duration::days(days_from_mon);
    Utc.from_utc_datetime(&mon_date.and_hms_opt(0, 0, 0).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    #[test]
    fn ui_model_synchronizes_tasks_emergency_stop_and_observatory() {
        let tmp = TempDir::new().unwrap();
        let mut env = BTreeMap::new();
        env.insert(
            "CLARA_CONFIG_HOME".into(),
            tmp.path().join("cfg").display().to_string(),
        );
        env.insert(
            "CLARA_DATA_HOME".into(),
            tmp.path().join("data").display().to_string(),
        );
        env.insert(
            "CLARA_STATE_HOME".into(),
            tmp.path().join("state").display().to_string(),
        );
        env.insert(
            "CLARA_CACHE_HOME".into(),
            tmp.path().join("cache").display().to_string(),
        );

        let paths = ClaraPaths::resolve_with_env(&env).unwrap();
        let mut model = ClaraUiModel::open(&paths).unwrap();
        assert!(!model.emergency_stopped);
        model.refresh().unwrap();
        assert!(model.resources.ram_used_mib.is_some());
        assert!(model.resources.ram_available_mib.is_some());

        model.new_task_title = "Review Stage 12 UI".into();
        model.add_user_task().unwrap();
        assert_eq!(model.tasks_snapshot.len(), 1);

        // Calendar add + delete across current week
        model.new_event_title = "Team Sync".into();
        model.add_user_event().unwrap();
        assert_eq!(model.events_snapshot.len(), 1);
        let ev_id = model.events_snapshot[0].meta.id;
        model.delete_event(ev_id).unwrap();
        assert!(model.events_snapshot.is_empty());

        // Daily Routine add + delete
        model.new_routine_title = "Morning Review".into();
        model.add_user_routine().unwrap();
        assert_eq!(model.routines_snapshot.len(), 1);
        let r_id = model.routines_snapshot[0].meta.id;
        model.delete_routine(r_id).unwrap();
        assert!(model.routines_snapshot.is_empty());

        // Project add + delete
        model.new_project_title = "Clara UI Polish".into();
        model.new_project_goal = "Complete CRUD views".into();
        model.add_user_project().unwrap();
        assert_eq!(model.projects_snapshot.len(), 1);
        let p_id = model.projects_snapshot[0].meta.id;
        model.delete_project(p_id).unwrap();
        assert!(model.projects_snapshot.is_empty());

        model.toggle_emergency_stop().unwrap();
        assert!(model.emergency_stopped);
        assert_eq!(model.lifecycle_state, LifecycleState::Suspended);
        assert!(model.supervisor_store.is_emergency_stopped().unwrap());

        model.toggle_emergency_stop().unwrap();
        assert!(!model.emergency_stopped);
        assert_eq!(model.lifecycle_state, LifecycleState::Idle);
    }
}
