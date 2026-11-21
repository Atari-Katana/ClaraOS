//! Synchronized UI state backed by real Clara OS stores (`SupervisorStore`,
//! `TemporalStore`, `MemoryEngine`, `ObservatoryStore`).

use std::sync::Arc;

use chrono::{Duration, Utc};
use clara_core::temporal::{Actor, CalendarEvent, Ownership, RecordMeta, Task};
use clara_core::{ClaraConfig, ClaraPaths};
use clara_memory::{AccessClass, LexicalHashEmbedder, MemoryEngine};
use clara_observatory::{LongitudinalSummary, ObservatoryStore};
use clara_supervisor::{LifecycleState, SupervisorStore};
use clara_uto::TemporalStore;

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
    let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([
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

/// Live synchronized UI model.
pub struct ClaraUiModel {
    pub config: ClaraConfig,
    pub supervisor_store: SupervisorStore,
    pub temporal_store: TemporalStore,
    pub memory_engine: MemoryEngine,
    pub observatory_store: ObservatoryStore,

    pub active_tab: UiTab,
    pub lifecycle_state: LifecycleState,
    pub emergency_stopped: bool,

    pub chat_input: String,
    pub chat_log: Vec<(String, String)>,

    pub new_task_title: String,
    pub tasks_snapshot: Vec<String>,
    pub events_snapshot: Vec<CalendarEvent>,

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

        let mut model = Self {
            config,
            supervisor_store,
            temporal_store,
            memory_engine,
            observatory_store,
            active_tab: UiTab::Chat,
            lifecycle_state: LifecycleState::Idle,
            emergency_stopped: false,
            chat_input: String::new(),
            chat_log: vec![(
                "Clara Pennington".to_string(),
                "Clara OS desktop ready. All schedules and stores synchronized.".to_string(),
            )],
            new_task_title: String::new(),
            tasks_snapshot: Vec::new(),
            events_snapshot: Vec::new(),
            memory_query: String::new(),
            memory_results: Vec::new(),
            observatory_summary: LongitudinalSummary::default(),
            resources: ResourceTelemetry::default(),
            status_banner: "Synchronized".to_string(),
        };
        model.refresh()?;
        Ok(model)
    }

    /// Synchronize UI state from durable `SQLite` stores.
    pub fn refresh(&mut self) -> std::result::Result<(), Box<dyn std::error::Error>> {
        self.lifecycle_state = self
            .supervisor_store
            .get_lifecycle_state()?
            .unwrap_or(LifecycleState::Idle);
        self.emergency_stopped = self.supervisor_store.is_emergency_stopped()?;

        let now = Utc::now();
        self.events_snapshot = self
            .temporal_store
            .query_events_in_range(now - Duration::days(1), now + Duration::days(14))?;
        self.observatory_summary = self.observatory_store.longitudinal_summary()?;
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
        self.refresh()?;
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
        let hits = self
            .memory_engine
            .search_semantic(q, 10, AccessClass::Internal, false, None)?;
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

    /// Submit a chat message in the UI.
    pub fn send_chat(&mut self) {
        let msg = self.chat_input.trim().to_string();
        if msg.is_empty() {
            return;
        }
        self.chat_log.push(("User".to_string(), msg.clone()));
        self.chat_input.clear();
        let reply = if self.emergency_stopped {
            "System is in EMERGENCY STOP (Suspended). Clear emergency stop to resume autonomous operations.".to_string()
        } else {
            format!(
                "Received '{msg}'. Current state: {} (engine: {}).",
                self.lifecycle_state, self.config.inference.engine
            )
        };
        self.chat_log.push(("Clara Pennington".to_string(), reply));
    }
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
        assert!(model.resources.ram_used_mib.is_some());
        assert!(model.resources.ram_available_mib.is_some());

        model.new_task_title = "Review Stage 12 UI".into();
        model.add_user_task().unwrap();
        assert_eq!(model.tasks_snapshot.len(), 1);

        model.toggle_emergency_stop().unwrap();
        assert!(model.emergency_stopped);
        assert_eq!(model.lifecycle_state, LifecycleState::Suspended);
        assert!(model.supervisor_store.is_emergency_stopped().unwrap());

        model.toggle_emergency_stop().unwrap();
        assert!(!model.emergency_stopped);
        assert_eq!(model.lifecycle_state, LifecycleState::Idle);
    }
}
