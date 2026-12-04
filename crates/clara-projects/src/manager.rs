//! Autonomous project lifecycle, UTO task-graph execution, Bureau delegation,
//! and inspectable artifact storage.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Duration, Utc};
use clara_bureau::{
    AgentLifecycle, BureauRole, BureauRuntime, BureauTaskSpec, CompletionPredicate,
    EvidenceVerifier, ToolCapability,
};
use clara_core::temporal::{
    Actor, Dependency, Ownership, Project, RecordId, RecordMeta, RecordStatus, Revision, Task,
};
use clara_core::ClaraError;
use clara_curiosity::{CuriosityEngine, InterestRecord};
use clara_governor::{
    ActionInitiator, ActionOperation, AutonomyGovernor, EffectfulAction, ExecutionEvidence,
    GovernorDecision, ProvenanceKind, WorkStatus,
};
use clara_memory::{AccessClass, MemoryClass, MemoryEngine, NewMemory, VerificationStatus};
use clara_uto::TemporalStore;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::error::{ProjectError, Result};

/// Lifecycle state of an autonomous project.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectStatus {
    Active,
    Suspended,
    Stopped,
    Completed,
    Abandoned,
}

impl ProjectStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Suspended => "suspended",
            Self::Stopped => "stopped",
            Self::Completed => "completed",
            Self::Abandoned => "abandoned",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "active" => Some(Self::Active),
            "suspended" => Some(Self::Suspended),
            "stopped" => Some(Self::Stopped),
            "completed" => Some(Self::Completed),
            "abandoned" => Some(Self::Abandoned),
            _ => None,
        }
    }
}

/// Specification for a task node in a project DAG.
#[derive(Debug, Clone)]
pub struct ProjectTaskNode {
    pub title: String,
    pub role: BureauRole,
    pub estimated_minutes: u32,
    pub depends_on_indices: Vec<usize>,
}

/// Durable project execution state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedProject {
    pub id: RecordId,
    pub title: String,
    pub goal: String,
    pub status: ProjectStatus,
    pub token_budget: u64,
    pub tokens_spent: u64,
    pub task_ids: Vec<RecordId>,
    pub artifact_paths: Vec<PathBuf>,
    pub motivation: String,
    pub self_selected: bool,
    pub next_action: String,
    pub completion_criterion: String,
    pub evidence_refs: Vec<String>,
    pub approval_ids: Vec<String>,
}

/// Coordinates autonomous project proposal, UTO scheduling, Bureau execution,
/// and artifact persistence.
pub struct ProjectManager {
    conn: Mutex<Connection>,
    artifacts_root: PathBuf,
    uto: Arc<TemporalStore>,
    bureau: Arc<BureauRuntime>,
    memory: Option<Arc<MemoryEngine>>,
}

type ProjectNodesTuple = (
    String,
    ProjectStatus,
    u64,
    u64,
    u64,
    Vec<(RecordId, BureauRole, Vec<RecordId>, Option<RecordId>)>,
);

impl ProjectManager {
    /// Open or create a `ProjectManager` with durable `SQLite` state and `artifacts_root`.
    pub fn open(
        db_path: &Path,
        artifacts_root: PathBuf,
        uto: Arc<TemporalStore>,
        bureau: Arc<BureauRuntime>,
    ) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|source| ClaraError::Io {
                    path: parent.display().to_string(),
                    source,
                })?;
            }
        }
        std::fs::create_dir_all(&artifacts_root).map_err(|source| ClaraError::Io {
            path: artifacts_root.display().to_string(),
            source,
        })?;
        let conn = Connection::open(db_path)?;
        Self::init(conn, artifacts_root, uto, bureau)
    }

    /// Attach a `MemoryEngine` for persisting project milestones and verified artifacts.
    #[must_use]
    pub fn with_memory(mut self, memory: Arc<MemoryEngine>) -> Self {
        self.memory = Some(memory);
        self
    }

    fn init(
        conn: Connection,
        artifacts_root: PathBuf,
        uto: Arc<TemporalStore>,
        bureau: Arc<BureauRuntime>,
    ) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS managed_projects (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                goal TEXT NOT NULL,
                status TEXT NOT NULL,
                token_budget INTEGER NOT NULL,
                tokens_spent INTEGER NOT NULL DEFAULT 0,
                motivation TEXT NOT NULL DEFAULT '',
                self_selected INTEGER NOT NULL DEFAULT 1,
                next_action TEXT NOT NULL DEFAULT '',
                completion_criterion TEXT NOT NULL DEFAULT '',
                evidence_refs_json TEXT NOT NULL DEFAULT '[]',
                approval_ids_json TEXT NOT NULL DEFAULT '[]',
                run_generation INTEGER NOT NULL DEFAULT 1,
                stopped_at TEXT,
                stop_reason TEXT,
                cooldown_until TEXT,
                last_error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS project_task_nodes (
                project_id TEXT NOT NULL REFERENCES managed_projects(id) ON DELETE CASCADE,
                task_id TEXT NOT NULL PRIMARY KEY,
                role TEXT NOT NULL,
                depends_on_json TEXT NOT NULL,
                ordinal INTEGER NOT NULL,
                bureau_task_id TEXT
            );

            CREATE TABLE IF NOT EXISTS project_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT NOT NULL REFERENCES managed_projects(id) ON DELETE CASCADE,
                path TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_project_task_nodes_project_id ON project_task_nodes(project_id);
            CREATE INDEX IF NOT EXISTS idx_project_artifacts_project_id ON project_artifacts(project_id);",
        )?;

        Self::migrate_managed_projects_columns(&conn)?;

        Ok(Self {
            conn: Mutex::new(conn),
            artifacts_root,
            uto,
            bureau,
            memory: None,
        })
    }

    fn migrate_managed_projects_columns(conn: &Connection) -> Result<()> {
        let mut existing_cols = HashSet::new();
        {
            let mut stmt = conn.prepare("PRAGMA table_info(managed_projects)")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
            for col in rows {
                existing_cols.insert(col?);
            }
        }
        for (col, ddl) in [
            (
                "motivation",
                "ALTER TABLE managed_projects ADD COLUMN motivation TEXT NOT NULL DEFAULT ''",
            ),
            (
                "self_selected",
                "ALTER TABLE managed_projects ADD COLUMN self_selected INTEGER NOT NULL DEFAULT 1",
            ),
            (
                "next_action",
                "ALTER TABLE managed_projects ADD COLUMN next_action TEXT NOT NULL DEFAULT ''",
            ),
            (
                "completion_criterion",
                "ALTER TABLE managed_projects ADD COLUMN completion_criterion TEXT NOT NULL DEFAULT ''",
            ),
            (
                "evidence_refs_json",
                "ALTER TABLE managed_projects ADD COLUMN evidence_refs_json TEXT NOT NULL DEFAULT '[]'",
            ),
            (
                "approval_ids_json",
                "ALTER TABLE managed_projects ADD COLUMN approval_ids_json TEXT NOT NULL DEFAULT '[]'",
            ),
            (
                "run_generation",
                "ALTER TABLE managed_projects ADD COLUMN run_generation INTEGER NOT NULL DEFAULT 1",
            ),
            (
                "stopped_at",
                "ALTER TABLE managed_projects ADD COLUMN stopped_at TEXT",
            ),
            (
                "stop_reason",
                "ALTER TABLE managed_projects ADD COLUMN stop_reason TEXT",
            ),
            (
                "cooldown_until",
                "ALTER TABLE managed_projects ADD COLUMN cooldown_until TEXT",
            ),
            (
                "last_error",
                "ALTER TABLE managed_projects ADD COLUMN last_error TEXT",
            ),
        ] {
            if !existing_cols.contains(col) {
                conn.execute(ddl, [])?;
            }
        }

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS project_action_ledger (
                action_id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                run_generation INTEGER NOT NULL,
                attempt INTEGER NOT NULL,
                idempotency_key TEXT UNIQUE,
                action_kind TEXT NOT NULL,
                status TEXT NOT NULL,
                input_ref TEXT,
                outcome_summary TEXT,
                evidence_json TEXT,
                artifact_path TEXT,
                started_at TEXT NOT NULL,
                ended_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_project_action_ledger_project_task ON project_action_ledger(project_id, task_id);",
        )?;

        let mut node_cols = HashSet::new();
        {
            let mut stmt = conn.prepare("PRAGMA table_info(project_task_nodes)")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
            for col in rows {
                node_cols.insert(col?);
            }
        }
        if !node_cols.contains("bureau_task_id") {
            conn.execute(
                "ALTER TABLE project_task_nodes ADD COLUMN bureau_task_id TEXT",
                [],
            )?;
        }
        Ok(())
    }

    /// Promote a `CuriosityEngine` interest into an autonomous project with a UTO task DAG.
    #[allow(clippy::too_many_lines)]
    pub fn propose_from_interest(
        &self,
        curiosity: &CuriosityEngine,
        interest: &InterestRecord,
        nodes: &[ProjectTaskNode],
        token_budget: u64,
        now: DateTime<Utc>,
    ) -> Result<ManagedProject> {
        if nodes.is_empty() {
            return Err(ProjectError::PolicyViolation(
                "project must have at least one task node".into(),
            ));
        }
        if nodes.len() > 1000 {
            return Err(ProjectError::PolicyViolation(format!(
                "project cannot have more than 1000 task nodes (got {})",
                nodes.len()
            )));
        }
        validate_task_dag(nodes)?;

        let mut proj_meta = RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now);
        let proj_id = proj_meta.id;
        proj_meta.project_id = Some(proj_id);

        let uto_proj = Project {
            meta: proj_meta,
            title: interest.title.clone(),
            goal: interest.rationale.clone(),
            termination_condition: Some("All task nodes verified and artifact written".into()),
        };
        self.uto.create_project(&uto_proj)?;

        let mut task_ids = Vec::with_capacity(nodes.len());
        for (idx, node) in nodes.iter().enumerate() {
            let mut t_meta = RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now);
            t_meta.project_id = Some(proj_id);
            let task = Task {
                meta: t_meta,
                title: node.title.clone(),
                description: Some(format!("Autonomous project task #{}", idx + 1)),
                priority: 2,
                due_at: Some(now + Duration::hours(24)),
                estimated_minutes: Some(node.estimated_minutes),
                tags: interest.domain_tags.clone(),
                linked_event_id: None,
            };
            if let Err(err) = self.uto.create_task(&task) {
                self.rollback_proposed_uto(proj_id, &task_ids);
                return Err(err.into());
            }
            task_ids.push(task.meta.id);
        }

        // Wire UTO dependencies with cycle checking
        for (idx, node) in nodes.iter().enumerate() {
            for &pred_idx in &node.depends_on_indices {
                if let Err(err) = self.uto.add_dependency(&Dependency {
                    id: RecordId::new(),
                    predecessor_id: task_ids[pred_idx],
                    successor_id: task_ids[idx],
                    created_at: now,
                }) {
                    self.rollback_proposed_uto(proj_id, &task_ids);
                    return Err(err.into());
                }
            }
        }

        let motivation = interest.rationale.clone();
        let self_selected = true;
        let next_action = nodes.first().map(|n| n.title.clone()).unwrap_or_default();
        let completion_criterion = "All task nodes verified and artifact written".to_string();

        if let Err(err) = self.persist_proposed_project(
            proj_id,
            interest,
            nodes,
            &task_ids,
            token_budget,
            &motivation,
            self_selected,
            &next_action,
            &completion_criterion,
            now,
        ) {
            self.rollback_proposed_uto(proj_id, &task_ids);
            return Err(err);
        }

        if let Err(err) = curiosity.mark_promoted(interest.id, now) {
            self.rollback_persisted_project(proj_id);
            self.rollback_proposed_uto(proj_id, &task_ids);
            return Err(err.into());
        }

        self.record_project_memory(
            MemoryClass::ReflectiveProject,
            proj_id,
            format!(
                "Project proposed: {} — {}",
                interest.title, interest.rationale
            ),
            Some(format!("project:{proj_id}:proposed")),
            VerificationStatus::Verified,
            1.0,
            now,
        );

        Ok(ManagedProject {
            id: proj_id,
            title: interest.title.clone(),
            goal: interest.rationale.clone(),
            status: ProjectStatus::Active,
            token_budget,
            tokens_spent: 0,
            task_ids,
            artifact_paths: Vec::new(),
            motivation,
            self_selected,
            next_action,
            completion_criterion,
            evidence_refs: Vec::new(),
            approval_ids: Vec::new(),
        })
    }

    fn rollback_proposed_uto(&self, proj_id: RecordId, task_ids: &[RecordId]) {
        for &tid in task_ids {
            if let Ok(Some(t)) = self.uto.get_task(tid) {
                let _ = self.uto.update_task(
                    tid,
                    t.meta.revision,
                    &Actor::Clara,
                    None,
                    Some(RecordStatus::Cancelled),
                    Some("rolled back failed project proposal"),
                );
            }
        }
        let _ = self.uto.delete_project(proj_id, &Actor::Clara);
    }

    fn rollback_persisted_project(&self, proj_id: RecordId) {
        if let Ok(mut conn) = self.conn.lock() {
            if let Ok(tx) = conn.transaction() {
                let pid = proj_id.to_string();
                let _ = tx.execute(
                    "DELETE FROM project_task_nodes WHERE project_id = ?1",
                    params![pid],
                );
                let _ = tx.execute("DELETE FROM managed_projects WHERE id = ?1", params![pid]);
                let _ = tx.commit();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn persist_proposed_project(
        &self,
        proj_id: RecordId,
        interest: &InterestRecord,
        nodes: &[ProjectTaskNode],
        task_ids: &[RecordId],
        token_budget: u64,
        motivation: &str,
        self_selected: bool,
        next_action: &str,
        completion_criterion: &str,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO managed_projects (
                id, title, goal, status, token_budget, tokens_spent,
                motivation, self_selected, next_action, completion_criterion,
                evidence_refs_json, approval_ids_json, created_at, updated_at
             ) VALUES (?1, ?2, ?3, 'active', ?4, 0, ?5, ?6, ?7, ?8, '[]', '[]', ?9, ?9)",
            params![
                proj_id.to_string(),
                interest.title,
                interest.rationale,
                token_budget,
                motivation,
                i32::from(self_selected),
                next_action,
                completion_criterion,
                now.to_rfc3339(),
            ],
        )?;

        for (idx, node) in nodes.iter().enumerate() {
            let dep_ids: Vec<String> = node
                .depends_on_indices
                .iter()
                .filter_map(|&pi| task_ids.get(pi).map(ToString::to_string))
                .collect();
            tx.execute(
                "INSERT INTO project_task_nodes (project_id, task_id, role, depends_on_json, ordinal)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    proj_id.to_string(),
                    task_ids[idx].to_string(),
                    node.role.as_str(),
                    serde_json::to_string(&dep_ids).unwrap_or_else(|_| "[]".into()),
                    idx,
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Execute the next ready task in `project_id` whose dependencies are all `Completed`,
    /// delegating to `BureauRuntime`, writing an inspectable artifact, and completing the
    /// project when all tasks finish.
    pub async fn step_project(
        &self,
        project_id: RecordId,
        now: DateTime<Utc>,
        cancel_rx: watch::Receiver<bool>,
    ) -> Result<ProjectStatus> {
        let (title, status, budget, spent, expected_gen, nodes) =
            self.load_project_nodes(project_id)?;
        if status != ProjectStatus::Active {
            return Ok(status);
        }
        if spent >= budget {
            self.set_project_status_fenced(
                project_id,
                expected_gen,
                ProjectStatus::Abandoned,
                now,
            )?;
            return Ok(ProjectStatus::Abandoned);
        }

        let (ready_task, all_completed) = self.find_ready_task(&nodes)?;

        if all_completed {
            self.set_project_status_fenced(
                project_id,
                expected_gen,
                ProjectStatus::Completed,
                now,
            )?;
            return Ok(ProjectStatus::Completed);
        }

        let Some((task_id, role, task, existing_bureau_task_id)) = ready_task else {
            self.set_project_status_fenced(
                project_id,
                expected_gen,
                ProjectStatus::Suspended,
                now,
            )?;
            return Ok(ProjectStatus::Suspended);
        };

        self.execute_ready_task(
            project_id,
            expected_gen,
            &title,
            task_id,
            role,
            &task,
            existing_bureau_task_id,
            now,
            cancel_rx,
        )
        .await?;

        // Re-check if all tasks are now completed without overriding a concurrent stop/gen change.
        if self.complete_project_if_all_tasks_done(project_id, expected_gen, now)? {
            return Ok(ProjectStatus::Completed);
        }

        let (_, updated_status, _, _, _, _) = self.load_project_nodes(project_id)?;
        Ok(updated_status)
    }

    fn complete_project_if_all_tasks_done(
        &self,
        project_id: RecordId,
        expected_gen: u64,
        now: DateTime<Utc>,
    ) -> Result<bool> {
        let (_, updated_status, _, _, updated_gen, updated_nodes) =
            self.load_project_nodes(project_id)?;
        if updated_status != ProjectStatus::Active || updated_gen != expected_gen {
            return Ok(false);
        }
        let now_done = updated_nodes.iter().all(|(tid, _, _, _)| {
            self.uto
                .get_task(*tid)
                .ok()
                .flatten()
                .is_some_and(|t| t.meta.status == RecordStatus::Completed)
        });
        if now_done {
            self.set_project_status_fenced(
                project_id,
                expected_gen,
                ProjectStatus::Completed,
                now,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Execute the next ready task synchronously using `AutonomyGovernor` for versioned
    /// artifact writes and `EvidenceVerifier::evaluate_completion` for completion predicates.
    #[allow(clippy::too_many_lines)]
    pub fn step_project_governed(
        &self,
        project_id: RecordId,
        governor: &AutonomyGovernor,
        now: DateTime<Utc>,
    ) -> Result<ManagedProject> {
        let (_title, status, budget, spent, expected_gen, nodes) =
            self.load_project_nodes(project_id)?;
        if status != ProjectStatus::Active {
            return self.get_project(project_id);
        }
        if spent >= budget {
            self.set_project_status_fenced(
                project_id,
                expected_gen,
                ProjectStatus::Abandoned,
                now,
            )?;
            return self.get_project(project_id);
        }

        let (ready_task, all_completed) = self.find_ready_task(&nodes)?;
        if all_completed {
            self.set_project_status_fenced(
                project_id,
                expected_gen,
                ProjectStatus::Completed,
                now,
            )?;
            return self.get_project(project_id);
        }

        let Some((task_id, _role, task, _bureau_task_id)) = ready_task else {
            self.set_project_status_fenced(
                project_id,
                expected_gen,
                ProjectStatus::Suspended,
                now,
            )?;
            return self.get_project(project_id);
        };

        let action_id = self.begin_ledger_entry(
            project_id,
            task_id,
            expected_gen,
            "governed_step",
            None,
            now,
        )?;
        let filename = safe_artifact_filename(&task.title, task_id);
        let content = format!(
            "# {}\n\nRecorded: {}\n\n{}\n",
            task.title,
            now.to_rfc3339(),
            task.description.as_deref().unwrap_or(&task.title)
        );
        let artifact_path = match self.write_governed_artifact(
            governor,
            project_id,
            &filename,
            content.as_bytes(),
            now,
        ) {
            Ok(path) => path,
            Err(err) => {
                let _ = self.finish_ledger_entry(
                    &action_id,
                    "failed",
                    Some(&err.to_string()),
                    None,
                    None,
                    now,
                );
                return Err(err);
            }
        };

        let (verified_ok, outcomes) =
            EvidenceVerifier::evaluate_completion(&[CompletionPredicate::ArtifactValid {
                claim: format!("Task '{}' produced governed artifact", task.title),
                path: artifact_path.clone(),
                min_bytes: 1,
                required_substrings: vec![task.title.clone()],
            }]);
        self.apply_verified_artifact_outcome(
            project_id,
            expected_gen,
            task_id,
            &task,
            &action_id,
            &artifact_path,
            verified_ok,
            &outcomes,
            None,
            now,
        )?;
        let completed_now =
            self.complete_project_if_all_tasks_done(project_id, expected_gen, now)?;
        let updated = self.get_project(project_id)?;
        if verified_ok {
            self.record_project_memory(
                MemoryClass::Semantic,
                project_id,
                format!(
                    "Project artifact verified for task '{}': {}",
                    task.title,
                    artifact_path.display()
                ),
                Some(format!("project:{project_id}:artifact:{task_id}")),
                VerificationStatus::Verified,
                1.0,
                now,
            );
        }
        if completed_now {
            self.record_project_memory(
                MemoryClass::ReflectiveProject,
                project_id,
                format!(
                    "Project completed: {} ({} artifacts)",
                    updated.title,
                    updated.artifact_paths.len()
                ),
                Some(format!("project:{project_id}:completed")),
                VerificationStatus::Verified,
                1.0,
                now,
            );
        }
        Ok(updated)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_project_memory(
        &self,
        memory_class: MemoryClass,
        project_id: RecordId,
        content: String,
        subject_key: Option<String>,
        verification_status: VerificationStatus,
        confidence: f64,
        now: DateTime<Utc>,
    ) {
        if let Some(ref mem) = self.memory {
            if let Err(err) = mem.write_record(NewMemory {
                memory_class,
                content,
                subject_key,
                actor: Actor::Clara,
                source_provenance: "project_manager".to_string(),
                untrusted_source: false,
                observed_at: now,
                valid_from: Some(now),
                valid_until: None,
                confidence,
                verification_status,
                access_class: AccessClass::Internal,
                project_id: Some(project_id),
                event_id: None,
                idempotency_key: None,
            }) {
                tracing::warn!(
                    project_id = %project_id,
                    error = %err,
                    "failed to persist project memory record"
                );
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn find_ready_task(
        &self,
        nodes: &[(RecordId, BureauRole, Vec<RecordId>, Option<RecordId>)],
    ) -> Result<(Option<(RecordId, BureauRole, Task, Option<RecordId>)>, bool)> {
        let mut ready_task: Option<(RecordId, BureauRole, Task, Option<RecordId>)> = None;
        let mut all_completed = true;

        for (task_id, role, dep_ids, bureau_task_id) in nodes {
            let task = self
                .uto
                .get_task(*task_id)?
                .ok_or_else(|| ProjectError::NotFound(task_id.to_string()))?;
            if task.meta.status == RecordStatus::Completed {
                continue;
            }
            all_completed = false;
            if task.meta.status != RecordStatus::Pending {
                continue;
            }
            let deps_done = dep_ids.iter().all(|did| {
                self.uto
                    .get_task(*did)
                    .ok()
                    .flatten()
                    .is_some_and(|t| t.meta.status == RecordStatus::Completed)
            });
            if deps_done {
                ready_task = Some((*task_id, *role, task, *bureau_task_id));
                break;
            }
        }

        Ok((ready_task, all_completed))
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_ready_task(
        &self,
        project_id: RecordId,
        expected_gen: u64,
        project_title: &str,
        task_id: RecordId,
        role: BureauRole,
        task: &Task,
        existing_bureau_task_id: Option<RecordId>,
        now: DateTime<Utc>,
        cancel_rx: watch::Receiver<bool>,
    ) -> Result<()> {
        self.ensure_active_generation(project_id, expected_gen)?;

        // Delegate to Bureau only if no active/pending Bureau task is already tracked for this node.
        let bureau_task_id = self.ensure_bureau_task_delegated(
            project_id,
            project_title,
            task_id,
            role,
            task,
            existing_bureau_task_id,
            now,
        )?;

        let action_id = self.begin_ledger_entry(
            project_id,
            task_id,
            expected_gen,
            "bureau_task_execution",
            Some(&bureau_task_id.to_string()),
            now,
        )?;

        let mut resolved = false;
        for _ in 0..64 {
            let Some(res) = self.bureau.process_next(cancel_rx.clone()).await? else {
                if let Err(err) = self.ensure_active_generation(project_id, expected_gen) {
                    let _ = self.finish_ledger_entry(
                        &action_id,
                        "failed",
                        Some("stale run_generation after empty Bureau poll"),
                        None,
                        None,
                        now,
                    );
                    return Err(err);
                }
                self.handle_empty_bureau_poll(
                    task_id,
                    bureau_task_id,
                    task.meta.revision,
                    &action_id,
                    now,
                )?;
                resolved = true;
                break;
            };
            if res.task_id != bureau_task_id {
                continue;
            }
            self.handle_bureau_task_result(
                project_id,
                expected_gen,
                task_id,
                task,
                &action_id,
                &res,
                now,
            )?;
            resolved = true;
            break;
        }
        if !resolved {
            self.handle_empty_bureau_poll(
                task_id,
                bureau_task_id,
                task.meta.revision,
                &action_id,
                now,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_bureau_task_delegated(
        &self,
        project_id: RecordId,
        project_title: &str,
        task_id: RecordId,
        role: BureauRole,
        task: &Task,
        existing_bureau_task_id: Option<RecordId>,
        now: DateTime<Utc>,
    ) -> Result<RecordId> {
        if let Some(bid) = existing_bureau_task_id {
            return Ok(bid);
        }
        let bid = RecordId::new();
        self.bureau.delegate(&BureauTaskSpec {
            id: bid,
            role,
            goal: format!("Project '{project_title}': {}", task.title),
            allowed_tools: vec![ToolCapability::ReadMemory],
            max_tokens: 256,
            deadline: now + Duration::minutes(15),
            parent_task_id: Some(project_id),
            max_retries: 1,
        })?;
        self.bureau.store().set_task_project(bid, project_id)?;
        self.set_node_bureau_task_id(task_id, Some(bid))?;
        Ok(bid)
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_bureau_task_result(
        &self,
        project_id: RecordId,
        expected_gen: u64,
        task_id: RecordId,
        task: &Task,
        action_id: &str,
        res: &clara_bureau::AgentResult,
        now: DateTime<Utc>,
    ) -> Result<()> {
        if let Err(err) = self.ensure_active_generation(project_id, expected_gen) {
            let _ = self.finish_ledger_entry(
                action_id,
                "failed",
                Some("stale run_generation after Bureau task execution"),
                None,
                None,
                now,
            );
            return Err(err);
        }
        self.add_tokens_spent(project_id, res.tokens_used as u64, now)?;
        self.set_node_bureau_task_id(task_id, None)?;
        if res.verified {
            let artifact_path =
                self.write_artifact(project_id, task_id, &task.title, &res.summary, now)?;
            let artifact_claim = EvidenceVerifier::verify_artifact_claim(
                &format!("Task '{}' artifact written", task.title),
                &format!("project:{project_id}/task:{task_id}"),
                "artifact_valid",
                &artifact_path,
                1,
                &[&task.title],
            );
            let (verified_ok, outcomes) =
                EvidenceVerifier::evaluate_completion(&[CompletionPredicate::CustomOutcome(
                    artifact_claim,
                )]);
            self.apply_verified_artifact_outcome(
                project_id,
                expected_gen,
                task_id,
                task,
                action_id,
                &artifact_path,
                verified_ok,
                &outcomes,
                Some(&res.summary),
                now,
            )?;
        } else {
            let current_rev = self
                .uto
                .get_task(task_id)?
                .map_or(task.meta.revision, |t| t.meta.revision);
            self.finish_ledger_entry(action_id, "failed", Some(&res.summary), None, None, now)?;
            self.uto.update_task(
                task_id,
                current_rev,
                &Actor::Clara,
                None,
                Some(RecordStatus::Suspended),
                Some("Bureau verification failed; task blocked"),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_verified_artifact_outcome(
        &self,
        project_id: RecordId,
        expected_gen: u64,
        task_id: RecordId,
        task: &Task,
        action_id: &str,
        artifact_path: &Path,
        verified_ok: bool,
        outcomes: &[clara_bureau::ClaimOutcome],
        summary_override: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let evidence_json = serde_json::to_string(outcomes).ok();
        let artifact_str = artifact_path.display().to_string();

        self.ensure_active_generation(project_id, expected_gen)?;

        let current_rev = self
            .uto
            .get_task(task_id)?
            .map_or(task.meta.revision, |t| t.meta.revision);
        if verified_ok {
            let summary = summary_override.map_or_else(
                || format!("Artifact verified at {artifact_str}"),
                str::to_string,
            );
            self.finish_ledger_entry(
                action_id,
                "completed",
                Some(&summary),
                evidence_json.as_deref(),
                Some(&artifact_str),
                now,
            )?;
            self.uto.update_task(
                task_id,
                current_rev,
                &Actor::Clara,
                None,
                Some(RecordStatus::Completed),
                Some("verified artifact completion"),
            )?;
        } else {
            self.finish_ledger_entry(
                action_id,
                "failed",
                Some("artifact completion predicate failed"),
                evidence_json.as_deref(),
                Some(&artifact_str),
                now,
            )?;
            self.uto.update_task(
                task_id,
                current_rev,
                &Actor::Clara,
                None,
                Some(RecordStatus::Suspended),
                Some("Artifact verification failed; task blocked"),
            )?;
        }
        Ok(())
    }

    fn handle_empty_bureau_poll(
        &self,
        task_id: RecordId,
        bureau_task_id: RecordId,
        fallback_revision: Revision,
        action_id: &str,
        now: DateTime<Utc>,
    ) -> Result<()> {
        match self.bureau.store().get_lifecycle(bureau_task_id)? {
            Some(AgentLifecycle::Completed) => {
                // Already completed concurrently; clear tracking and ensure UTO task is Completed.
                self.set_node_bureau_task_id(task_id, None)?;
                self.finish_ledger_entry(
                    action_id,
                    "completed",
                    Some("Bureau task already completed concurrently"),
                    None,
                    None,
                    now,
                )?;
                if let Some(current_task) = self.uto.get_task(task_id)? {
                    if current_task.meta.status != RecordStatus::Completed {
                        self.uto.update_task(
                            task_id,
                            current_task.meta.revision,
                            &Actor::Clara,
                            None,
                            Some(RecordStatus::Completed),
                            Some("Bureau task already completed concurrently"),
                        )?;
                    }
                }
            }
            Some(
                AgentLifecycle::Queued
                | AgentLifecycle::Running
                | AgentLifecycle::Verifying
                | AgentLifecycle::Recovering
                | AgentLifecycle::Created
                | AgentLifecycle::Validated
                | AgentLifecycle::AwaitingAuthorization,
            ) => {
                // Requeued for retry or still active; preserve bureau_task_id and UTO task status.
                self.finish_ledger_entry(
                    action_id,
                    "failed",
                    Some("Bureau task requeued or still active"),
                    None,
                    None,
                    now,
                )?;
            }
            Some(
                AgentLifecycle::Failed | AgentLifecycle::Cancelled | AgentLifecycle::Suspended,
            )
            | None => {
                let current_rev = self
                    .uto
                    .get_task(task_id)?
                    .map_or(fallback_revision, |t| t.meta.revision);
                self.set_node_bureau_task_id(task_id, None)?;
                self.finish_ledger_entry(
                    action_id,
                    "failed",
                    Some("Bureau returned no task result; task suspended"),
                    None,
                    None,
                    now,
                )?;
                self.uto.update_task(
                    task_id,
                    current_rev,
                    &Actor::Clara,
                    None,
                    Some(RecordStatus::Suspended),
                    Some("Bureau returned no task result; task suspended"),
                )?;
            }
        }
        Ok(())
    }

    fn write_artifact(
        &self,
        project_id: RecordId,
        task_id: RecordId,
        task_title: &str,
        content: &str,
        now: DateTime<Utc>,
    ) -> Result<PathBuf> {
        let proj_dir = self.artifacts_root.join(project_id.to_string());
        std::fs::create_dir_all(&proj_dir).map_err(|source| ClaraError::Io {
            path: proj_dir.display().to_string(),
            source,
        })?;
        let filename = safe_artifact_filename(task_title, task_id);
        let file_path = proj_dir.join(&filename);
        let body = format!(
            "# {task_title}\n\nRecorded: {}\n\n{content}\n",
            now.to_rfc3339()
        );
        let tmp_path = proj_dir.join(format!(".{filename}.{}.tmp", RecordId::new()));
        std::fs::write(&tmp_path, body).map_err(|source| ClaraError::Io {
            path: tmp_path.display().to_string(),
            source,
        })?;
        std::fs::rename(&tmp_path, &file_path).map_err(|source| {
            let _ = std::fs::remove_file(&tmp_path);
            ClaraError::Io {
                path: file_path.display().to_string(),
                source,
            }
        })?;

        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        record_artifact_path_in_tx(&tx, project_id, &file_path.display().to_string(), now)?;
        tx.commit()?;
        Ok(file_path)
    }

    /// List inspectable artifact paths created for `project_id`.
    pub fn list_artifacts(&self, project_id: RecordId) -> Result<Vec<PathBuf>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt =
            conn.prepare("SELECT path FROM project_artifacts WHERE project_id = ?1 LIMIT 1000")?;
        let rows = stmt
            .query_map(params![project_id.to_string()], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows.into_iter().map(PathBuf::from).collect())
    }

    /// List all managed projects with their task IDs, artifact paths, and governance metadata.
    pub fn list_projects(&self) -> Result<Vec<ManagedProject>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let base_rows = {
            let mut stmt = conn.prepare_cached(
                "SELECT id, title, goal, status, token_budget, tokens_spent,
                        motivation, self_selected, next_action, completion_criterion,
                        evidence_refs_json, approval_ids_json
                 FROM managed_projects
                 ORDER BY created_at ASC, rowid ASC
                 LIMIT 200",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, u64>(4)?,
                    r.get::<_, u64>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, i32>(7)?,
                    r.get::<_, String>(8)?,
                    r.get::<_, String>(9)?,
                    r.get::<_, String>(10)?,
                    r.get::<_, String>(11)?,
                ))
            })?;
            rows.collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut t_stmt = conn.prepare_cached(
            "SELECT task_id FROM project_task_nodes WHERE project_id = ?1 ORDER BY ordinal ASC LIMIT 1000",
        )?;
        let mut a_stmt = conn.prepare_cached(
            "SELECT path FROM project_artifacts WHERE project_id = ?1 ORDER BY id ASC LIMIT 1000",
        )?;

        let mut projects = Vec::with_capacity(base_rows.len());
        for (
            id_s,
            title,
            goal,
            status_s,
            token_budget,
            tokens_spent,
            motivation,
            self_selected_i,
            next_action,
            completion_criterion,
            evidence_json,
            approval_json,
        ) in base_rows
        {
            let id = RecordId(uuid::Uuid::parse_str(&id_s).unwrap_or_default());
            let status = ProjectStatus::from_db_str(&status_s).unwrap_or(ProjectStatus::Active);

            let task_ids = {
                let t_rows = t_stmt
                    .query_map(params![&id_s], |r| r.get::<_, String>(0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                t_rows
                    .into_iter()
                    .filter_map(|s| uuid::Uuid::parse_str(&s).ok().map(RecordId))
                    .collect()
            };

            let artifact_paths = {
                let a_rows = a_stmt
                    .query_map(params![&id_s], |r| r.get::<_, String>(0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                a_rows.into_iter().map(PathBuf::from).collect()
            };

            projects.push(ManagedProject {
                id,
                title,
                goal,
                status,
                token_budget,
                tokens_spent,
                task_ids,
                artifact_paths,
                motivation,
                self_selected: self_selected_i != 0,
                next_action,
                completion_criterion,
                evidence_refs: serde_json::from_str(&evidence_json).unwrap_or_default(),
                approval_ids: serde_json::from_str(&approval_json).unwrap_or_default(),
            });
        }
        Ok(projects)
    }

    /// Fetch a single managed project by ID.
    pub fn get_project(&self, project_id: RecordId) -> Result<ManagedProject> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id_s = project_id.to_string();
        let mut stmt = conn.prepare_cached(
            "SELECT title, goal, status, token_budget, tokens_spent,
                    motivation, self_selected, next_action, completion_criterion,
                    evidence_refs_json, approval_ids_json
             FROM managed_projects
             WHERE id = ?1",
        )?;
        let row = stmt
            .query_row(params![&id_s], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, u64>(3)?,
                    r.get::<_, u64>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, i32>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, String>(8)?,
                    r.get::<_, String>(9)?,
                    r.get::<_, String>(10)?,
                ))
            })
            .optional()?
            .ok_or_else(|| ProjectError::NotFound(id_s.clone()))?;

        let (
            title,
            goal,
            status_s,
            token_budget,
            tokens_spent,
            motivation,
            self_selected_i,
            next_action,
            completion_criterion,
            evidence_json,
            approval_json,
        ) = row;
        let status = ProjectStatus::from_db_str(&status_s).unwrap_or(ProjectStatus::Active);

        let task_ids = {
            let mut t_stmt = conn.prepare_cached(
                "SELECT task_id FROM project_task_nodes WHERE project_id = ?1 ORDER BY ordinal ASC LIMIT 1000",
            )?;
            let t_rows = t_stmt
                .query_map(params![&id_s], |r| r.get::<_, String>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            t_rows
                .into_iter()
                .filter_map(|s| uuid::Uuid::parse_str(&s).ok().map(RecordId))
                .collect()
        };

        let artifact_paths = {
            let mut a_stmt = conn.prepare_cached(
                "SELECT path FROM project_artifacts WHERE project_id = ?1 ORDER BY id ASC LIMIT 1000",
            )?;
            let a_rows = a_stmt
                .query_map(params![&id_s], |r| r.get::<_, String>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            a_rows.into_iter().map(PathBuf::from).collect()
        };

        Ok(ManagedProject {
            id: project_id,
            title,
            goal,
            status,
            token_budget,
            tokens_spent,
            task_ids,
            artifact_paths,
            motivation,
            self_selected: self_selected_i != 0,
            next_action,
            completion_criterion,
            evidence_refs: serde_json::from_str(&evidence_json).unwrap_or_default(),
            approval_ids: serde_json::from_str(&approval_json).unwrap_or_default(),
        })
    }

    /// Count currently active managed projects.
    pub fn count_active_projects(&self) -> Result<usize> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count: usize = conn.query_row(
            "SELECT COUNT(*) FROM managed_projects WHERE status = 'active'",
            [],
            |r| r.get(0),
        )?;
        Ok(count)
    }

    /// Stop a project by marking it `Stopped` while preserving all records, tasks, and artifacts.
    pub fn stop_project(&self, project_id: RecordId, now: DateTime<Utc>) -> Result<()> {
        self.stop_project_with_reason(project_id, &Actor::Clara, None, now)
            .map(|_| ())
    }

    /// Stop a project with an explicit actor and optional reason, incrementing `run_generation`
    /// to fence any in-flight callbacks, and cancelling open UTO and Bureau tasks while
    /// preserving all rows and artifacts.
    pub fn stop_project_with_reason(
        &self,
        project_id: RecordId,
        actor: &Actor,
        reason: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<u64> {
        let new_gen = {
            let mut conn = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let current_gen: Option<u64> = tx
                .query_row(
                    "SELECT run_generation FROM managed_projects WHERE id = ?1",
                    params![project_id.to_string()],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(gen_val) = current_gen else {
                return Err(ProjectError::NotFound(project_id.to_string()));
            };
            let next_gen = gen_val + 1;
            let now_str = now.to_rfc3339();
            tx.execute(
                "UPDATE managed_projects
                 SET status = ?1,
                     run_generation = ?2,
                     stopped_at = ?3,
                     stop_reason = ?4,
                     updated_at = ?3
                 WHERE id = ?5",
                params![
                    ProjectStatus::Stopped.as_str(),
                    next_gen,
                    now_str,
                    reason,
                    project_id.to_string(),
                ],
            )?;
            tx.commit()?;
            next_gen
        };

        match self.uto.stop_project(project_id, actor, now) {
            Ok(()) | Err(clara_uto::UtoError::NotFound(_)) => {}
            Err(err) => return Err(err.into()),
        }
        self.bureau.store().cancel_project_tasks(project_id, now)?;
        Ok(new_gen)
    }

    /// Explicitly resume a `Stopped` project back to `Active`, incrementing `run_generation`.
    pub fn resume_project(
        &self,
        project_id: RecordId,
        actor: &Actor,
        now: DateTime<Utc>,
    ) -> Result<u64> {
        let new_gen = {
            let mut conn = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let row: Option<(String, u64)> = tx
                .query_row(
                    "SELECT status, run_generation FROM managed_projects WHERE id = ?1",
                    params![project_id.to_string()],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            let Some((status_s, gen_val)) = row else {
                return Err(ProjectError::NotFound(project_id.to_string()));
            };
            if status_s != ProjectStatus::Stopped.as_str() {
                return Err(ProjectError::PolicyViolation(format!(
                    "project {project_id} cannot be resumed from status '{status_s}'"
                )));
            }
            let next_gen = gen_val + 1;
            tx.execute(
                "UPDATE managed_projects
                 SET status = ?1,
                     run_generation = ?2,
                     stopped_at = NULL,
                     stop_reason = NULL,
                     updated_at = ?3
                 WHERE id = ?4 AND status = 'stopped'",
                params![
                    ProjectStatus::Active.as_str(),
                    next_gen,
                    now.to_rfc3339(),
                    project_id.to_string(),
                ],
            )?;
            tx.commit()?;
            next_gen
        };

        match self.uto.resume_project(project_id, actor, now) {
            Ok(()) | Err(clara_uto::UtoError::NotFound(_)) => {}
            Err(err) => return Err(err.into()),
        }
        Ok(new_gen)
    }

    fn ensure_project_active(&self, project_id: RecordId) -> Result<u64> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let row: Option<(String, u64)> = tx
            .query_row(
                "SELECT status, run_generation FROM managed_projects WHERE id = ?1",
                params![project_id.to_string()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        match row {
            None => Err(ProjectError::NotFound(project_id.to_string())),
            Some((s, gen_val)) if s == "active" => Ok(gen_val),
            Some((other, _)) => Err(ProjectError::PolicyViolation(format!(
                "project {project_id} is not active (status: {other})"
            ))),
        }
    }

    fn ensure_active_generation(&self, project_id: RecordId, expected_gen: u64) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let row: Option<(String, u64)> = conn
            .query_row(
                "SELECT status, run_generation FROM managed_projects WHERE id = ?1",
                params![project_id.to_string()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        match row {
            None => Err(ProjectError::NotFound(project_id.to_string())),
            Some((s, g)) if s == "active" && g == expected_gen => Ok(()),
            Some((s, g)) => Err(ProjectError::PolicyViolation(format!(
                "fenced project {project_id}: expected active generation {expected_gen}, found status '{s}' generation {g}"
            ))),
        }
    }

    /// Write a governed, version-preserving project artifact and verify its completion
    /// through `AutonomyGovernor`.
    pub fn write_governed_artifact(
        &self,
        governor: &AutonomyGovernor,
        project_id: RecordId,
        filename: &str,
        content: &[u8],
        now: DateTime<Utc>,
    ) -> Result<PathBuf> {
        let clean_name = Path::new(filename)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty() && *s == filename && !s.contains(".."))
            .ok_or_else(|| {
                ProjectError::PolicyViolation(format!("invalid artifact filename '{filename}'"))
            })?;

        let expected_gen = self.ensure_project_active(project_id)?;

        let proj_dir = self.artifacts_root.join(project_id.to_string());
        let file_path = proj_dir.join(clean_name);

        let pre_decision = governor
            .evaluate(
                &EffectfulAction {
                    tool_name: "project_manager.write_governed_artifact".to_string(),
                    operation: ActionOperation::VersionedEdit {
                        target_id: file_path.display().to_string(),
                        prior_hash: None,
                    },
                    initiator: ActionInitiator::ProjectWorker,
                    capability_available: true,
                    explicit_grant: None,
                },
                now,
            )
            .map_err(|e| ProjectError::PolicyViolation(e.to_string()))?;
        if !matches!(pre_decision, GovernorDecision::Allow { .. }) {
            return Err(ProjectError::PolicyViolation(format!(
                "governor did not allow artifact write: {pre_decision:?}"
            )));
        }

        std::fs::create_dir_all(&proj_dir).map_err(|source| ClaraError::Io {
            path: proj_dir.display().to_string(),
            source,
        })?;

        let outcome = governor
            .versioned_write(&file_path, content, now)
            .map_err(|e| ProjectError::PolicyViolation(e.to_string()))?;

        let work = governor
            .create_work_record(
                &project_id.to_string(),
                &format!("Write artifact {clean_name}"),
                WorkStatus::Running,
                ProvenanceKind::Factual,
                now,
            )
            .map_err(|e| ProjectError::PolicyViolation(e.to_string()))?;

        let evidence = ExecutionEvidence {
            execution_id: format!("artifact-{project_id}-v{}", outcome.version),
            tool_name: "project_manager.write_governed_artifact".to_string(),
            observed_outcome: format!(
                "wrote {} bytes (v{}, sha256:{})",
                content.len(),
                outcome.version,
                outcome.content_hash
            ),
            artifact_ref: Some(outcome.active_path.display().to_string()),
            source_ref: None,
            verified: true,
            timestamp: now,
        };
        let (_work, decision) = governor
            .verify_completion(&work.id, &evidence)
            .map_err(|e| ProjectError::PolicyViolation(e.to_string()))?;
        if !matches!(decision, GovernorDecision::Allow { .. }) {
            return Err(ProjectError::PolicyViolation(format!(
                "governor did not allow artifact completion: {decision:?}"
            )));
        }

        let active_path_str = outcome.active_path.display().to_string();
        let new_ref = format!("{}@v{}", outcome.active_path.display(), outcome.version);
        self.record_governed_artifact_commit(
            project_id,
            expected_gen,
            &active_path_str,
            new_ref,
            now,
        )?;

        Ok(outcome.active_path)
    }

    fn record_governed_artifact_commit(
        &self,
        project_id: RecordId,
        expected_gen: u64,
        active_path_str: &str,
        new_ref: String,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let (status, run_gen, existing_evidence_json): (String, u64, String) = tx
            .query_row(
                "SELECT status, run_generation, evidence_refs_json FROM managed_projects WHERE id = ?1",
                params![project_id.to_string()],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?
            .ok_or_else(|| ProjectError::NotFound(project_id.to_string()))?;
        if status != "active" || run_gen != expected_gen {
            return Err(ProjectError::PolicyViolation(format!(
                "project {project_id} is fenced (status: {status}, generation: {run_gen}, expected: {expected_gen})"
            )));
        }
        let mut evidence_refs: Vec<String> =
            serde_json::from_str(&existing_evidence_json).unwrap_or_default();
        evidence_refs.push(new_ref);
        let updated_evidence_json =
            serde_json::to_string(&evidence_refs).unwrap_or_else(|_| "[]".into());

        record_artifact_path_in_tx(&tx, project_id, active_path_str, now)?;
        let updated = tx.execute(
            "UPDATE managed_projects
             SET evidence_refs_json = ?1, updated_at = ?2
             WHERE id = ?3 AND run_generation = ?4 AND status = 'active'",
            params![
                updated_evidence_json,
                now.to_rfc3339(),
                project_id.to_string(),
                expected_gen,
            ],
        )?;
        if updated == 0 {
            return Err(ProjectError::PolicyViolation(format!(
                "project {project_id} generation {expected_gen} became stale during artifact commit"
            )));
        }
        tx.commit()?;
        Ok(())
    }

    fn load_project_nodes(&self, project_id: RecordId) -> Result<ProjectNodesTuple> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let proj_row: Option<(String, String, u64, u64, u64)> = conn
            .query_row(
                "SELECT title, status, token_budget, tokens_spent, run_generation
                 FROM managed_projects WHERE id = ?1",
                params![project_id.to_string()],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;
        let Some((title, status_s, budget, spent, run_gen)) = proj_row else {
            return Err(ProjectError::NotFound(project_id.to_string()));
        };
        let status = ProjectStatus::from_db_str(&status_s).unwrap_or(ProjectStatus::Active);

        let mut stmt = conn.prepare(
            "SELECT task_id, role, depends_on_json, bureau_task_id FROM project_task_nodes
             WHERE project_id = ?1 ORDER BY ordinal ASC LIMIT 1000",
        )?;
        let node_rows = stmt
            .query_map(params![project_id.to_string()], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, Option<String>>(3)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let mut nodes = Vec::new();
        for (tid_s, role_s, deps_j, bid_opt) in node_rows {
            let tid = RecordId(uuid::Uuid::parse_str(&tid_s).unwrap_or_default());
            let role = BureauRole::from_db_str(&role_s).unwrap_or(BureauRole::Researcher);
            let dep_strs: Vec<String> = serde_json::from_str(&deps_j).unwrap_or_default();
            let deps = dep_strs
                .into_iter()
                .filter_map(|s| uuid::Uuid::parse_str(&s).ok().map(RecordId))
                .collect();
            let bureau_task_id = bid_opt.and_then(|s| uuid::Uuid::parse_str(&s).ok().map(RecordId));
            nodes.push((tid, role, deps, bureau_task_id));
        }

        Ok((title, status, budget, spent, run_gen, nodes))
    }

    fn set_node_bureau_task_id(
        &self,
        task_id: RecordId,
        bureau_task_id: Option<RecordId>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "UPDATE project_task_nodes SET bureau_task_id = ?1 WHERE task_id = ?2",
            params![bureau_task_id.map(|id| id.to_string()), task_id.to_string()],
        )?;
        Ok(())
    }

    fn set_project_status_fenced(
        &self,
        project_id: RecordId,
        expected_gen: u64,
        status: ProjectStatus,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let updated = conn.execute(
            "UPDATE managed_projects
             SET status = ?1, updated_at = ?2
             WHERE id = ?3 AND run_generation = ?4 AND status = 'active'",
            params![
                status.as_str(),
                now.to_rfc3339(),
                project_id.to_string(),
                expected_gen,
            ],
        )?;
        if updated == 0 {
            return Err(ProjectError::PolicyViolation(format!(
                "stale run_generation {expected_gen} for project {project_id}"
            )));
        }
        Ok(())
    }

    fn begin_ledger_entry(
        &self,
        project_id: RecordId,
        task_id: RecordId,
        run_generation: u64,
        action_kind: &str,
        input_ref: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<String> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prior_attempts: u64 = conn.query_row(
            "SELECT COUNT(*) FROM project_action_ledger WHERE project_id = ?1 AND task_id = ?2",
            params![project_id.to_string(), task_id.to_string()],
            |r| r.get(0),
        )?;
        let attempt = prior_attempts + 1;
        let action_id = RecordId::new().to_string();
        let idempotency_key = format!("{project_id}:{task_id}:{run_generation}:{attempt}");
        conn.execute(
            "INSERT INTO project_action_ledger (
                action_id, project_id, task_id, run_generation, attempt,
                idempotency_key, action_kind, status, input_ref, started_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'running', ?8, ?9)",
            params![
                action_id,
                project_id.to_string(),
                task_id.to_string(),
                run_generation,
                attempt,
                idempotency_key,
                action_kind,
                input_ref,
                now.to_rfc3339(),
            ],
        )?;
        Ok(action_id)
    }

    fn finish_ledger_entry(
        &self,
        action_id: &str,
        status: &str,
        outcome_summary: Option<&str>,
        evidence_json: Option<&str>,
        artifact_path: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "UPDATE project_action_ledger
             SET status = ?1,
                 outcome_summary = ?2,
                 evidence_json = ?3,
                 artifact_path = ?4,
                 ended_at = ?5
             WHERE action_id = ?6",
            params![
                status,
                outcome_summary,
                evidence_json,
                artifact_path,
                now.to_rfc3339(),
                action_id,
            ],
        )?;
        Ok(())
    }

    fn add_tokens_spent(
        &self,
        project_id: RecordId,
        tokens: u64,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "UPDATE managed_projects SET tokens_spent = tokens_spent + ?1, updated_at = ?2 WHERE id = ?3",
            params![tokens, now.to_rfc3339(), project_id.to_string()],
        )?;
        Ok(())
    }
}

fn safe_artifact_filename(task_title: &str, task_id: RecordId) -> String {
    let safe_name: String = task_title
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(40)
        .collect();
    let short_id: String = task_id
        .to_string()
        .chars()
        .filter(|c| *c != '-')
        .rev()
        .take(8)
        .collect();
    format!("{safe_name}_{short_id}.md")
}

fn record_artifact_path_in_tx(
    tx: &rusqlite::Transaction<'_>,
    project_id: RecordId,
    path: &str,
    now: DateTime<Utc>,
) -> Result<()> {
    let already_recorded: Option<i64> = tx
        .query_row(
            "SELECT id FROM project_artifacts WHERE project_id = ?1 AND path = ?2",
            params![project_id.to_string(), path],
            |r| r.get(0),
        )
        .optional()?;
    if already_recorded.is_none() {
        tx.execute(
            "INSERT INTO project_artifacts (project_id, path, created_at) VALUES (?1, ?2, ?3)",
            params![project_id.to_string(), path, now.to_rfc3339()],
        )?;
    }
    Ok(())
}

fn validate_task_dag(nodes: &[ProjectTaskNode]) -> Result<()> {
    for (idx, node) in nodes.iter().enumerate() {
        for &pred_idx in &node.depends_on_indices {
            if pred_idx >= nodes.len() {
                return Err(ProjectError::PolicyViolation(format!(
                    "task node {idx} depends on out-of-range index {pred_idx} (len {})",
                    nodes.len()
                )));
            }
            if pred_idx == idx {
                return Err(ProjectError::PolicyViolation(format!(
                    "task node {idx} cannot depend on itself"
                )));
            }
        }
    }

    // Iterative 3-color DFS cycle check: 0 = unvisited, 1 = visiting, 2 = visited.
    let mut state = vec![0u8; nodes.len()];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for start in 0..nodes.len() {
        if state[start] != 0 {
            continue;
        }
        state[start] = 1;
        stack.push((start, 0));
        while let Some((idx, edge_pos)) = stack.last_mut() {
            let cur_idx = *idx;
            let cur_edge = *edge_pos;
            if cur_edge < nodes[cur_idx].depends_on_indices.len() {
                *edge_pos += 1;
                let pred_idx = nodes[cur_idx].depends_on_indices[cur_edge];
                match state[pred_idx] {
                    1 => {
                        return Err(ProjectError::PolicyViolation(format!(
                            "cyclic task dependency detected between node {cur_idx} and node {pred_idx}"
                        )));
                    }
                    0 => {
                        state[pred_idx] = 1;
                        stack.push((pred_idx, 0));
                    }
                    _ => {}
                }
            } else {
                state[cur_idx] = 2;
                stack.pop();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clara_bureau::{AgentResult, BureauExecutor, BureauStore, StoredBureauTask};
    use clara_curiosity::CuriosityPolicy;
    use clara_memory::{LexicalHashEmbedder, MemoryEngine};
    use std::future::Future;
    use std::pin::Pin;
    use tempfile::TempDir;

    struct PassExecutor;
    impl BureauExecutor for PassExecutor {
        fn execute_task<'a>(
            &'a self,
            task: &'a StoredBureauTask,
            _tool_context: String,
            _cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = clara_bureau::Result<AgentResult>> + Send + 'a>> {
            Box::pin(async move {
                let s = format!("Completed {}", task.spec.goal);
                Ok(AgentResult {
                    task_id: task.spec.id,
                    role: task.spec.role,
                    summary: s.clone(),
                    findings: vec![s],
                    suggested_subtasks: Vec::new(),
                    tokens_used: 50,
                    verified: false,
                    critic_notes: None,
                })
            })
        }

        fn verify_result<'a>(
            &'a self,
            _task: &'a StoredBureauTask,
            _draft: &'a AgentResult,
            _cancel_rx: watch::Receiver<bool>,
        ) -> clara_bureau::bureau::VerifyFuture<'a> {
            Box::pin(async move { Ok((true, Some("PASS".into()))) })
        }
    }

    #[tokio::test]
    async fn executes_autonomous_project_dag_and_writes_inspectable_artifacts() {
        let tmp = TempDir::new().unwrap();
        let now = Utc::now();

        let mem = Arc::new(
            MemoryEngine::open(
                &tmp.path().join("mem.sqlite3"),
                Arc::new(LexicalHashEmbedder::default()),
            )
            .unwrap(),
        );
        let curiosity = CuriosityEngine::open(
            &tmp.path().join("curiosity.sqlite3"),
            mem.clone(),
            CuriosityPolicy::default(),
        )
        .unwrap();
        let interest = curiosity
            .propose_candidate(
                "Compare Rust async channels",
                "Evaluate bounded channel latency vs throughput.",
                vec!["rust".into(), "concurrency".into()],
                0.9,
                now,
            )
            .unwrap();

        let uto = Arc::new(TemporalStore::open(&tmp.path().join("uto.sqlite3")).unwrap());
        let bureau_store = Arc::new(BureauStore::open(&tmp.path().join("bureau.sqlite3")).unwrap());
        let bureau = Arc::new(BureauRuntime::new(
            bureau_store,
            mem,
            Arc::new(PassExecutor),
        ));

        let mgr = ProjectManager::open(
            &tmp.path().join("projects.sqlite3"),
            tmp.path().join("artifacts"),
            uto.clone(),
            bureau,
        )
        .unwrap();

        let proj = mgr
            .propose_from_interest(
                &curiosity,
                &interest,
                &[
                    ProjectTaskNode {
                        title: "Survey channel implementations".into(),
                        role: BureauRole::Researcher,
                        estimated_minutes: 20,
                        depends_on_indices: vec![],
                    },
                    ProjectTaskNode {
                        title: "Synthesize benchmark report".into(),
                        role: BureauRole::Engineer,
                        estimated_minutes: 30,
                        depends_on_indices: vec![0],
                    },
                ],
                1000,
                now,
            )
            .unwrap();

        let (_tx, rx) = watch::channel(false);
        // Step 1 completes task 0
        assert_eq!(
            mgr.step_project(proj.id, now, rx.clone()).await.unwrap(),
            ProjectStatus::Active
        );
        assert_eq!(
            uto.get_task(proj.task_ids[0]).unwrap().unwrap().meta.status,
            RecordStatus::Completed
        );
        assert_eq!(
            uto.get_task(proj.task_ids[1]).unwrap().unwrap().meta.status,
            RecordStatus::Pending
        );

        // Step 2 completes task 1 -> project Completed
        assert_eq!(
            mgr.step_project(proj.id, now, rx).await.unwrap(),
            ProjectStatus::Completed
        );
        let artifacts = mgr.list_artifacts(proj.id).unwrap();
        assert_eq!(artifacts.len(), 2);
        assert!(artifacts[0].exists() && artifacts[1].exists());
    }

    #[test]
    fn list_count_stop_and_governed_artifact_preserve_records() {
        let tmp = TempDir::new().unwrap();
        let now = Utc::now();

        let mem = Arc::new(
            MemoryEngine::open(
                &tmp.path().join("mem.sqlite3"),
                Arc::new(LexicalHashEmbedder::default()),
            )
            .unwrap(),
        );
        let curiosity = CuriosityEngine::open(
            &tmp.path().join("curiosity.sqlite3"),
            mem.clone(),
            CuriosityPolicy::default(),
        )
        .unwrap();
        let interest = curiosity
            .propose_candidate(
                "Governed Artifact Test",
                "Verify versioned artifact writes and project stop semantics.",
                vec!["governance".into()],
                0.85,
                now,
            )
            .unwrap();

        let uto = Arc::new(TemporalStore::open(&tmp.path().join("uto.sqlite3")).unwrap());
        let bureau_store = Arc::new(BureauStore::open(&tmp.path().join("bureau.sqlite3")).unwrap());
        let bureau = Arc::new(BureauRuntime::new(
            bureau_store,
            mem,
            Arc::new(PassExecutor),
        ));
        let mgr = ProjectManager::open(
            &tmp.path().join("projects.sqlite3"),
            tmp.path().join("artifacts"),
            uto,
            bureau,
        )
        .unwrap();

        let proj = mgr
            .propose_from_interest(
                &curiosity,
                &interest,
                &[ProjectTaskNode {
                    title: "Draft design".into(),
                    role: BureauRole::Researcher,
                    estimated_minutes: 15,
                    depends_on_indices: vec![],
                }],
                500,
                now,
            )
            .unwrap();

        assert_eq!(mgr.count_active_projects().unwrap(), 1);
        let listed = mgr.list_projects().unwrap();
        assert_eq!(listed.len(), 1);
        assert!(listed[0].self_selected);
        assert_eq!(listed[0].next_action, "Draft design");

        let gov_store = Arc::new(
            clara_governor::GovernorStore::open(&tmp.path().join("governor.sqlite3")).unwrap(),
        );
        let gov = AutonomyGovernor::new(gov_store);

        // Reject path traversal
        assert!(mgr
            .write_governed_artifact(&gov, proj.id, "../escape.md", b"bad", now)
            .is_err());

        let path1 = mgr
            .write_governed_artifact(&gov, proj.id, "notes.md", b"v1 content", now)
            .unwrap();
        let path2 = mgr
            .write_governed_artifact(&gov, proj.id, "notes.md", b"v2 content", now)
            .unwrap();
        assert_eq!(path1, path2);
        assert_eq!(std::fs::read(&path2).unwrap(), b"v2 content");

        // Stop project marks Stopped while keeping records & artifacts
        mgr.stop_project(proj.id, now).unwrap();
        assert_eq!(mgr.count_active_projects().unwrap(), 0);
        let after_stop = mgr.list_projects().unwrap();
        assert_eq!(after_stop.len(), 1);
        assert_eq!(after_stop[0].status, ProjectStatus::Stopped);
        assert_eq!(after_stop[0].artifact_paths.len(), 1);
        assert_eq!(after_stop[0].evidence_refs.len(), 2);
        assert!(path2.exists());
    }

    #[test]
    fn migrates_legacy_managed_projects_schema_safely() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("legacy_projects.sqlite3");
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE managed_projects (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    token_budget INTEGER NOT NULL,
                    tokens_spent INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO managed_projects (id, title, goal, status, token_budget, tokens_spent, created_at, updated_at)
                VALUES ('01936b3b-0000-7000-8000-000000000001', 'Legacy', 'Legacy goal', 'active', 100, 10, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');",
            )
            .unwrap();
        }

        let mem = Arc::new(
            MemoryEngine::open(
                &tmp.path().join("mem.sqlite3"),
                Arc::new(LexicalHashEmbedder::default()),
            )
            .unwrap(),
        );
        let uto = Arc::new(TemporalStore::open(&tmp.path().join("uto.sqlite3")).unwrap());
        let bureau_store = Arc::new(BureauStore::open(&tmp.path().join("bureau.sqlite3")).unwrap());
        let bureau = Arc::new(BureauRuntime::new(
            bureau_store,
            mem,
            Arc::new(PassExecutor),
        ));

        let mgr =
            ProjectManager::open(&db_path, tmp.path().join("artifacts"), uto, bureau).unwrap();
        let projects = mgr.list_projects().unwrap();
        assert_eq!(projects.len(), 1);
        assert_eq!(projects[0].title, "Legacy");
        assert_eq!(mgr.count_active_projects().unwrap(), 1);
    }

    struct FailVerifyExecutor;
    impl BureauExecutor for FailVerifyExecutor {
        fn execute_task<'a>(
            &'a self,
            task: &'a StoredBureauTask,
            _tool_context: String,
            _cancel: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = clara_bureau::Result<AgentResult>> + Send + 'a>> {
            Box::pin(async move {
                Ok(AgentResult {
                    task_id: task.spec.id,
                    role: task.spec.role,
                    summary: "unverified draft".to_string(),
                    findings: vec![],
                    suggested_subtasks: vec![],
                    tokens_used: 5,
                    verified: false,
                    critic_notes: None,
                })
            })
        }

        fn verify_result<'a>(
            &'a self,
            _task: &'a StoredBureauTask,
            _result: &'a AgentResult,
            _cancel: watch::Receiver<bool>,
        ) -> clara_bureau::bureau::VerifyFuture<'a> {
            Box::pin(async move { Ok((false, Some("rejected".into()))) })
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn rejects_out_of_range_dep_preserves_same_prefix_artifacts_and_blocks_failed_verify() {
        let tmp = TempDir::new().unwrap();
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let curiosity =
            CuriosityEngine::open_in_memory(mem.clone(), CuriosityPolicy::default()).unwrap();
        let now = Utc::now();
        let interest = curiosity
            .propose_candidate(
                "Prefix & Dep Test",
                "Verify dependency bounds and artifact collision avoidance",
                vec!["rust".into()],
                0.8,
                now,
            )
            .unwrap();

        let uto = Arc::new(TemporalStore::open_in_memory().unwrap());
        let bureau_store = Arc::new(BureauStore::open_in_memory().unwrap());
        let bureau = Arc::new(BureauRuntime::new(
            bureau_store.clone(),
            mem.clone(),
            Arc::new(PassExecutor),
        ));
        let mgr = ProjectManager::open(
            &tmp.path().join("proj.sqlite3"),
            tmp.path().join("artifacts"),
            uto.clone(),
            bureau.clone(),
        )
        .unwrap();

        // 1. Out-of-range dependency index returns PolicyViolation.
        let bad_nodes = vec![ProjectTaskNode {
            title: "Task 0".into(),
            role: BureauRole::Researcher,
            estimated_minutes: 10,
            depends_on_indices: vec![99],
        }];
        let err = mgr
            .propose_from_interest(&curiosity, &interest, &bad_nodes, 1000, now)
            .unwrap_err();
        assert!(matches!(err, ProjectError::PolicyViolation(_)));

        // 2. Two tasks sharing the same 40-char prefix produce distinct artifact files.
        let prefix = "A_very_long_identical_task_title_prefix_"; // 40 chars
        let nodes = vec![
            ProjectTaskNode {
                title: format!("{prefix}part_one"),
                role: BureauRole::Researcher,
                estimated_minutes: 10,
                depends_on_indices: vec![],
            },
            ProjectTaskNode {
                title: format!("{prefix}part_two"),
                role: BureauRole::Researcher,
                estimated_minutes: 10,
                depends_on_indices: vec![0],
            },
        ];
        let proj = mgr
            .propose_from_interest(&curiosity, &interest, &nodes, 1000, now)
            .unwrap();

        // Enqueue an unrelated Bureau task ahead of step_project.
        let unrelated_id = RecordId::new();
        bureau
            .delegate(&BureauTaskSpec {
                id: unrelated_id,
                role: BureauRole::Researcher,
                goal: "unrelated queued task".into(),
                allowed_tools: vec![],
                max_tokens: 64,
                deadline: now + Duration::minutes(15),
                parent_task_id: None,
                max_retries: 0,
            })
            .unwrap();

        let (_tx, rx) = watch::channel(false);
        assert_eq!(
            mgr.step_project(proj.id, now, rx.clone()).await.unwrap(),
            ProjectStatus::Active
        );
        assert_eq!(
            mgr.step_project(proj.id, now, rx).await.unwrap(),
            ProjectStatus::Completed
        );
        let artifacts = mgr.list_artifacts(proj.id).unwrap();
        assert_eq!(artifacts.len(), 2);
        assert_ne!(artifacts[0], artifacts[1]);

        // 3. Verification failure does not infinitely re-delegate.
        let fail_store = Arc::new(BureauStore::open_in_memory().unwrap());
        let fail_bureau = Arc::new(BureauRuntime::new(
            fail_store.clone(),
            mem,
            Arc::new(FailVerifyExecutor),
        ));
        let fail_uto = Arc::new(TemporalStore::open_in_memory().unwrap());
        let fail_mgr = ProjectManager::open(
            &tmp.path().join("fail_proj.sqlite3"),
            tmp.path().join("fail_artifacts"),
            fail_uto.clone(),
            fail_bureau,
        )
        .unwrap();
        let interest2 = curiosity
            .propose_candidate("Fail Verify", "Check no infinite loop", vec![], 0.5, now)
            .unwrap();
        let fail_proj = fail_mgr
            .propose_from_interest(
                &curiosity,
                &interest2,
                &[ProjectTaskNode {
                    title: "Doomed task".into(),
                    role: BureauRole::Researcher,
                    estimated_minutes: 5,
                    depends_on_indices: vec![],
                }],
                1000,
                now,
            )
            .unwrap();
        let (_tx2, rx2) = watch::channel(false);
        // Attempt 1: requeued (Ok(None)), bureau_task_id preserved and UTO task stays Pending.
        assert_eq!(
            fail_mgr
                .step_project(fail_proj.id, now, rx2.clone())
                .await
                .unwrap(),
            ProjectStatus::Active
        );
        let task_after_attempt_1 = fail_uto.get_task(fail_proj.task_ids[0]).unwrap().unwrap();
        assert_eq!(task_after_attempt_1.meta.status, RecordStatus::Pending);
        let (_, _, _, _, _, nodes_after_attempt_1) =
            fail_mgr.load_project_nodes(fail_proj.id).unwrap();
        assert!(nodes_after_attempt_1[0].3.is_some());

        // Attempt 2: fails verification, clears bureau_task_id and marks UTO task Suspended.
        fail_mgr
            .step_project(fail_proj.id, now, rx2.clone())
            .await
            .unwrap();
        let task = fail_uto.get_task(fail_proj.task_ids[0]).unwrap().unwrap();
        assert_eq!(task.meta.status, RecordStatus::Suspended);
        let (_, _, _, _, _, nodes_after_attempt_2) =
            fail_mgr.load_project_nodes(fail_proj.id).unwrap();
        assert!(nodes_after_attempt_2[0].3.is_none());
        // Subsequent step_project does not re-delegate.
        let spent_before = fail_mgr.list_projects().unwrap()[0].tokens_spent;
        fail_mgr.step_project(fail_proj.id, now, rx2).await.unwrap();
        let spent_after = fail_mgr.list_projects().unwrap()[0].tokens_spent;
        assert_eq!(spent_before, spent_after);
    }

    #[test]
    fn rejects_cyclic_dag_rolls_back_failed_promotion_and_blocks_inactive_governed_write() {
        let tmp = TempDir::new().unwrap();
        let now = Utc::now();
        let uto = Arc::new(TemporalStore::open_in_memory().unwrap());
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let bureau_store = Arc::new(BureauStore::open_in_memory().unwrap());
        let bureau = Arc::new(BureauRuntime::new(
            bureau_store,
            mem.clone(),
            Arc::new(PassExecutor),
        ));
        let mgr = ProjectManager::open(
            &tmp.path().join("proj.sqlite3"),
            tmp.path().join("artifacts"),
            uto.clone(),
            bureau,
        )
        .unwrap();

        let curiosity = CuriosityEngine::open_in_memory(mem, CuriosityPolicy::default()).unwrap();
        let interest = curiosity
            .propose_candidate(
                "Cycle Check",
                "Verify DAG cycle rejection",
                vec![],
                0.8,
                now,
            )
            .unwrap();

        // 1. Self-loop and 2-node cycle are rejected without mutating UTO or project store.
        let self_loop = vec![ProjectTaskNode {
            title: "Self".into(),
            role: BureauRole::Researcher,
            estimated_minutes: 5,
            depends_on_indices: vec![0],
        }];
        let err = mgr
            .propose_from_interest(&curiosity, &interest, &self_loop, 500, now)
            .unwrap_err();
        assert!(matches!(err, ProjectError::PolicyViolation(_)));

        let two_cycle = vec![
            ProjectTaskNode {
                title: "A".into(),
                role: BureauRole::Researcher,
                estimated_minutes: 5,
                depends_on_indices: vec![1],
            },
            ProjectTaskNode {
                title: "B".into(),
                role: BureauRole::Researcher,
                estimated_minutes: 5,
                depends_on_indices: vec![0],
            },
        ];
        let err = mgr
            .propose_from_interest(&curiosity, &interest, &two_cycle, 500, now)
            .unwrap_err();
        assert!(matches!(err, ProjectError::PolicyViolation(_)));
        assert!(mgr.list_projects().unwrap().is_empty());
        assert!(uto.list_projects().unwrap().is_empty());

        // 2. If curiosity.mark_promoted fails, UTO project and persisted project are rolled back.
        let mut phantom_interest = interest.clone();
        phantom_interest.id = RecordId::new();
        let valid_nodes = vec![ProjectTaskNode {
            title: "Valid".into(),
            role: BureauRole::Researcher,
            estimated_minutes: 5,
            depends_on_indices: vec![],
        }];
        assert!(mgr
            .propose_from_interest(&curiosity, &phantom_interest, &valid_nodes, 500, now)
            .is_err());
        assert!(mgr.list_projects().unwrap().is_empty());
        assert!(uto.list_projects().unwrap().is_empty());

        // 3. write_governed_artifact rejects non-active projects before touching disk.
        let proj = mgr
            .propose_from_interest(&curiosity, &interest, &valid_nodes, 500, now)
            .unwrap();
        mgr.stop_project(proj.id, now).unwrap();

        let gov_store = Arc::new(clara_governor::GovernorStore::open_in_memory().unwrap());
        let gov = AutonomyGovernor::new(gov_store);
        let err = mgr
            .write_governed_artifact(&gov, proj.id, "blocked.md", b"should not exist", now)
            .unwrap_err();
        assert!(matches!(err, ProjectError::PolicyViolation(_)));
        assert!(!tmp
            .path()
            .join("artifacts")
            .join(proj.id.to_string())
            .join("blocked.md")
            .exists());
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn stop_project_preserves_records_cancels_tasks_survives_reopen_and_resume_restores_active(
    ) {
        let tmp = TempDir::new().unwrap();
        let now = Utc::now();

        let mem_path = tmp.path().join("mem.sqlite3");
        let uto_path = tmp.path().join("uto.sqlite3");
        let bureau_path = tmp.path().join("bureau.sqlite3");
        let proj_path = tmp.path().join("projects.sqlite3");
        let artifacts_dir = tmp.path().join("artifacts");

        let mem = Arc::new(
            MemoryEngine::open(&mem_path, Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let curiosity = CuriosityEngine::open(
            &tmp.path().join("curiosity.sqlite3"),
            mem.clone(),
            CuriosityPolicy::default(),
        )
        .unwrap();
        let interest = curiosity
            .propose_candidate(
                "Stop Preservation Test",
                "Ensure stop preserves all project, task, artifact, and ledger data.",
                vec!["durability".into()],
                0.9,
                now,
            )
            .unwrap();

        let uto = Arc::new(TemporalStore::open(&uto_path).unwrap());
        let bureau_store = Arc::new(BureauStore::open(&bureau_path).unwrap());
        let bureau = Arc::new(BureauRuntime::new(
            bureau_store.clone(),
            mem.clone(),
            Arc::new(PassExecutor),
        ));
        let mgr = ProjectManager::open(
            &proj_path,
            artifacts_dir.clone(),
            uto.clone(),
            bureau.clone(),
        )
        .unwrap();

        let proj = mgr
            .propose_from_interest(
                &curiosity,
                &interest,
                &[
                    ProjectTaskNode {
                        title: "First phase".into(),
                        role: BureauRole::Researcher,
                        estimated_minutes: 10,
                        depends_on_indices: vec![],
                    },
                    ProjectTaskNode {
                        title: "Second phase".into(),
                        role: BureauRole::Engineer,
                        estimated_minutes: 20,
                        depends_on_indices: vec![0],
                    },
                ],
                1000,
                now,
            )
            .unwrap();

        let (_tx, rx) = watch::channel(false);
        assert_eq!(
            mgr.step_project(proj.id, now, rx).await.unwrap(),
            ProjectStatus::Active
        );

        // Enqueue an open Bureau task associated with this project so stop_project cancels it.
        let open_bureau_id = RecordId::new();
        bureau
            .delegate(&BureauTaskSpec {
                id: open_bureau_id,
                role: BureauRole::Engineer,
                goal: "Open task for stop test".into(),
                allowed_tools: vec![],
                max_tokens: 128,
                deadline: now + Duration::minutes(15),
                parent_task_id: Some(proj.id),
                max_retries: 0,
            })
            .unwrap();
        bureau_store
            .set_task_project(open_bureau_id, proj.id)
            .unwrap();

        let stop_gen = mgr
            .stop_project_with_reason(proj.id, &Actor::Clara, Some("user requested stop"), now)
            .unwrap();
        assert_eq!(stop_gen, 2);

        // Bureau open task was failed/cancelled without deleting its row.
        assert_eq!(
            bureau_store.get_lifecycle(open_bureau_id).unwrap(),
            Some(AgentLifecycle::Failed)
        );
        // UTO project and tasks preserved; open task cancelled, completed task preserved.
        assert_eq!(
            uto.list_projects()
                .unwrap()
                .into_iter()
                .find(|p| p.meta.id == proj.id)
                .unwrap()
                .meta
                .status,
            RecordStatus::Cancelled
        );
        assert_eq!(
            uto.get_task(proj.task_ids[0]).unwrap().unwrap().meta.status,
            RecordStatus::Completed
        );
        assert_eq!(
            uto.get_task(proj.task_ids[1]).unwrap().unwrap().meta.status,
            RecordStatus::Cancelled
        );

        // Verify ledger and managed_projects columns directly in SQLite.
        {
            let conn = mgr.conn.lock().unwrap();
            let (status_s, gen_val, stopped_at, stop_reason): (
                String,
                u64,
                Option<String>,
                Option<String>,
            ) = conn
                .query_row(
                    "SELECT status, run_generation, stopped_at, stop_reason
                     FROM managed_projects WHERE id = ?1",
                    params![proj.id.to_string()],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                )
                .unwrap();
            assert_eq!(status_s, "stopped");
            assert_eq!(gen_val, 2);
            assert!(stopped_at.is_some());
            assert_eq!(stop_reason.as_deref(), Some("user requested stop"));

            let node_count: usize = conn
                .query_row(
                    "SELECT COUNT(*) FROM project_task_nodes WHERE project_id = ?1",
                    params![proj.id.to_string()],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(node_count, 2);

            let ledger_count: usize = conn
                .query_row(
                    "SELECT COUNT(*) FROM project_action_ledger WHERE project_id = ?1 AND status = 'completed'",
                    params![proj.id.to_string()],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(ledger_count, 1);
        }

        // Reopen ProjectManager from disk and verify Stopped state + artifacts + tasks survive.
        drop(mgr);
        drop(bureau);
        drop(bureau_store);
        drop(uto);

        let uto2 = Arc::new(TemporalStore::open(&uto_path).unwrap());
        let bureau_store2 = Arc::new(BureauStore::open(&bureau_path).unwrap());
        let bureau2 = Arc::new(BureauRuntime::new(
            bureau_store2,
            mem,
            Arc::new(PassExecutor),
        ));
        let mgr2 = ProjectManager::open(&proj_path, artifacts_dir, uto2.clone(), bureau2).unwrap();

        let loaded = mgr2.get_project(proj.id).unwrap();
        assert_eq!(loaded.status, ProjectStatus::Stopped);
        assert_eq!(loaded.task_ids.len(), 2);
        assert_eq!(loaded.artifact_paths.len(), 1);
        assert!(loaded.artifact_paths[0].exists());

        // Resume explicitly restores Active and increments run_generation.
        let resume_gen = mgr2.resume_project(proj.id, &Actor::Clara, now).unwrap();
        assert_eq!(resume_gen, 3);
        assert_eq!(
            mgr2.get_project(proj.id).unwrap().status,
            ProjectStatus::Active
        );
        assert_eq!(
            uto2.list_projects()
                .unwrap()
                .into_iter()
                .find(|p| p.meta.id == proj.id)
                .unwrap()
                .meta
                .status,
            RecordStatus::InProgress
        );
    }

    type StopTarget = Arc<std::sync::Mutex<Option<(Arc<ProjectManager>, RecordId)>>>;

    struct SharedStopExecutor(StopTarget);

    impl BureauExecutor for SharedStopExecutor {
        fn execute_task<'a>(
            &'a self,
            task: &'a StoredBureauTask,
            _tool_context: String,
            _cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = clara_bureau::Result<AgentResult>> + Send + 'a>> {
            Box::pin(async move {
                if let Some((mgr, pid)) = self.0.lock().unwrap().clone() {
                    let _ = mgr.stop_project_with_reason(
                        pid,
                        &Actor::Clara,
                        Some("concurrent stop"),
                        Utc::now(),
                    );
                }
                Ok(AgentResult {
                    task_id: task.spec.id,
                    role: task.spec.role,
                    summary: "Late result".into(),
                    findings: vec![],
                    suggested_subtasks: Vec::new(),
                    tokens_used: 15,
                    verified: false,
                    critic_notes: None,
                })
            })
        }

        fn verify_result<'a>(
            &'a self,
            _task: &'a StoredBureauTask,
            _draft: &'a AgentResult,
            _cancel_rx: watch::Receiver<bool>,
        ) -> clara_bureau::bureau::VerifyFuture<'a> {
            Box::pin(async move { Ok((true, Some("PASS".into()))) })
        }
    }

    #[tokio::test]
    async fn fencing_prevents_stale_run_generation_from_overwriting_stopped_project() {
        let tmp = TempDir::new().unwrap();
        let now = Utc::now();
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let curiosity =
            CuriosityEngine::open_in_memory(mem.clone(), CuriosityPolicy::default()).unwrap();
        let interest = curiosity
            .propose_candidate(
                "Fencing Test",
                "Ensure stale run_generation cannot overwrite Stopped.",
                vec!["fencing".into()],
                0.9,
                now,
            )
            .unwrap();

        let uto = Arc::new(TemporalStore::open_in_memory().unwrap());
        let bureau_store = Arc::new(BureauStore::open_in_memory().unwrap());

        let target_slot: StopTarget = Arc::new(std::sync::Mutex::new(None));
        let bureau = Arc::new(BureauRuntime::new(
            bureau_store,
            mem,
            Arc::new(SharedStopExecutor(target_slot.clone())),
        ));
        let mgr = Arc::new(
            ProjectManager::open(
                &tmp.path().join("fencing.sqlite3"),
                tmp.path().join("artifacts"),
                uto,
                bureau,
            )
            .unwrap(),
        );

        let proj = mgr
            .propose_from_interest(
                &curiosity,
                &interest,
                &[ProjectTaskNode {
                    title: "Fenced task".into(),
                    role: BureauRole::Researcher,
                    estimated_minutes: 5,
                    depends_on_indices: vec![],
                }],
                500,
                now,
            )
            .unwrap();
        *target_slot.lock().unwrap() = Some((mgr.clone(), proj.id));

        let (_tx, rx) = watch::channel(false);
        let step_err = mgr.step_project(proj.id, now, rx).await.unwrap_err();
        assert!(matches!(
            step_err,
            ProjectError::PolicyViolation(_) | ProjectError::Bureau(_)
        ));
        assert_eq!(
            mgr.get_project(proj.id).unwrap().status,
            ProjectStatus::Stopped
        );

        // Stale run_generation (1) cannot commit governed artifact or mark project Completed.
        let commit_err = mgr
            .record_governed_artifact_commit(proj.id, 1, "/tmp/stale.md", "stale@v1".into(), now)
            .unwrap_err();
        assert!(matches!(commit_err, ProjectError::PolicyViolation(_)));

        let status_err = mgr
            .set_project_status_fenced(proj.id, 1, ProjectStatus::Completed, now)
            .unwrap_err();
        assert!(matches!(status_err, ProjectError::PolicyViolation(_)));
        assert_eq!(
            mgr.get_project(proj.id).unwrap().status,
            ProjectStatus::Stopped
        );
    }

    #[test]
    fn step_project_governed_writes_artifact_and_verifies_completion_predicate() {
        let tmp = TempDir::new().unwrap();
        let now = Utc::now();
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let curiosity =
            CuriosityEngine::open_in_memory(mem.clone(), CuriosityPolicy::default()).unwrap();
        let interest = curiosity
            .propose_candidate(
                "Governed Step Test",
                "Verify step_project_governed writes artifact and evaluates completion.",
                vec!["governance".into()],
                0.8,
                now,
            )
            .unwrap();
        let uto = Arc::new(TemporalStore::open_in_memory().unwrap());
        let bureau_store = Arc::new(BureauStore::open_in_memory().unwrap());
        let bureau = Arc::new(BureauRuntime::new(
            bureau_store,
            mem,
            Arc::new(PassExecutor),
        ));
        let mgr = ProjectManager::open(
            &tmp.path().join("gov_step.sqlite3"),
            tmp.path().join("artifacts"),
            uto,
            bureau,
        )
        .unwrap();

        let proj = mgr
            .propose_from_interest(
                &curiosity,
                &interest,
                &[ProjectTaskNode {
                    title: "Governed deliverable".into(),
                    role: BureauRole::Engineer,
                    estimated_minutes: 10,
                    depends_on_indices: vec![],
                }],
                500,
                now,
            )
            .unwrap();

        let gov_store = Arc::new(clara_governor::GovernorStore::open_in_memory().unwrap());
        let gov = AutonomyGovernor::new(gov_store);
        let updated = mgr.step_project_governed(proj.id, &gov, now).unwrap();
        assert_eq!(updated.status, ProjectStatus::Completed);
        assert_eq!(updated.artifact_paths.len(), 1);
        assert_eq!(updated.evidence_refs.len(), 1);
        assert!(updated.artifact_paths[0].exists());
    }

    #[test]
    fn with_memory_persists_project_proposal_and_artifact_records() {
        let tmp = TempDir::new().unwrap();
        let now = Utc::now();
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let curiosity =
            CuriosityEngine::open_in_memory(mem.clone(), CuriosityPolicy::default()).unwrap();
        let interest = curiosity
            .propose_candidate(
                "Memory Integration Project",
                "Verify ProjectManager persists proposal, artifact, and completion memories.",
                vec!["memory".into()],
                0.85,
                now,
            )
            .unwrap();
        let uto = Arc::new(TemporalStore::open_in_memory().unwrap());
        let bureau_store = Arc::new(BureauStore::open_in_memory().unwrap());
        let bureau = Arc::new(BureauRuntime::new(
            bureau_store,
            mem.clone(),
            Arc::new(PassExecutor),
        ));
        let mgr = ProjectManager::open(
            &tmp.path().join("mem_proj.sqlite3"),
            tmp.path().join("artifacts"),
            uto,
            bureau,
        )
        .unwrap()
        .with_memory(mem.clone());

        let proj = mgr
            .propose_from_interest(
                &curiosity,
                &interest,
                &[ProjectTaskNode {
                    title: "Persist memory deliverable".into(),
                    role: BureauRole::Engineer,
                    estimated_minutes: 10,
                    depends_on_indices: vec![],
                }],
                500,
                now,
            )
            .unwrap();

        let gov_store = Arc::new(clara_governor::GovernorStore::open_in_memory().unwrap());
        let gov = AutonomyGovernor::new(gov_store);
        let updated = mgr.step_project_governed(proj.id, &gov, now).unwrap();
        assert_eq!(updated.status, ProjectStatus::Completed);

        let hits = mem
            .search_semantic(
                "Memory Integration Project deliverable completed",
                20,
                AccessClass::Internal,
                false,
                None,
            )
            .unwrap();
        let project_records: Vec<_> = hits
            .into_iter()
            .map(|h| h.record)
            .filter(|r| r.project_id == Some(proj.id))
            .collect();

        assert!(
            project_records.iter().any(|r| {
                r.memory_class == MemoryClass::ReflectiveProject
                    && r.valid_from == Some(now)
                    && r.content.contains("Project proposed:")
            }),
            "expected ReflectiveProject proposal record with project_id and valid_from"
        );
        assert!(
            project_records.iter().any(|r| {
                r.memory_class == MemoryClass::Semantic
                    && r.valid_from == Some(now)
                    && r.content.contains("Project artifact verified")
            }),
            "expected Semantic artifact record with project_id and valid_from"
        );
        assert!(
            project_records.iter().any(|r| {
                r.memory_class == MemoryClass::ReflectiveProject
                    && r.valid_from == Some(now)
                    && r.content.contains("Project completed:")
            }),
            "expected ReflectiveProject completion record with project_id and valid_from"
        );
    }
}
