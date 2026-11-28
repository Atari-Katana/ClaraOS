//! Autonomous project lifecycle, UTO task-graph execution, Bureau delegation,
//! and inspectable artifact storage.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Duration, Utc};
use clara_bureau::{AgentLifecycle, BureauRole, BureauRuntime, BureauTaskSpec, ToolCapability};
use clara_core::temporal::{
    Actor, Dependency, Ownership, Project, RecordId, RecordMeta, RecordStatus, Revision, Task,
};
use clara_core::ClaraError;
use clara_curiosity::{CuriosityEngine, InterestRecord};
use clara_governor::{
    ActionInitiator, ActionOperation, AutonomyGovernor, EffectfulAction, ExecutionEvidence,
    GovernorDecision, ProvenanceKind, WorkStatus,
};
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
    Completed,
    Abandoned,
}

impl ProjectStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Suspended => "suspended",
            Self::Completed => "completed",
            Self::Abandoned => "abandoned",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "active" => Some(Self::Active),
            "suspended" => Some(Self::Suspended),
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
}

type ProjectNodesTuple = (
    String,
    ProjectStatus,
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
            );",
        )?;

        Self::migrate_managed_projects_columns(&conn)?;

        Ok(Self {
            conn: Mutex::new(conn),
            artifacts_root,
            uto,
            bureau,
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
        ] {
            if !existing_cols.contains(col) {
                conn.execute(ddl, [])?;
            }
        }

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
        let (title, status, budget, spent, nodes) = self.load_project_nodes(project_id)?;
        if status != ProjectStatus::Active {
            return Ok(status);
        }
        if spent >= budget {
            self.set_project_status(project_id, ProjectStatus::Abandoned, now)?;
            return Ok(ProjectStatus::Abandoned);
        }

        // Find first pending task whose predecessors are all Completed
        let mut ready_task: Option<(RecordId, BureauRole, Task, Option<RecordId>)> = None;
        let mut all_completed = true;

        for (task_id, role, dep_ids, bureau_task_id) in &nodes {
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

        if all_completed {
            self.set_project_status(project_id, ProjectStatus::Completed, now)?;
            return Ok(ProjectStatus::Completed);
        }

        let Some((task_id, role, task, existing_bureau_task_id)) = ready_task else {
            self.set_project_status(project_id, ProjectStatus::Suspended, now)?;
            return Ok(ProjectStatus::Suspended);
        };

        self.execute_ready_task(
            project_id,
            &title,
            task_id,
            role,
            &task,
            existing_bureau_task_id,
            now,
            cancel_rx,
        )
        .await?;

        // Re-check if all tasks are now completed
        let (_, _, _, _, updated_nodes) = self.load_project_nodes(project_id)?;
        let now_done = updated_nodes.iter().all(|(tid, _, _, _)| {
            self.uto
                .get_task(*tid)
                .ok()
                .flatten()
                .is_some_and(|t| t.meta.status == RecordStatus::Completed)
        });
        if now_done {
            self.set_project_status(project_id, ProjectStatus::Completed, now)?;
            return Ok(ProjectStatus::Completed);
        }

        Ok(ProjectStatus::Active)
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_ready_task(
        &self,
        project_id: RecordId,
        project_title: &str,
        task_id: RecordId,
        role: BureauRole,
        task: &Task,
        existing_bureau_task_id: Option<RecordId>,
        now: DateTime<Utc>,
        cancel_rx: watch::Receiver<bool>,
    ) -> Result<()> {
        // Delegate to Bureau only if no active/pending Bureau task is already tracked for this node.
        let bureau_task_id = if let Some(bid) = existing_bureau_task_id {
            bid
        } else {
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
            self.set_node_bureau_task_id(task_id, Some(bid))?;
            bid
        };

        for _ in 0..64 {
            let Some(res) = self.bureau.process_next(cancel_rx.clone()).await? else {
                self.handle_empty_bureau_poll(task_id, bureau_task_id, task.meta.revision)?;
                break;
            };
            if res.task_id != bureau_task_id {
                continue;
            }
            self.add_tokens_spent(project_id, res.tokens_used as u64, now)?;
            self.set_node_bureau_task_id(task_id, None)?;
            let current_rev = self
                .uto
                .get_task(task_id)?
                .map_or(task.meta.revision, |t| t.meta.revision);
            if res.verified {
                self.write_artifact(project_id, task_id, &task.title, &res.summary, now)?;
                self.uto.update_task(
                    task_id,
                    current_rev,
                    &Actor::Clara,
                    None,
                    Some(RecordStatus::Completed),
                    Some("verified Bureau completion"),
                )?;
            } else {
                self.uto.update_task(
                    task_id,
                    current_rev,
                    &Actor::Clara,
                    None,
                    Some(RecordStatus::Suspended),
                    Some("Bureau verification failed; task blocked"),
                )?;
            }
            break;
        }
        Ok(())
    }

    fn handle_empty_bureau_poll(
        &self,
        task_id: RecordId,
        bureau_task_id: RecordId,
        fallback_revision: Revision,
    ) -> Result<()> {
        match self.bureau.store().get_lifecycle(bureau_task_id)? {
            Some(AgentLifecycle::Completed) => {
                // Already completed concurrently; clear tracking and ensure UTO task is Completed.
                self.set_node_bureau_task_id(task_id, None)?;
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
        let file_path = proj_dir.join(format!("{safe_name}_{short_id}.md"));
        let body = format!(
            "# {task_title}\n\nRecorded: {}\n\n{content}\n",
            now.to_rfc3339()
        );
        let tmp_path = proj_dir.join(format!(".{safe_name}_{short_id}.{}.tmp", RecordId::new()));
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
            let mut stmt = conn.prepare(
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
                let mut t_stmt = conn.prepare(
                    "SELECT task_id FROM project_task_nodes WHERE project_id = ?1 ORDER BY ordinal ASC LIMIT 1000",
                )?;
                let t_rows = t_stmt
                    .query_map(params![id_s], |r| r.get::<_, String>(0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                t_rows
                    .into_iter()
                    .filter_map(|s| uuid::Uuid::parse_str(&s).ok().map(RecordId))
                    .collect()
            };

            let artifact_paths = {
                let mut a_stmt = conn.prepare(
                    "SELECT path FROM project_artifacts WHERE project_id = ?1 ORDER BY id ASC LIMIT 1000",
                )?;
                let a_rows = a_stmt
                    .query_map(params![id_s], |r| r.get::<_, String>(0))?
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

    /// Stop a project by marking it `Abandoned` while preserving all records and artifacts.
    pub fn stop_project(&self, project_id: RecordId, now: DateTime<Utc>) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let updated = conn.execute(
            "UPDATE managed_projects SET status = ?1, updated_at = ?2 WHERE id = ?3",
            params![
                ProjectStatus::Abandoned.as_str(),
                now.to_rfc3339(),
                project_id.to_string(),
            ],
        )?;
        if updated == 0 {
            return Err(ProjectError::NotFound(project_id.to_string()));
        }
        Ok(())
    }

    fn ensure_project_active(&self, project_id: RecordId) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let status: Option<String> = tx
            .query_row(
                "SELECT status FROM managed_projects WHERE id = ?1",
                params![project_id.to_string()],
                |r| r.get(0),
            )
            .optional()?;
        match status.as_deref() {
            None => Err(ProjectError::NotFound(project_id.to_string())),
            Some("active") => Ok(()),
            Some(other) => Err(ProjectError::PolicyViolation(format!(
                "project {project_id} is not active (status: {other})"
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

        self.ensure_project_active(project_id)?;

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
        self.record_governed_artifact_commit(project_id, &active_path_str, new_ref, now)?;

        Ok(outcome.active_path)
    }

    fn record_governed_artifact_commit(
        &self,
        project_id: RecordId,
        active_path_str: &str,
        new_ref: String,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let (status, existing_evidence_json): (String, String) = tx
            .query_row(
                "SELECT status, evidence_refs_json FROM managed_projects WHERE id = ?1",
                params![project_id.to_string()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?
            .ok_or_else(|| ProjectError::NotFound(project_id.to_string()))?;
        if status != "active" {
            return Err(ProjectError::PolicyViolation(format!(
                "project {project_id} is not active (status: {status})"
            )));
        }
        let mut evidence_refs: Vec<String> =
            serde_json::from_str(&existing_evidence_json).unwrap_or_default();
        evidence_refs.push(new_ref);
        let updated_evidence_json =
            serde_json::to_string(&evidence_refs).unwrap_or_else(|_| "[]".into());

        record_artifact_path_in_tx(&tx, project_id, active_path_str, now)?;
        tx.execute(
            "UPDATE managed_projects SET evidence_refs_json = ?1, updated_at = ?2 WHERE id = ?3",
            params![
                updated_evidence_json,
                now.to_rfc3339(),
                project_id.to_string()
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn load_project_nodes(&self, project_id: RecordId) -> Result<ProjectNodesTuple> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let proj_row: Option<(String, String, u64, u64)> = conn
            .query_row(
                "SELECT title, status, token_budget, tokens_spent FROM managed_projects WHERE id = ?1",
                params![project_id.to_string()],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        let Some((title, status_s, budget, spent)) = proj_row else {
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

        Ok((title, status, budget, spent, nodes))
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

    fn set_project_status(
        &self,
        project_id: RecordId,
        status: ProjectStatus,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "UPDATE managed_projects SET status = ?1, updated_at = ?2 WHERE id = ?3",
            params![status.as_str(), now.to_rfc3339(), project_id.to_string()],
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

        // Stop project marks Abandoned while keeping records & artifacts
        mgr.stop_project(proj.id, now).unwrap();
        assert_eq!(mgr.count_active_projects().unwrap(), 0);
        let after_stop = mgr.list_projects().unwrap();
        assert_eq!(after_stop.len(), 1);
        assert_eq!(after_stop[0].status, ProjectStatus::Abandoned);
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
        let (_, _, _, _, nodes_after_attempt_1) =
            fail_mgr.load_project_nodes(fail_proj.id).unwrap();
        assert!(nodes_after_attempt_1[0].3.is_some());

        // Attempt 2: fails verification, clears bureau_task_id and marks UTO task Suspended.
        fail_mgr
            .step_project(fail_proj.id, now, rx2.clone())
            .await
            .unwrap();
        let task = fail_uto.get_task(fail_proj.task_ids[0]).unwrap().unwrap();
        assert_eq!(task.meta.status, RecordStatus::Suspended);
        let (_, _, _, _, nodes_after_attempt_2) =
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
}
