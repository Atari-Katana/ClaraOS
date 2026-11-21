//! Autonomous project lifecycle, UTO task-graph execution, Bureau delegation,
//! and inspectable artifact storage.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Duration, Utc};
use clara_bureau::{BureauRole, BureauRuntime, BureauTaskSpec, ToolCapability};
use clara_core::temporal::{
    Actor, Dependency, Ownership, Project, RecordId, RecordMeta, RecordStatus, Task,
};
use clara_core::ClaraError;
use clara_curiosity::{CuriosityEngine, InterestRecord};
use clara_uto::TemporalStore;
use rusqlite::{params, Connection, OptionalExtension};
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
    Vec<(RecordId, BureauRole, Vec<RecordId>)>,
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
            std::fs::create_dir_all(parent).map_err(|source| ClaraError::Io {
                path: parent.display().to_string(),
                source,
            })?;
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
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS project_task_nodes (
                project_id TEXT NOT NULL REFERENCES managed_projects(id) ON DELETE CASCADE,
                task_id TEXT NOT NULL PRIMARY KEY,
                role TEXT NOT NULL,
                depends_on_json TEXT NOT NULL,
                ordinal INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS project_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT NOT NULL REFERENCES managed_projects(id) ON DELETE CASCADE,
                path TEXT NOT NULL,
                created_at TEXT NOT NULL
            );",
        )?;

        Ok(Self {
            conn: Mutex::new(conn),
            artifacts_root,
            uto,
            bureau,
        })
    }

    /// Promote a `CuriosityEngine` interest into an autonomous project with a UTO task DAG.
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
            self.uto.create_task(&task)?;
            task_ids.push(task.meta.id);
        }

        // Wire UTO dependencies with cycle checking
        for (idx, node) in nodes.iter().enumerate() {
            for &pred_idx in &node.depends_on_indices {
                if pred_idx < task_ids.len() {
                    self.uto.add_dependency(&Dependency {
                        id: RecordId::new(),
                        predecessor_id: task_ids[pred_idx],
                        successor_id: task_ids[idx],
                        created_at: now,
                    })?;
                }
            }
        }

        {
            let mut conn = self.conn.lock().expect("project conn poisoned");
            let tx = conn.transaction()?;
            tx.execute(
                "INSERT INTO managed_projects (id, title, goal, status, token_budget, tokens_spent, created_at, updated_at)
                 VALUES (?1, ?2, ?3, 'active', ?4, 0, ?5, ?5)",
                params![
                    proj_id.to_string(),
                    interest.title,
                    interest.rationale,
                    token_budget,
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
        }

        curiosity.mark_promoted(interest.id, now)?;

        Ok(ManagedProject {
            id: proj_id,
            title: interest.title.clone(),
            goal: interest.rationale.clone(),
            status: ProjectStatus::Active,
            token_budget,
            tokens_spent: 0,
            task_ids,
            artifact_paths: Vec::new(),
        })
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
        let mut ready_task: Option<(RecordId, BureauRole, Task)> = None;
        let mut all_completed = true;

        for (task_id, role, dep_ids) in &nodes {
            let task = self
                .uto
                .get_task(*task_id)?
                .ok_or_else(|| ProjectError::NotFound(task_id.to_string()))?;
            if task.meta.status == RecordStatus::Completed {
                continue;
            }
            all_completed = false;
            let deps_done = dep_ids.iter().all(|did| {
                self.uto
                    .get_task(*did)
                    .ok()
                    .flatten()
                    .is_some_and(|t| t.meta.status == RecordStatus::Completed)
            });
            if deps_done {
                ready_task = Some((*task_id, *role, task));
                break;
            }
        }

        if all_completed {
            self.set_project_status(project_id, ProjectStatus::Completed, now)?;
            return Ok(ProjectStatus::Completed);
        }

        let Some((task_id, role, task)) = ready_task else {
            return Ok(ProjectStatus::Active);
        };

        // Delegate to Bureau
        self.bureau.delegate(&BureauTaskSpec {
            id: RecordId::new(),
            role,
            goal: format!("Project '{title}': {}", task.title),
            allowed_tools: vec![ToolCapability::ReadMemory],
            max_tokens: 256,
            deadline: now + Duration::minutes(15),
            parent_task_id: Some(project_id),
            max_retries: 1,
        })?;

        if let Some(res) = self.bureau.process_next(cancel_rx).await? {
            self.add_tokens_spent(project_id, res.tokens_used as u64, now)?;
            if res.verified {
                self.uto.update_task(
                    task_id,
                    task.meta.revision,
                    &Actor::Clara,
                    None,
                    Some(RecordStatus::Completed),
                    Some("verified Bureau completion"),
                )?;
                self.write_artifact(project_id, &task.title, &res.summary, now)?;
            }
        }

        // Re-check if all tasks are now completed
        let (_, _, _, _, updated_nodes) = self.load_project_nodes(project_id)?;
        let now_done = updated_nodes.iter().all(|(tid, _, _)| {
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

    fn write_artifact(
        &self,
        project_id: RecordId,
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
        let file_path = proj_dir.join(format!("{safe_name}.md"));
        let body = format!(
            "# {task_title}\n\nRecorded: {}\n\n{content}\n",
            now.to_rfc3339()
        );
        std::fs::write(&file_path, body).map_err(|source| ClaraError::Io {
            path: file_path.display().to_string(),
            source,
        })?;

        let conn = self.conn.lock().expect("project conn poisoned");
        conn.execute(
            "INSERT INTO project_artifacts (project_id, path, created_at) VALUES (?1, ?2, ?3)",
            params![
                project_id.to_string(),
                file_path.display().to_string(),
                now.to_rfc3339(),
            ],
        )?;
        Ok(file_path)
    }

    /// List inspectable artifact paths created for `project_id`.
    pub fn list_artifacts(&self, project_id: RecordId) -> Result<Vec<PathBuf>> {
        let conn = self.conn.lock().expect("project conn poisoned");
        let mut stmt = conn.prepare("SELECT path FROM project_artifacts WHERE project_id = ?1")?;
        let rows = stmt
            .query_map(params![project_id.to_string()], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows.into_iter().map(PathBuf::from).collect())
    }

    fn load_project_nodes(&self, project_id: RecordId) -> Result<ProjectNodesTuple> {
        let conn = self.conn.lock().expect("project conn poisoned");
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
            "SELECT task_id, role, depends_on_json FROM project_task_nodes
             WHERE project_id = ?1 ORDER BY ordinal ASC",
        )?;
        let node_rows = stmt
            .query_map(params![project_id.to_string()], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let mut nodes = Vec::new();
        for (tid_s, role_s, deps_j) in node_rows {
            let tid = RecordId(uuid::Uuid::parse_str(&tid_s).unwrap_or_default());
            let role = BureauRole::from_db_str(&role_s).unwrap_or(BureauRole::Researcher);
            let dep_strs: Vec<String> = serde_json::from_str(&deps_j).unwrap_or_default();
            let deps = dep_strs
                .into_iter()
                .filter_map(|s| uuid::Uuid::parse_str(&s).ok().map(RecordId))
                .collect();
            nodes.push((tid, role, deps));
        }

        Ok((title, status, budget, spent, nodes))
    }

    fn set_project_status(
        &self,
        project_id: RecordId,
        status: ProjectStatus,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let conn = self.conn.lock().expect("project conn poisoned");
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
        let conn = self.conn.lock().expect("project conn poisoned");
        conn.execute(
            "UPDATE managed_projects SET tokens_spent = tokens_spent + ?1, updated_at = ?2 WHERE id = ?3",
            params![tokens, now.to_rfc3339(), project_id.to_string()],
        )?;
        Ok(())
    }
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
}
