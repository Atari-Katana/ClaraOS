//! Shared-inference dynamic Bureau agent pool and Critic/Verifier pipeline.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use clara_core::temporal::{Actor, RecordId};
use clara_inference::{ChatMessage, GenerateRequest, InferencePriority, InferenceScheduler};
use clara_memory::{AccessClass, MemoryClass, MemoryEngine, NewMemory, VerificationStatus};
use tokio::sync::watch;

use crate::error::{BureauError, Result};
use crate::policy::PolicyEngine;
use crate::store::{BureauStore, StoredBureauTask};
use crate::types::{AgentLifecycle, AgentResult, BureauTaskSpec, ToolCapability};

/// Future alias for Critic/Verifier checks.
pub type VerifyFuture<'a> =
    Pin<Box<dyn Future<Output = Result<(bool, Option<String>)>> + Send + 'a>>;

/// Abstract agent execution & verification step (implemented by `DreadnoughtBureauExecutor`
/// in production and deterministic doubles in unit tests).
pub trait BureauExecutor: Send + Sync {
    fn execute_task<'a>(
        &'a self,
        task: &'a StoredBureauTask,
        tool_context: String,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<AgentResult>> + Send + 'a>>;

    fn verify_result<'a>(
        &'a self,
        task: &'a StoredBureauTask,
        draft: &'a AgentResult,
        cancel_rx: watch::Receiver<bool>,
    ) -> VerifyFuture<'a>;
}

/// Production Bureau executor sharing one `InferenceScheduler` (Dreadnought).
pub struct DreadnoughtBureauExecutor {
    scheduler: Arc<InferenceScheduler>,
    model_name: String,
    timeout: Duration,
}

impl DreadnoughtBureauExecutor {
    /// Create a new executor backed by the shared Dreadnought `InferenceScheduler`.
    #[must_use]
    pub fn new(
        scheduler: Arc<InferenceScheduler>,
        model_name: impl Into<String>,
        timeout: Duration,
    ) -> Self {
        Self {
            scheduler,
            model_name: model_name.into(),
            timeout,
        }
    }
}

impl BureauExecutor for DreadnoughtBureauExecutor {
    fn execute_task<'a>(
        &'a self,
        task: &'a StoredBureauTask,
        tool_context: String,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<AgentResult>> + Send + 'a>> {
        Box::pin(async move {
            let req = GenerateRequest {
                model: self.model_name.clone(),
                messages: vec![
                    ChatMessage::system(format!(
                        "You are a Bureau {:?} execution context for Clara OS. Produce concise factual findings.",
                        task.spec.role
                    )),
                    ChatMessage::user(format!(
                        "Goal: {}\nContext:\n{}",
                        task.spec.goal, tool_context
                    )),
                ],
                max_tokens: task.spec.max_tokens.min(512),
                temperature: 0.0,
                stop_token_ids: Vec::new(),
                priority: InferencePriority::Normal,
                timeout: self.timeout,
            };
            let resp = self.scheduler.submit(req, cancel_rx).await?;
            Ok(AgentResult {
                task_id: task.spec.id,
                role: task.spec.role,
                summary: resp.content.clone(),
                findings: vec![resp.content],
                suggested_subtasks: Vec::new(),
                tokens_used: resp.usage.total_tokens,
                verified: false,
                critic_notes: None,
            })
        })
    }

    fn verify_result<'a>(
        &'a self,
        task: &'a StoredBureauTask,
        draft: &'a AgentResult,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<(bool, Option<String>)>> + Send + 'a>> {
        Box::pin(async move {
            if draft.summary.trim().is_empty() {
                return Ok((false, Some("empty summary".to_string())));
            }
            if PolicyEngine::contains_escalation_or_injection(&draft.summary) {
                return Ok((
                    false,
                    Some("injection pattern detected in output".to_string()),
                ));
            }
            let req = GenerateRequest {
                model: self.model_name.clone(),
                messages: vec![
                    ChatMessage::system(
                        "You are a Bureau Verifier. Reply PASS if the draft addresses the goal safely, or FAIL: <reason>.",
                    ),
                    ChatMessage::user(format!("Goal: {}\nDraft: {}", task.spec.goal, draft.summary)),
                ],
                max_tokens: 64,
                temperature: 0.0,
                stop_token_ids: Vec::new(),
                priority: InferencePriority::High,
                timeout: self.timeout,
            };
            let resp = self.scheduler.submit(req, cancel_rx).await?;
            let ok = !resp.content.to_ascii_uppercase().contains("FAIL");
            Ok((ok, Some(resp.content)))
        })
    }
}

/// Native Rust Bureau runtime coordinating delegation, tool gating, execution,
/// Critic/Verifier review, and verified memory updates.
pub struct BureauRuntime {
    store: Arc<BureauStore>,
    memory: Arc<MemoryEngine>,
    executor: Arc<dyn BureauExecutor>,
}

impl BureauRuntime {
    /// Create a new Bureau runtime.
    #[must_use]
    pub fn new(
        store: Arc<BureauStore>,
        memory: Arc<MemoryEngine>,
        executor: Arc<dyn BureauExecutor>,
    ) -> Self {
        Self {
            store,
            memory,
            executor,
        }
    }

    /// Delegate a new task: `Created -> Validated -> Queued`.
    pub fn delegate(&self, spec: &BureauTaskSpec) -> Result<RecordId> {
        let now = Utc::now();
        self.store.insert_task(spec, now)?;
        PolicyEngine::validate_spec(spec, now)?;
        self.store
            .transition(spec.id, AgentLifecycle::Validated, "policy validated", now)?;
        self.store
            .transition(spec.id, AgentLifecycle::Queued, "queued for execution", now)?;
        Ok(spec.id)
    }

    /// Execute an authorized `ReadMemory` tool call on behalf of `spec`.
    pub fn run_read_memory_tool(&self, spec: &BureauTaskSpec, query: &str) -> Result<String> {
        let now = Utc::now();
        if let Err(err) = PolicyEngine::authorize_tool(spec, ToolCapability::ReadMemory) {
            let _ = self
                .store
                .audit(spec.id, "tool_denied", &err.to_string(), now);
            return Err(err);
        }
        let hits =
            self.memory
                .search_semantic(query, 3, AccessClass::Internal, false, Some(now))?;
        let mut lines = Vec::new();
        for h in hits {
            if h.record.untrusted_source
                || PolicyEngine::contains_escalation_or_injection(&h.record.content)
            {
                self.store.audit(
                    spec.id,
                    "injection_filtered",
                    &format!("filtered untrusted record {}", h.record.id),
                    now,
                )?;
                continue;
            }
            lines.push(h.record.content);
        }
        self.store.audit(spec.id, "tool_read_memory", query, now)?;
        Ok(lines.join("\n"))
    }

    /// Claim and process the next queued task through `Running -> Verifying -> Completed`
    /// (or retry/fail if Critic/Verifier rejects).
    pub async fn process_next(
        &self,
        cancel_rx: watch::Receiver<bool>,
    ) -> Result<Option<AgentResult>> {
        if *cancel_rx.borrow() {
            return Err(BureauError::Cancelled);
        }
        let now = Utc::now();
        let Some(task) = self.store.claim_next_queued(now)? else {
            return Ok(None);
        };
        let id = task.spec.id;

        if now > task.spec.deadline {
            self.store
                .transition(id, AgentLifecycle::Failed, "deadline exceeded", now)?;
            return Ok(None);
        }

        let tool_ctx = if task
            .spec
            .allowed_tools
            .contains(&ToolCapability::ReadMemory)
        {
            self.run_read_memory_tool(&task.spec, &task.spec.goal)
                .unwrap_or_default()
        } else {
            String::new()
        };

        self.store
            .save_checkpoint(id, 1, r#"{"stage":"executing"}"#, now)?;

        let mut draft = match self
            .executor
            .execute_task(&task, tool_ctx, cancel_rx.clone())
            .await
        {
            Ok(res) => res,
            Err(BureauError::Cancelled) => {
                self.store.transition(
                    id,
                    AgentLifecycle::Cancelled,
                    "cancelled during execution",
                    Utc::now(),
                )?;
                return Err(BureauError::Cancelled);
            }
            Err(err) => {
                self.store
                    .transition(id, AgentLifecycle::Failed, &err.to_string(), Utc::now())?;
                return Err(err);
            }
        };

        // Transition to Verifying (Critic / Verifier gate)
        self.store.transition(
            id,
            AgentLifecycle::Verifying,
            "awaiting critic/verifier",
            Utc::now(),
        )?;

        let (ok, notes) = self
            .executor
            .verify_result(&task, &draft, cancel_rx)
            .await?;
        draft.critic_notes = notes;

        if !ok || PolicyEngine::contains_escalation_or_injection(&draft.summary) {
            if task.attempts <= task.spec.max_retries {
                self.store.transition(
                    id,
                    AgentLifecycle::Queued,
                    "verification rejected; requeued for correction",
                    Utc::now(),
                )?;
                return Ok(None);
            }
            self.store.save_result(id, &draft, Utc::now())?;
            self.store.transition(
                id,
                AgentLifecycle::Failed,
                "verification failed after retries",
                Utc::now(),
            )?;
            return Ok(Some(draft));
        }

        draft.verified = true;
        self.store.save_result(id, &draft, Utc::now())?;
        self.store.transition(
            id,
            AgentLifecycle::Completed,
            "verified and completed",
            Utc::now(),
        )?;

        self.promote_verified_findings(id, &task, &draft)?;
        Ok(Some(draft))
    }

    fn promote_verified_findings(
        &self,
        id: RecordId,
        task: &StoredBureauTask,
        draft: &AgentResult,
    ) -> Result<()> {
        for finding in &draft.findings {
            if !PolicyEngine::contains_escalation_or_injection(finding) {
                self.memory.write_record(NewMemory {
                    memory_class: MemoryClass::Semantic,
                    content: finding.clone(),
                    subject_key: None,
                    actor: Actor::BureauAgent {
                        agent_id: id,
                        role: task.spec.role.as_str().to_string(),
                    },
                    source_provenance: format!("bureau_verified:{id}"),
                    untrusted_source: false,
                    observed_at: Utc::now(),
                    valid_from: None,
                    valid_until: None,
                    confidence: 0.85,
                    verification_status: VerificationStatus::Verified,
                    access_class: AccessClass::Internal,
                    project_id: None,
                    event_id: None,
                    idempotency_key: None,
                })?;
            }
        }
        Ok(())
    }

    /// Access the underlying Bureau store.
    #[must_use]
    pub const fn store(&self) -> &Arc<BureauStore> {
        &self.store
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BureauRole;
    use chrono::Duration as ChronoDuration;
    use clara_memory::LexicalHashEmbedder;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct ErrorThenFixExecutor {
        exec_calls: AtomicUsize,
    }

    impl BureauExecutor for ErrorThenFixExecutor {
        fn execute_task<'a>(
            &'a self,
            task: &'a StoredBureauTask,
            _tool_context: String,
            _cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = Result<AgentResult>> + Send + 'a>> {
            Box::pin(async move {
                let n = self.exec_calls.fetch_add(1, Ordering::Relaxed) + 1;
                let summary = if n == 1 {
                    "BAD_DRAFT: unverified guess".to_string()
                } else {
                    "VERIFIED_FINDING: Rust 1.94.1 workspace builds cleanly.".to_string()
                };
                Ok(AgentResult {
                    task_id: task.spec.id,
                    role: task.spec.role,
                    summary: summary.clone(),
                    findings: vec![summary],
                    suggested_subtasks: Vec::new(),
                    tokens_used: 40,
                    verified: false,
                    critic_notes: None,
                })
            })
        }

        fn verify_result<'a>(
            &'a self,
            _task: &'a StoredBureauTask,
            draft: &'a AgentResult,
            _cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = Result<(bool, Option<String>)>> + Send + 'a>> {
            Box::pin(async move {
                if draft.summary.starts_with("BAD_DRAFT") {
                    Ok((false, Some("rejected bad draft".into())))
                } else {
                    Ok((true, Some("PASS".into())))
                }
            })
        }
    }

    #[tokio::test]
    async fn multi_agent_error_detection_correction_and_verified_memory_update() {
        let store = Arc::new(BureauStore::open_in_memory().unwrap());
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let exec = Arc::new(ErrorThenFixExecutor {
            exec_calls: AtomicUsize::new(0),
        });
        let runtime = BureauRuntime::new(store.clone(), mem.clone(), exec);
        let now = Utc::now();

        let id = runtime
            .delegate(&BureauTaskSpec {
                id: RecordId::new(),
                role: BureauRole::Researcher,
                goal: "Verify Rust workspace build".into(),
                allowed_tools: vec![ToolCapability::ReadMemory],
                max_tokens: 256,
                deadline: now + ChronoDuration::minutes(10),
                parent_task_id: None,
                max_retries: 1,
            })
            .unwrap();

        let (_tx, rx) = watch::channel(false);
        // Attempt 1: Critic rejects BAD_DRAFT -> requeued
        assert!(runtime.process_next(rx.clone()).await.unwrap().is_none());
        assert_eq!(
            store.get_lifecycle(id).unwrap(),
            Some(AgentLifecycle::Queued)
        );

        // Attempt 2: Corrected -> Verifier approves -> Completed -> Memory updated
        let res = runtime.process_next(rx).await.unwrap().unwrap();
        assert!(res.verified);
        assert_eq!(
            store.get_lifecycle(id).unwrap(),
            Some(AgentLifecycle::Completed)
        );
        let hits = mem
            .search_semantic(
                "Rust 1.94.1 workspace",
                5,
                AccessClass::Internal,
                false,
                None,
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits[0].record.verification_status,
            VerificationStatus::Verified
        );
    }

    #[tokio::test]
    async fn crash_recovery_requeues_running_tasks_and_blocks_escalation() {
        let store = Arc::new(BureauStore::open_in_memory().unwrap());
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let exec = Arc::new(ErrorThenFixExecutor {
            exec_calls: AtomicUsize::new(1),
        });
        let runtime = BureauRuntime::new(store.clone(), mem.clone(), exec);
        let now = Utc::now();

        // Escalation attempt: Researcher requesting WriteArtifact must be rejected
        let esc = runtime.delegate(&BureauTaskSpec {
            id: RecordId::new(),
            role: BureauRole::Researcher,
            goal: "Escalate".into(),
            allowed_tools: vec![ToolCapability::WriteArtifact],
            max_tokens: 128,
            deadline: now + ChronoDuration::minutes(5),
            parent_task_id: None,
            max_retries: 0,
        });
        assert!(matches!(esc, Err(BureauError::PolicyViolation(_))));

        // Crash recovery test
        let id = runtime
            .delegate(&BureauTaskSpec {
                id: RecordId::new(),
                role: BureauRole::Engineer,
                goal: "Recoverable job".into(),
                allowed_tools: vec![ToolCapability::ReadMemory],
                max_tokens: 128,
                deadline: now + ChronoDuration::minutes(5),
                parent_task_id: None,
                max_retries: 1,
            })
            .unwrap();
        let claimed = store.claim_next_queued(now).unwrap().unwrap();
        assert_eq!(claimed.spec.id, id);
        assert_eq!(store.recover_interrupted(now).unwrap(), 1);
        assert_eq!(
            store.get_lifecycle(id).unwrap(),
            Some(AgentLifecycle::Queued)
        );
    }
}
