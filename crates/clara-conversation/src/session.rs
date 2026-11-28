//! Task-aware conversation coordinator with safe checkpoint pause/resume.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use clara_core::temporal::{Actor, RecordId};
use clara_inference::{ChatMessage, GenerateRequest, InferencePriority, InferenceScheduler};
use clara_memory::{AccessClass, MemoryClass, MemoryEngine, NewMemory, VerificationStatus};
use clara_supervisor::{LifecycleState, Supervisor};
use tokio::sync::{watch, Mutex};

use crate::error::{ConversationError, Result};

/// Active autonomous work context that can be safely paused and resumed around chat.
#[derive(Debug, Clone)]
pub struct ActiveWorkContext {
    pub work_id: RecordId,
    pub task_title: String,
    pub step: u32,
    pub paused_for_chat: bool,
}

/// Abstract chat responder (implemented by `DreadnoughtChatResponder` in production).
pub trait ChatResponder: Send + Sync {
    fn reply<'a>(
        &'a self,
        messages: Vec<ChatMessage>,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<String>> + Send + 'a>>;
}

/// Production chat responder routing through `InferenceScheduler` at `UserInterrupt` priority.
pub struct DreadnoughtChatResponder {
    scheduler: Arc<InferenceScheduler>,
    model_name: String,
    timeout: Duration,
}

impl DreadnoughtChatResponder {
    /// Create a new Dreadnought chat responder.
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

impl ChatResponder for DreadnoughtChatResponder {
    fn reply<'a>(
        &'a self,
        messages: Vec<ChatMessage>,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<String>> + Send + 'a>> {
        Box::pin(async move {
            let req = GenerateRequest {
                model: self.model_name.clone(),
                messages,
                max_tokens: 256,
                temperature: 0.2,
                stop_token_ids: Vec::new(),
                priority: InferencePriority::UserInterrupt,
                timeout: self.timeout,
            };
            let resp = self.scheduler.submit(req, cancel_rx).await?;
            Ok(resp.content)
        })
    }
}

/// Coordinates live user conversation, safe checkpoint pause/resume, and episodic memory.
pub struct ConversationCoordinator {
    supervisor: Arc<Supervisor>,
    memory: Arc<MemoryEngine>,
    responder: Arc<dyn ChatResponder>,
    active_work: Arc<Mutex<Option<ActiveWorkContext>>>,
    turn_lock: Mutex<()>,
}

struct PauseResetGuard {
    active_work: Arc<Mutex<Option<ActiveWorkContext>>>,
    armed: bool,
}

impl PauseResetGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PauseResetGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Ok(mut guard) = self.active_work.try_lock() {
            if let Some(ref mut ctx) = *guard {
                ctx.paused_for_chat = false;
            }
        } else {
            let active_work = Arc::clone(&self.active_work);
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    let mut guard = active_work.lock().await;
                    if let Some(ref mut ctx) = *guard {
                        ctx.paused_for_chat = false;
                    }
                });
            }
        }
    }
}

impl ConversationCoordinator {
    /// Create a new conversation coordinator.
    #[must_use]
    pub fn new(
        supervisor: Arc<Supervisor>,
        memory: Arc<MemoryEngine>,
        responder: Arc<dyn ChatResponder>,
    ) -> Self {
        Self {
            supervisor,
            memory,
            responder,
            active_work: Arc::new(Mutex::new(None)),
            turn_lock: Mutex::new(()),
        }
    }

    /// Register ongoing autonomous work so conversation interrupts only at safe checkpoints.
    pub async fn set_active_work(
        &self,
        work_id: RecordId,
        task_title: impl Into<String>,
        step: u32,
    ) {
        *self.active_work.lock().await = Some(ActiveWorkContext {
            work_id,
            task_title: task_title.into(),
            step,
            paused_for_chat: false,
        });
    }

    /// Inspect current active/paused work context.
    pub async fn active_work(&self) -> Option<ActiveWorkContext> {
        self.active_work.lock().await.clone()
    }

    /// Handle a user chat turn:
    /// 1. Safely checkpoint & pause ongoing autonomous work (if any).
    /// 2. Retrieve relevant memory + inject task-aware context.
    /// 3. Generate reply with `UserInterrupt` priority & cancellation.
    /// 4. Persist user & assistant episodic memories.
    /// 5. Resume paused autonomous work from its exact checkpoint.
    pub async fn handle_user_turn(
        &self,
        user_text: &str,
        cancel_rx: watch::Receiver<bool>,
    ) -> Result<String> {
        if *cancel_rx.borrow() {
            return Err(ConversationError::Cancelled);
        }
        let _turn_guard = self.turn_lock.lock().await;
        let now = Utc::now();

        // 1. Safe checkpoint pause
        let paused_title = {
            let mut guard = self.active_work.lock().await;
            if let Some(ref mut ctx) = *guard {
                self.supervisor.store().save_checkpoint(
                    ctx.work_id,
                    ctx.step,
                    &serde_json::json!({"paused_for_chat": true, "task": ctx.task_title})
                        .to_string(),
                    now,
                )?;
                ctx.paused_for_chat = true;
                Some((ctx.task_title.clone(), ctx.step))
            } else {
                None
            }
        };

        let mut pause_guard = PauseResetGuard {
            active_work: Arc::clone(&self.active_work),
            armed: paused_title.is_some(),
        };

        let res = self
            .handle_user_turn_inner(user_text, cancel_rx, now, paused_title)
            .await;

        // 5. Resume paused autonomous work from exact checkpoint (even if reply/memory failed)
        {
            let mut guard = self.active_work.lock().await;
            if let Some(ref mut ctx) = *guard {
                ctx.paused_for_chat = false;
                pause_guard.disarm();
                if self.supervisor.state().await == LifecycleState::Suspended {
                    let resume_res = self
                        .supervisor
                        .transition_to(LifecycleState::Idle, Some("resumed after chat"))
                        .await;
                    if res.is_ok() {
                        resume_res?;
                    }
                }
            } else {
                pause_guard.disarm();
            }
        }

        res
    }

    async fn handle_user_turn_inner(
        &self,
        user_text: &str,
        cancel_rx: watch::Receiver<bool>,
        now: chrono::DateTime<Utc>,
        paused_title: Option<(String, u32)>,
    ) -> Result<String> {
        // 2. Task-aware + memory continuity context
        let hits =
            self.memory
                .search_semantic(user_text, 4, AccessClass::Internal, false, Some(now))?;
        let mut sys_ctx = String::from("You are Clara Pennington.");
        sys_ctx.push_str("\n\n");
        sys_ctx.push_str(&clara_core::authoritative_autonomy_policy_section(
            &clara_core::AutonomyConfig::default(),
        ));
        if let Some((ref title, step)) = paused_title {
            use std::fmt::Write as _;
            let _ = write!(
                sys_ctx,
                " You paused ongoing autonomous task '{title}' at step {step} to speak with the user."
            );
        }
        if !hits.is_empty() {
            sys_ctx.push_str("\nRelevant memories:\n");
            for h in hits {
                sys_ctx.push_str("- ");
                sys_ctx.push_str(&h.record.content);
                sys_ctx.push('\n');
            }
        }

        let messages = vec![ChatMessage::system(sys_ctx), ChatMessage::user(user_text)];

        // 3. Generate reply
        let reply = self.responder.reply(messages, cancel_rx).await?;

        // 4. Persist episodic memories
        self.memory.write_record(NewMemory {
            memory_class: MemoryClass::Episodic,
            content: format!("User: {user_text}"),
            subject_key: None,
            actor: Actor::User,
            source_provenance: "live_chat".into(),
            untrusted_source: false,
            observed_at: now,
            valid_from: None,
            valid_until: None,
            confidence: 1.0,
            verification_status: VerificationStatus::Verified,
            access_class: AccessClass::Internal,
            project_id: None,
            event_id: None,
            idempotency_key: None,
        })?;
        self.memory.write_record(NewMemory {
            memory_class: MemoryClass::Episodic,
            content: format!("Clara: {reply}"),
            subject_key: None,
            actor: Actor::Clara,
            source_provenance: "live_chat".into(),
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
        })?;

        Ok(reply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notifications::NotificationDispatcher;
    use chrono::TimeZone;
    use clara_memory::LexicalHashEmbedder;
    use clara_supervisor::{ResourceQuota, SupervisorStore};
    use clara_uto::QuietHours;

    struct EchoTaskResponder;
    impl ChatResponder for EchoTaskResponder {
        fn reply<'a>(
            &'a self,
            messages: Vec<ChatMessage>,
            cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = Result<String>> + Send + 'a>> {
            Box::pin(async move {
                if *cancel_rx.borrow() {
                    return Err(ConversationError::Cancelled);
                }
                Ok(format!("Acknowledged: {}", messages[0].content))
            })
        }
    }

    #[tokio::test]
    async fn interrupts_safely_preserves_checkpoint_and_resumes_task() {
        let sup_store = Arc::new(SupervisorStore::open_in_memory().unwrap());
        let (sup, _) = Supervisor::start(sup_store.clone(), ResourceQuota::default()).unwrap();
        let sup = Arc::new(sup);
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let coord = ConversationCoordinator::new(sup, mem.clone(), Arc::new(EchoTaskResponder));

        let work_id = RecordId::new();
        coord.set_active_work(work_id, "Benchmark UTO", 3).await;

        let (_tx, rx) = watch::channel(false);
        let reply = coord
            .handle_user_turn("What are you working on?", rx)
            .await
            .unwrap();
        assert!(reply.contains("AUTHORITATIVE AUTONOMY POLICY"));
        assert!(reply.contains("Benchmark UTO"));
        assert!(reply.contains("step 3"));

        // Checkpoint saved at step 3 and work resumed (paused_for_chat = false)
        let cp = sup_store.load_checkpoint(work_id).unwrap().unwrap();
        assert_eq!(cp.step, 3);
        assert!(!coord.active_work().await.unwrap().paused_for_chat);
    }

    #[test]
    fn notifications_deduplicate_and_respect_quiet_hours() {
        let qh = QuietHours {
            start_hour_utc: 22,
            end_hour_utc: 7,
        };
        let disp = NotificationDispatcher::open_in_memory(qh, 60).unwrap();
        let quiet_t = Utc.with_ymd_and_hms(2026, 11, 20, 23, 0, 0).unwrap();

        assert!(disp
            .enqueue("notice-1", "Project done", "Summary ready", quiet_t)
            .unwrap());
        assert!(!disp
            .enqueue("notice-1", "Project done", "Duplicate", quiet_t)
            .unwrap());

        // Blocked during quiet hours
        assert!(disp.poll_next(quiet_t).unwrap().is_none());

        // Delivered during awake hours
        let awake_t = Utc.with_ymd_and_hms(2026, 11, 21, 12, 0, 0).unwrap();
        let n = disp.poll_next(awake_t).unwrap().unwrap();
        assert_eq!(n.idempotency_key, "notice-1");
        assert!(disp.poll_next(awake_t).unwrap().is_none());
    }
}
