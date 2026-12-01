//! Bounded Observe -> Evaluate -> Retrieve -> Reason -> Decide -> Persist -> Schedule cycle.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use chrono::{DateTime, Duration, Utc};
use clara_core::temporal::{Actor, RecordId};
use clara_core::{ActionTelemetry, GoalFeedback, GoalStatus};
use clara_memory::{
    AccessClass, EdgeKind, MemoryClass, MemoryEngine, MemorySearchHit, MemorySignal, NewMemory,
    VerificationStatus,
};
use clara_projects::{GoalGenerator, GoalRecord};
use clara_supervisor::{EventStatus, LifecycleState, Supervisor, SupervisorEvent, WorkPermit};
use serde::{Deserialize, Serialize};
use tokio::sync::{watch, Mutex};
use tracing::{debug, info};

use crate::budget::{BudgetTracker, CognitiveBudget};
use crate::error::{CognitionError, Result};
use crate::reasoner::{CognitiveDecision, CognitiveReasoner};

/// Outcome of a single bounded cognitive cycle tick.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CycleOutcome {
    /// No pending work and no active memory signals; restrained without invoking LLM.
    IdleRestraint,
    /// Budget or no-op backoff prevented reasoning.
    BudgetRestrained,
    /// Cycle executed and produced a decision.
    Executed {
        decision: CognitiveDecision,
        tokens_used: usize,
        latency_us: u64,
    },
}

/// Orchestrates bounded continuous cognition across Supervisor, Memory, and Inference.
pub struct CognitiveLoop {
    supervisor: Arc<Supervisor>,
    memory: Arc<MemoryEngine>,
    reasoner: Arc<dyn CognitiveReasoner>,
    budget: Mutex<BudgetTracker>,
    goal_generator: Option<Arc<GoalGenerator>>,
}

impl CognitiveLoop {
    /// Create a new bounded cognitive loop.
    #[must_use]
    pub fn new(
        supervisor: Arc<Supervisor>,
        memory: Arc<MemoryEngine>,
        reasoner: Arc<dyn CognitiveReasoner>,
        budget: CognitiveBudget,
        now: DateTime<Utc>,
    ) -> Self {
        Self {
            supervisor,
            memory,
            reasoner,
            budget: Mutex::new(BudgetTracker::new(budget, now)),
            goal_generator: None,
        }
    }

    /// Attach a [`GoalGenerator`] so autonomous idle cycles pull ranked goals
    /// and report [`GoalFeedback`].
    #[must_use]
    pub fn with_goal_generator(mut self, goal_generator: Arc<GoalGenerator>) -> Self {
        self.goal_generator = Some(goal_generator);
        self
    }

    /// Execute one bounded `Observe -> Evaluate -> Retrieve -> Reason -> Decide -> Persist -> Schedule`
    /// cycle at `now`.
    pub async fn step(&self, now: DateTime<Utc>) -> Result<CycleOutcome> {
        let cancel_rx = self.supervisor.cancel_receiver();
        if *cancel_rx.borrow() {
            return Err(CognitionError::Cancelled);
        }

        let t0 = Instant::now();

        // 1. OBSERVE: claim next due supervisor event + collect bounded active memory signals.
        let mut claimed = self.supervisor.try_claim_next(now).await?;
        let res = self.step_claimed(now, t0, cancel_rx, &mut claimed).await;

        if let Err(err) = res {
            if let Some((ev, permit)) = claimed.take() {
                // Leave event pending on cancellation/failure so recovery can resume.
                let _ = self
                    .supervisor
                    .store()
                    .set_event_status(ev.id, EventStatus::Pending);
                drop(permit);
            }
            let _ = self
                .supervisor
                .transition_to(LifecycleState::Idle, Some("cognitive cycle failed"))
                .await;
            return Err(err);
        }

        res
    }

    #[allow(clippy::too_many_lines)]
    async fn step_claimed(
        &self,
        now: DateTime<Utc>,
        t0: Instant,
        cancel_rx: watch::Receiver<bool>,
        claimed: &mut Option<(SupervisorEvent, WorkPermit)>,
    ) -> Result<CycleOutcome> {
        let was_autonomous = claimed.is_none();
        let mut active_goal: Option<GoalRecord> = None;
        let signals = if claimed.is_some() {
            self.memory.collect_active_signals(4)?
        } else if let Some(ref generator) = self.goal_generator {
            active_goal = generator.next_ranked_goal(now)?;
            if active_goal.is_none() {
                debug!("idle restraint: no pending events or ranked goals");
                return Ok(CycleOutcome::IdleRestraint);
            }
            Vec::new()
        } else {
            let sigs = self.memory.collect_active_signals(4)?;
            if sigs.is_empty() {
                debug!("idle restraint: no pending events or active memory signals");
                return Ok(CycleOutcome::IdleRestraint);
            }
            sigs
        };

        // 2. EVALUATE: enforce cycle/token budgets and no-op backoff.
        {
            let mut b = self.budget.lock().await;
            if claimed.is_some() {
                b.reset_noop_backoff();
            }
            if !b.can_reason(now) || (claimed.is_none() && b.in_noop_backoff()) {
                if let Some((ev, permit)) = claimed.take() {
                    self.supervisor
                        .store()
                        .set_event_status(ev.id, EventStatus::Pending)?;
                    drop(permit);
                    self.supervisor
                        .transition_to(LifecycleState::Idle, Some("budget restrained"))
                        .await?;
                }
                if let Some(ref goal) = active_goal {
                    self.report_goal_feedback(
                        goal,
                        GoalStatus::Blocked {
                            reason: "budget or noop backoff restrained".to_string(),
                            metadata: serde_json::json!({ "phase": "evaluate" }),
                        },
                        0,
                        now,
                    )?;
                }
                return Ok(CycleOutcome::BudgetRestrained);
            }
        }

        // Save mid-cycle checkpoint if an event was claimed.
        if let Some((ref ev, _)) = claimed {
            self.supervisor
                .store()
                .save_checkpoint(ev.id, 1, r#"{"phase":"retrieve"}"#, now)?;
        }

        // 3. RETRIEVE: semantic + graph context from MemoryEngine.
        let query = build_retrieval_query(
            claimed
                .as_ref()
                .map(|(e, _)| (e.kind.as_str(), e.payload_json.as_str())),
            &signals,
            active_goal.as_ref(),
        );
        let hits =
            self.memory
                .search_semantic(&query, 4, AccessClass::Internal, false, Some(now))?;

        let prompt = format_reasoning_prompt(
            claimed
                .as_ref()
                .map(|(e, _)| (e.kind.as_str(), e.payload_json.as_str())),
            &signals,
            active_goal.as_ref(),
            &hits,
        );

        // 4. REASON: enforce queued_inference quota and invoke CognitiveReasoner.
        let q = self.supervisor.quotas();
        if q.queued_inference_count() >= q.limits().max_queued_inference {
            if let Some((ev, permit)) = claimed.take() {
                self.supervisor
                    .store()
                    .set_event_status(ev.id, EventStatus::Pending)?;
                drop(permit);
            }
            if let Some(ref goal) = active_goal {
                self.report_goal_feedback(
                    goal,
                    GoalStatus::Blocked {
                        reason: "inference queue quota saturated".to_string(),
                        metadata: serde_json::json!({ "phase": "reason_quota" }),
                    },
                    0,
                    now,
                )?;
            }
            self.supervisor
                .transition_to(
                    LifecycleState::AwaitingResources,
                    Some("inference queue quota saturated"),
                )
                .await?;
            return Ok(CycleOutcome::BudgetRestrained);
        }

        let mut signal_permit: Option<WorkPermit> = None;
        if claimed.is_none() {
            let mut cur_state = self.supervisor.state().await;
            if cur_state == LifecycleState::AwaitingResources
                && q.has_event_window_capacity(now)
                && q.active_work_count() == 0
                && q.queued_inference_count() < q.limits().max_queued_inference
            {
                let _ = self
                    .supervisor
                    .transition_to(LifecycleState::Idle, Some("resource quotas cleared"))
                    .await;
                cur_state = self.supervisor.state().await;
            }
            if matches!(
                cur_state,
                LifecycleState::Suspended
                    | LifecycleState::ShuttingDown
                    | LifecycleState::AwaitingResources
            ) {
                if let Some(ref goal) = active_goal {
                    self.report_goal_feedback(
                        goal,
                        GoalStatus::Blocked {
                            reason: format!("supervisor state {cur_state:?}"),
                            metadata: serde_json::json!({ "phase": "acquire_work" }),
                        },
                        0,
                        now,
                    )?;
                }
                return Ok(CycleOutcome::IdleRestraint);
            }
            let Some(permit) = self.supervisor.quotas().try_acquire_work() else {
                if let Some(ref goal) = active_goal {
                    self.report_goal_feedback(
                        goal,
                        GoalStatus::Blocked {
                            reason: "work permit quota exhausted".to_string(),
                            metadata: serde_json::json!({ "phase": "acquire_work" }),
                        },
                        0,
                        now,
                    )?;
                }
                return Ok(CycleOutcome::BudgetRestrained);
            };
            signal_permit = Some(permit);
            self.supervisor
                .transition_to(
                    LifecycleState::Evaluating,
                    Some(if active_goal.is_some() {
                        "evaluating ranked goal"
                    } else {
                        "evaluating memory signals"
                    }),
                )
                .await?;
        }
        self.supervisor
            .transition_to(LifecycleState::Reasoning, Some("cognitive reasoning"))
            .await?;

        let reason_out = match self.reasoner.reason(prompt, cancel_rx).await {
            Ok(out) => out,
            Err(err) => {
                if let Some(ref goal) = active_goal {
                    let status = if matches!(err, CognitionError::Cancelled) {
                        GoalStatus::Overridden {
                            reason: err.to_string(),
                            metadata: serde_json::json!({ "phase": "reason" }),
                        }
                    } else {
                        GoalStatus::Blocked {
                            reason: err.to_string(),
                            metadata: serde_json::json!({ "phase": "reason" }),
                        }
                    };
                    if let Err(feedback_err) = self.report_goal_feedback(goal, status, 0, now) {
                        tracing::warn!(
                            error = %feedback_err,
                            "Failed to report goal feedback on reasoner error"
                        );
                    }
                }
                return Err(err);
            }
        };

        // 5. DECIDE & 6. PERSIST & 7. SCHEDULE
        let event_id = claimed.as_ref().map(|(e, _)| e.id);
        let project_id = claimed.as_ref().and_then(|(e, _)| {
            serde_json::from_str::<serde_json::Value>(&e.payload_json)
                .ok()
                .and_then(|v| v.get("project_id").cloned())
                .and_then(|p| serde_json::from_value::<RecordId>(p).ok())
        });
        let useful = self
            .apply_decision(&reason_out.decision, now, event_id, project_id, &hits)
            .await?;

        if let Some(ref goal) = active_goal {
            let status = decision_to_goal_status(&reason_out.decision);
            self.report_goal_feedback(goal, status, reason_out.tokens_used, now)?;
        }

        if was_autonomous || active_goal.is_some() {
            let (action_taken, outcome_label, reason) =
                decision_telemetry_fields(&reason_out.decision);
            let telemetry = ActionTelemetry {
                drive_id: active_goal.as_ref().and_then(|g| g.drive_id),
                drive_label: active_goal.as_ref().map(|g| g.title.clone()),
                goal_id: active_goal.as_ref().map(|g| g.id),
                goal_title: active_goal.as_ref().map(|g| g.title.clone()),
                action_taken: action_taken.to_string(),
                outcome: outcome_label.to_string(),
                reason,
                tokens_used: reason_out.tokens_used,
                observed_at: now,
            };
            self.memory.record_action_telemetry(&telemetry)?;
        }

        {
            let mut b = self.budget.lock().await;
            b.record_cycle(now, reason_out.tokens_used, useful);
        }

        if let Some((ev, permit)) = claimed.take() {
            self.supervisor.complete_event(ev.id, permit).await?;
        } else {
            drop(signal_permit);
            if self.supervisor.quotas().active_work_count() == 0 {
                self.supervisor
                    .transition_to(LifecycleState::Idle, Some("cognitive cycle complete"))
                    .await?;
            }
        }

        let latency_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        info!(
            tokens = reason_out.tokens_used,
            latency_us, useful, "completed bounded cognitive cycle"
        );

        Ok(CycleOutcome::Executed {
            decision: reason_out.decision,
            tokens_used: reason_out.tokens_used,
            latency_us,
        })
    }

    async fn apply_decision(
        &self,
        decision: &CognitiveDecision,
        now: DateTime<Utc>,
        event_id: Option<RecordId>,
        project_id: Option<RecordId>,
        hits: &[MemorySearchHit],
    ) -> Result<bool> {
        match decision {
            CognitiveDecision::StayIdle { .. } => Ok(false),
            CognitiveDecision::RecordInsight {
                content,
                subject_key,
            } => {
                if let Some(ref key) = subject_key {
                    self.memory.supersede_by_subject_key(key, now)?;
                }
                let record = self.memory.write_record(NewMemory {
                    memory_class: MemoryClass::ReflectiveProject,
                    content: content.clone(),
                    subject_key: subject_key.clone(),
                    actor: Actor::Clara,
                    source_provenance: "cognitive_cycle".to_string(),
                    untrusted_source: false,
                    observed_at: now,
                    valid_from: Some(now),
                    valid_until: None,
                    confidence: 0.85,
                    verification_status: VerificationStatus::Verified,
                    access_class: AccessClass::Internal,
                    project_id,
                    event_id,
                    idempotency_key: None,
                })?;
                for hit in hits {
                    self.memory
                        .add_edge(record.id, hit.record.id, EdgeKind::DerivedFrom)?;
                }
                Ok(true)
            }
            CognitiveDecision::ScheduleFollowup {
                kind,
                delay_seconds,
                note,
            } => {
                let min_delay = self.budget.lock().await.limits().min_followup_delay_secs;
                let max_delay = (86_400 * 30).max(min_delay);
                let clamped_delay = (*delay_seconds).clamp(min_delay, max_delay);
                let delay =
                    Duration::try_seconds(clamped_delay).unwrap_or_else(|| Duration::days(30));
                let trigger_at = now
                    .checked_add_signed(delay)
                    .unwrap_or(DateTime::<Utc>::MAX_UTC);
                let payload = serde_json::json!({ "note": note }).to_string();
                self.supervisor
                    .store()
                    .schedule_trigger(None, kind, trigger_at, &payload)?;
                Ok(true)
            }
        }
    }

    fn report_goal_feedback(
        &self,
        goal: &GoalRecord,
        status: GoalStatus,
        tokens_used: usize,
        observed_at: DateTime<Utc>,
    ) -> Result<()> {
        if let Some(ref generator) = self.goal_generator {
            generator.apply_feedback(&GoalFeedback {
                goal_id: goal.id,
                drive_id: goal.drive_id,
                status,
                tokens_used,
                observed_at,
            })?;
        }
        Ok(())
    }
}

fn decision_to_goal_status(decision: &CognitiveDecision) -> GoalStatus {
    match decision {
        CognitiveDecision::RecordInsight { subject_key, .. } => GoalStatus::Complete {
            reason: "recorded cognitive insight".to_string(),
            metadata: serde_json::json!({
                "action": "record_insight",
                "subject_key": subject_key,
            }),
        },
        CognitiveDecision::ScheduleFollowup {
            kind,
            delay_seconds,
            note,
        } => GoalStatus::Complete {
            reason: format!("scheduled followup: {kind}"),
            metadata: serde_json::json!({
                "action": "schedule_followup",
                "kind": kind,
                "delay_seconds": delay_seconds,
                "note": note,
            }),
        },
        CognitiveDecision::StayIdle { reason } => GoalStatus::Blocked {
            reason: reason.clone(),
            metadata: serde_json::json!({
                "action": "stay_idle",
            }),
        },
    }
}

fn decision_telemetry_fields(decision: &CognitiveDecision) -> (&'static str, &'static str, String) {
    match decision {
        CognitiveDecision::StayIdle { reason } => ("stay_idle", "blocked", reason.clone()),
        CognitiveDecision::RecordInsight { subject_key, .. } => (
            "record_insight",
            "complete",
            subject_key.as_ref().map_or_else(
                || "recorded cognitive insight".to_string(),
                |k| format!("recorded cognitive insight for {k}"),
            ),
        ),
        CognitiveDecision::ScheduleFollowup {
            kind,
            delay_seconds,
            note,
        } => (
            "schedule_followup",
            "complete",
            format!("scheduled {kind} in {delay_seconds}s: {note}"),
        ),
    }
}

fn build_retrieval_query(
    event: Option<(&str, &str)>,
    signals: &[MemorySignal],
    goal: Option<&GoalRecord>,
) -> String {
    let mut parts = Vec::new();
    if let Some((kind, payload_json)) = event {
        parts.push(kind.to_string());
        let payload = payload_json.trim();
        if !payload.is_empty() && payload != "{}" {
            parts.push(payload.to_string());
        }
    }
    if let Some(g) = goal {
        parts.push(g.title.clone());
        if !g.rationale.trim().is_empty() {
            parts.push(g.rationale.clone());
        }
        parts.extend(g.domain_tags.iter().cloned());
    }
    for s in signals {
        parts.push(s.summary.clone());
    }
    if parts.is_empty() {
        "active goals".to_string()
    } else {
        parts.join(" ")
    }
}

fn format_reasoning_prompt(
    event: Option<(&str, &str)>,
    signals: &[MemorySignal],
    goal: Option<&GoalRecord>,
    hits: &[clara_memory::MemorySearchHit],
) -> String {
    let mut out = String::new();
    if let Some((kind, payload)) = event {
        let _ = writeln!(out, "Triggered event: {kind} payload={payload}");
    }
    if let Some(g) = goal {
        let _ = writeln!(
            out,
            "Active goal: id={} title={} priority={:.3} rationale={}",
            g.id, g.title, g.priority_score, g.rationale
        );
        if !g.domain_tags.is_empty() {
            let _ = writeln!(out, "Goal domain tags: {}", g.domain_tags.join(", "));
        }
    }
    if !signals.is_empty() {
        out.push_str("Active memory signals:\n");
        for s in signals {
            let _ = writeln!(out, "- {:?}: {}", s.kind, s.summary);
        }
    }
    if !hits.is_empty() {
        out.push_str("Retrieved memories:\n");
        for h in hits {
            let _ = writeln!(
                out,
                "- [{}] {}",
                h.record.memory_class.as_str(),
                h.record.content
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoner::ReasonOutput;
    use clara_memory::LexicalHashEmbedder;
    use clara_supervisor::{ResourceQuota, SupervisorStore};
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::watch;

    struct MockReasoner {
        calls: AtomicUsize,
        decision: CognitiveDecision,
    }

    impl CognitiveReasoner for MockReasoner {
        fn reason<'a>(
            &'a self,
            _prompt: String,
            cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = Result<ReasonOutput>> + Send + 'a>> {
            Box::pin(async move {
                if *cancel_rx.borrow() {
                    return Err(CognitionError::Cancelled);
                }
                self.calls.fetch_add(1, Ordering::Relaxed);
                Ok(ReasonOutput {
                    decision: self.decision.clone(),
                    tokens_used: 32,
                })
            })
        }
    }

    fn setup(
        reasoner: Arc<dyn CognitiveReasoner>,
        budget: CognitiveBudget,
        now: DateTime<Utc>,
    ) -> (Arc<Supervisor>, Arc<MemoryEngine>, CognitiveLoop) {
        let store = Arc::new(SupervisorStore::open_in_memory().unwrap());
        let (sup, _) = Supervisor::start(store, ResourceQuota::default()).unwrap();
        let sup = Arc::new(sup);
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let loop_ctl =
            CognitiveLoop::new(Arc::clone(&sup), Arc::clone(&mem), reasoner, budget, now);
        (sup, mem, loop_ctl)
    }

    #[tokio::test]
    async fn idle_restraint_does_not_invoke_llm() {
        let now = Utc::now();
        let reasoner = Arc::new(MockReasoner {
            calls: AtomicUsize::new(0),
            decision: CognitiveDecision::StayIdle {
                reason: "nothing to do".into(),
            },
        });
        let (_sup, _mem, loop_ctl) = setup(reasoner.clone(), CognitiveBudget::default(), now);

        let outcome = loop_ctl.step(now).await.unwrap();
        assert_eq!(outcome, CycleOutcome::IdleRestraint);
        assert_eq!(reasoner.calls.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn autonomous_wakeup_persists_insight_and_schedules_bounded_followup() {
        let now = Utc::now();
        let reasoner = Arc::new(MockReasoner {
            calls: AtomicUsize::new(0),
            decision: CognitiveDecision::ScheduleFollowup {
                kind: "curiosity_followup".into(),
                delay_seconds: 5, // should be clamped to min_followup_delay_secs (60)
                note: "check topic".into(),
            },
        });
        let (sup, _mem, loop_ctl) = setup(reasoner.clone(), CognitiveBudget::default(), now);

        sup.store()
            .schedule_trigger(None, "morning_wakeup", now, "{}")
            .unwrap();

        let out = loop_ctl.step(now).await.unwrap();
        assert!(matches!(out, CycleOutcome::Executed { .. }));
        assert_eq!(reasoner.calls.load(Ordering::Relaxed), 1);

        // Immediately at now + 10s, followup must NOT fire yet (clamped to >= 60s).
        let out_early = loop_ctl.step(now + Duration::seconds(10)).await.unwrap();
        assert_eq!(out_early, CycleOutcome::IdleRestraint);

        // At now + 60s, followup fires!
        let out_due = loop_ctl.step(now + Duration::seconds(60)).await.unwrap();
        assert!(matches!(out_due, CycleOutcome::Executed { .. }));
        assert_eq!(reasoner.calls.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn active_memory_signal_triggers_insight_and_noop_backoff_prevents_loops() {
        let now = Utc::now();
        // Seed a contradiction in memory so collect_active_signals returns 1 signal.
        let reasoner = Arc::new(MockReasoner {
            calls: AtomicUsize::new(0),
            decision: CognitiveDecision::StayIdle {
                reason: "defer".into(),
            },
        });
        let (_sup, mem, loop_ctl) = setup(
            reasoner.clone(),
            CognitiveBudget {
                max_consecutive_noops: 2,
                ..CognitiveBudget::default()
            },
            now,
        );

        for c in ["claim A", "claim B"] {
            mem.write_record(NewMemory {
                memory_class: MemoryClass::Working,
                content: c.into(),
                subject_key: Some("conflict_x".into()),
                actor: Actor::Clara,
                source_provenance: "test".into(),
                untrusted_source: false,
                observed_at: now,
                valid_from: None,
                valid_until: None,
                confidence: 0.5,
                verification_status: VerificationStatus::Unverified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: None,
            })
            .unwrap();
        }

        assert!(matches!(
            loop_ctl.step(now).await.unwrap(),
            CycleOutcome::Executed { .. }
        ));
        assert!(matches!(
            loop_ctl.step(now).await.unwrap(),
            CycleOutcome::Executed { .. }
        ));
        // 3rd attempt must be restrained by max_consecutive_noops = 2!
        assert_eq!(
            loop_ctl.step(now).await.unwrap(),
            CycleOutcome::BudgetRestrained
        );
        assert_eq!(reasoner.calls.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn simulated_24h_bounded_cognition_stays_within_budget() {
        // Explicit virtual-clock test: 24 hours at 1-minute ticks with a 30 cycles/hr cap.
        let start = Utc::now();
        let reasoner = Arc::new(MockReasoner {
            calls: AtomicUsize::new(0),
            decision: CognitiveDecision::RecordInsight {
                content: "Periodic synthesis recorded.".into(),
                subject_key: None,
            },
        });
        let (sup, _mem, loop_ctl) = setup(
            reasoner.clone(),
            CognitiveBudget {
                max_cycles_per_hour: 4,
                max_tokens_per_hour: 1000,
                min_followup_delay_secs: 60,
                max_consecutive_noops: 3,
            },
            start,
        );

        // Schedule 10 triggers every hour for 24 hours (240 triggers total).
        for h in 0..24 {
            for k in 0..10 {
                let t = start + Duration::hours(h) + Duration::minutes(k * 5);
                sup.store()
                    .schedule_trigger(None, "hourly_probe", t, "{}")
                    .unwrap();
            }
        }

        let mut executed = 0usize;
        for m in 0..(24 * 60) {
            let sim_now = start + Duration::minutes(m);
            if matches!(
                loop_ctl.step(sim_now).await.unwrap(),
                CycleOutcome::Executed { .. }
            ) {
                executed += 1;
            }
        }

        // At most 4 cycles/hr * 24h = 96 cycles executed, never runaway!
        assert_eq!(executed, 96);
        assert_eq!(reasoner.calls.load(Ordering::Relaxed), 96);
    }

    #[tokio::test]
    async fn record_insight_supersedes_subject_key_and_links_provenance() {
        let now = Utc::now();
        let pid = RecordId::new();
        let reasoner = Arc::new(MockReasoner {
            calls: AtomicUsize::new(0),
            decision: CognitiveDecision::RecordInsight {
                content: "Resolved conflict_x: claim B is authoritative.".into(),
                subject_key: Some("conflict_x".into()),
            },
        });
        let (sup, mem, loop_ctl) = setup(reasoner.clone(), CognitiveBudget::default(), now);

        for c in ["conflict_x claim A", "conflict_x claim B"] {
            mem.write_record(NewMemory {
                memory_class: MemoryClass::Working,
                content: c.into(),
                subject_key: Some("conflict_x".into()),
                actor: Actor::Clara,
                source_provenance: "test".into(),
                untrusted_source: false,
                observed_at: now,
                valid_from: None,
                valid_until: None,
                confidence: 0.5,
                verification_status: VerificationStatus::Unverified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: None,
            })
            .unwrap();
        }
        assert!(!mem.collect_active_signals(4).unwrap().is_empty());

        let payload = serde_json::json!({
            "project_id": pid,
            "note": "conflict_x claim"
        })
        .to_string();
        let trigger_id = sup
            .store()
            .schedule_trigger(None, "resolve_conflict", now, &payload)
            .unwrap();

        let outcome = loop_ctl.step(now).await.unwrap();
        assert!(matches!(outcome, CycleOutcome::Executed { .. }));

        // Superseding by subject_key resolves the ContradictionDetected signal.
        assert!(mem.collect_active_signals(4).unwrap().is_empty());

        let hits = mem
            .search_semantic(
                "Resolved conflict_x",
                4,
                AccessClass::Internal,
                false,
                Some(now),
            )
            .unwrap();
        let insight = hits
            .iter()
            .find(|h| h.record.content.contains("Resolved conflict_x"))
            .expect("insight record should be retrievable");
        assert_eq!(insight.record.valid_from, Some(now));
        assert_eq!(insight.record.project_id, Some(pid));
        assert!(insight.record.event_id.is_some());
        assert_ne!(insight.record.event_id, Some(trigger_id)); // event_id is the SupervisorEvent id
        assert!(
            !insight.graph_neighbors.is_empty(),
            "DerivedFrom edges should link insight to retrieved hits"
        );
    }

    #[test]
    fn build_retrieval_query_includes_event_payload() {
        let q = build_retrieval_query(
            Some(("curiosity_followup", r#"{"note":"rust scheduler"}"#)),
            &[],
            None,
        );
        assert!(q.contains("curiosity_followup"));
        assert!(q.contains("rust scheduler"));

        let empty_payload = build_retrieval_query(Some(("morning_wakeup", "{}")), &[], None);
        assert_eq!(empty_payload, "morning_wakeup");
    }

    #[tokio::test]
    async fn goal_generator_drives_autonomous_cycle_feedback_and_telemetry() {
        let now = Utc::now();
        let drive_id = RecordId::new();
        let goals = Arc::new(
            clara_projects::GoalGenerator::open_in_memory(clara_projects::GoalPolicy::default())
                .unwrap(),
        );
        let ingested = goals
            .ingest_drive_signals(
                &[clara_core::DriveSignal {
                    drive_id,
                    title: "Analyze episodic telemetry".to_string(),
                    rationale: "Ensure autonomous actions are logged".to_string(),
                    domain_tags: vec!["telemetry".to_string(), "episodic".to_string()],
                    novelty_score: 0.9,
                    relevance_score: 0.85,
                    urgency_score: 0.7,
                    context_weight: 0.8,
                    emitted_at: now,
                }],
                now,
            )
            .unwrap();
        assert_eq!(ingested.len(), 1);
        let goal_id = ingested[0].id;

        let reasoner = Arc::new(MockReasoner {
            calls: AtomicUsize::new(0),
            decision: CognitiveDecision::RecordInsight {
                content: "Episodic telemetry pipeline verified.".to_string(),
                subject_key: Some("telemetry_audit".to_string()),
            },
        });
        let (_sup, mem, loop_ctl) = setup(reasoner.clone(), CognitiveBudget::default(), now);
        let loop_ctl = loop_ctl.with_goal_generator(Arc::clone(&goals));

        let outcome = loop_ctl.step(now).await.unwrap();
        assert!(matches!(outcome, CycleOutcome::Executed { .. }));
        assert_eq!(reasoner.calls.load(Ordering::Relaxed), 1);

        let updated_goal = goals.get_goal(goal_id).unwrap().unwrap();
        assert_eq!(updated_goal.state, clara_projects::GoalState::Completed);

        let telemetry_hits = mem
            .query_action_telemetry("Analyze episodic telemetry", 5, Some(now))
            .unwrap();
        assert_eq!(telemetry_hits.len(), 1);
        assert_eq!(
            telemetry_hits[0].record.memory_class,
            MemoryClass::Episodic
        );
        assert!(telemetry_hits[0].record.content.contains("record_insight"));
        assert!(telemetry_hits[0].record.content.contains("complete"));
        assert!(telemetry_hits[0]
            .record
            .content
            .contains(&goal_id.to_string()));

        // No more pending goals -> IdleRestraint without invoking LLM.
        let idle = loop_ctl.step(now).await.unwrap();
        assert_eq!(idle, CycleOutcome::IdleRestraint);
        assert_eq!(reasoner.calls.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn reactive_supervisor_event_preempts_goal_generator() {
        let now = Utc::now();
        let goals = Arc::new(
            clara_projects::GoalGenerator::open_in_memory(clara_projects::GoalPolicy::default())
                .unwrap(),
        );
        let goal = goals
            .enqueue_goal(
                "Background curiosity goal",
                "Low priority background",
                vec![],
                0.5,
                None,
                now,
            )
            .unwrap();

        let reasoner = Arc::new(MockReasoner {
            calls: AtomicUsize::new(0),
            decision: CognitiveDecision::RecordInsight {
                content: "Handled reactive interrupt.".to_string(),
                subject_key: None,
            },
        });
        let (sup, _mem, loop_ctl) = setup(reasoner.clone(), CognitiveBudget::default(), now);
        let loop_ctl = loop_ctl.with_goal_generator(Arc::clone(&goals));

        sup.store()
            .schedule_trigger(None, "reactive_interrupt", now, r#"{"urgent":true}"#)
            .unwrap();

        let outcome = loop_ctl.step(now).await.unwrap();
        assert!(matches!(outcome, CycleOutcome::Executed { .. }));

        // Reactive event took priority; the queued goal must still be Pending.
        let untouched = goals.get_goal(goal.id).unwrap().unwrap();
        assert_eq!(untouched.state, clara_projects::GoalState::Pending);
    }

    #[tokio::test]
    async fn stay_idle_marks_goal_blocked_and_emits_telemetry() {
        let now = Utc::now();
        let goals = Arc::new(
            clara_projects::GoalGenerator::open_in_memory(clara_projects::GoalPolicy::default())
                .unwrap(),
        );
        let goal = goals
            .enqueue_goal(
                "Stalled exploration",
                "Waiting on external input",
                vec![],
                0.6,
                None,
                now,
            )
            .unwrap();

        let reasoner = Arc::new(MockReasoner {
            calls: AtomicUsize::new(0),
            decision: CognitiveDecision::StayIdle {
                reason: "insufficient evidence".to_string(),
            },
        });
        let (_sup, mem, loop_ctl) = setup(reasoner, CognitiveBudget::default(), now);
        let loop_ctl = loop_ctl.with_goal_generator(Arc::clone(&goals));

        let outcome = loop_ctl.step(now).await.unwrap();
        assert!(matches!(outcome, CycleOutcome::Executed { .. }));

        let updated = goals.get_goal(goal.id).unwrap().unwrap();
        assert_eq!(updated.state, clara_projects::GoalState::Blocked);
        assert_eq!(
            updated.last_status_reason.as_deref(),
            Some("insufficient evidence")
        );

        let telemetry_hits = mem
            .query_action_telemetry("Stalled exploration", 5, Some(now))
            .unwrap();
        assert_eq!(telemetry_hits.len(), 1);
        assert!(telemetry_hits[0].record.content.contains("stay_idle"));
        assert!(telemetry_hits[0].record.content.contains("blocked"));
    }
}
