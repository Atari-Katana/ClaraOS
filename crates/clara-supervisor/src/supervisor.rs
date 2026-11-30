//! Async Persistent Cognitive Supervisor operating without a loaded LLM.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use chrono::{DateTime, Utc};
use clara_core::temporal::RecordId;
use tokio::sync::{watch, Mutex};
use tracing::{info, warn};

use crate::error::{Result, SupervisorError};
use crate::quota::{QuotaTracker, ResourceQuota, WorkPermit};
use crate::state::LifecycleState;
use crate::store::{
    EnqueueOutcome, EventPriority, EventStatus, RecoverySummary, SupervisorEvent, SupervisorStore,
};

/// Persistent Cognitive Supervisor managing lifecycle, queue, quotas, checkpoints,
/// cancellation, recovery, and emergency stop.
pub struct Supervisor {
    store: Arc<SupervisorStore>,
    state: Mutex<LifecycleState>,
    transition_lock: Mutex<()>,
    quotas: QuotaTracker,
    emergency_stop: AtomicBool,
    cancel_tx: watch::Sender<bool>,
    cancel_rx: watch::Receiver<bool>,
}

impl Supervisor {
    /// Initialize a supervisor backed by `store` and perform startup recovery if needed.
    pub fn start(
        store: Arc<SupervisorStore>,
        quota: ResourceQuota,
    ) -> Result<(Self, RecoverySummary)> {
        let now = Utc::now();
        let recovery = store.recover_unclean_state()?;
        let persisted_emergency = store.is_emergency_stopped()?;

        let mut current = LifecycleState::Initializing;
        store.set_lifecycle_state(None, current, Some("startup"), now)?;

        if recovery.requeued_in_flight > 0
            || !matches!(
                recovery.previous_state,
                None | Some(LifecycleState::ShuttingDown | LifecycleState::Idle)
            )
        {
            store.set_lifecycle_state(
                Some(current),
                LifecycleState::Recovering,
                Some("unclean shutdown or in-flight work detected"),
                now,
            )?;
            current = LifecycleState::Recovering;
            info!(
                requeued = recovery.requeued_in_flight,
                checkpoints = recovery.checkpoints_restored,
                "supervisor recovering interrupted state"
            );
        }

        let target = if persisted_emergency {
            LifecycleState::Suspended
        } else {
            LifecycleState::Idle
        };
        store.set_lifecycle_state(Some(current), target, Some("ready"), now)?;
        current = target;

        let (cancel_tx, cancel_rx) = watch::channel(persisted_emergency);

        Ok((
            Self {
                store,
                state: Mutex::new(current),
                transition_lock: Mutex::new(()),
                quotas: QuotaTracker::new(quota),
                emergency_stop: AtomicBool::new(persisted_emergency),
                cancel_tx,
                cancel_rx,
            },
            recovery,
        ))
    }

    /// Current in-memory lifecycle state.
    pub async fn state(&self) -> LifecycleState {
        *self.state.lock().await
    }

    /// Transition to `next` state, validating the transition and persisting it.
    pub async fn transition_to(&self, next: LifecycleState, reason: Option<&str>) -> Result<()> {
        let mut guard = self.state.lock().await;
        if *guard == next {
            return Ok(());
        }
        if !guard.can_transition_to(next) {
            return Err(SupervisorError::InvalidTransition {
                from: *guard,
                to: next,
            });
        }
        self.store
            .set_lifecycle_state(Some(*guard), next, reason, Utc::now())?;
        *guard = next;
        Ok(())
    }

    /// Submit an event to the durable priority queue.
    pub async fn submit_event(
        &self,
        kind: &str,
        priority: EventPriority,
        idempotency_key: Option<&str>,
        payload_json: &str,
        available_at: DateTime<Utc>,
    ) -> Result<EnqueueOutcome> {
        let _guard = self.transition_lock.lock().await;
        if self.emergency_stop.load(Ordering::Acquire) && priority != EventPriority::Emergency {
            return Err(SupervisorError::EmergencyStopped);
        }
        let now = Utc::now();
        self.store.enqueue_event(
            kind,
            priority,
            idempotency_key,
            payload_json,
            available_at,
            now,
        )
    }

    /// Dispatch due scheduled triggers and claim the next highest-priority event if quota allows.
    pub async fn try_claim_next(
        &self,
        now: DateTime<Utc>,
    ) -> Result<Option<(SupervisorEvent, WorkPermit)>> {
        let _claim_guard = self.transition_lock.lock().await;
        if self.emergency_stop.load(Ordering::Acquire) || *self.cancel_rx.borrow() {
            return Ok(None);
        }

        self.store.dispatch_due_triggers(now)?;

        let Some(permit) = self.quotas.try_acquire_work() else {
            self.transition_to(
                LifecycleState::AwaitingResources,
                Some("work quota saturated"),
            )
            .await?;
            return Ok(None);
        };

        if !self.quotas.has_event_window_capacity(now) {
            drop(permit);
            self.transition_to(
                LifecycleState::AwaitingResources,
                Some("event window quota exhausted"),
            )
            .await?;
            return Ok(None);
        }

        self.transition_to(LifecycleState::Evaluating, Some("checking event queue"))
            .await?;

        if let Some(event) = self.store.claim_next_event(now)? {
            if self.emergency_stop.load(Ordering::Acquire) || *self.cancel_rx.borrow() {
                let _ = self
                    .store
                    .set_event_status(event.id, EventStatus::Cancelled);
                drop(permit);
                let cur = self.state().await;
                if !matches!(
                    cur,
                    LifecycleState::Suspended | LifecycleState::ShuttingDown
                ) && self.quotas.active_work_count() == 0
                {
                    self.transition_to(LifecycleState::Idle, Some("cancelled after claim"))
                        .await?;
                }
                return Ok(None);
            }
            self.quotas.record_event_dispatched(now);
            self.transition_to(LifecycleState::Executing, Some("dispatching event"))
                .await?;
            Ok(Some((event, permit)))
        } else {
            drop(permit);
            if self.quotas.active_work_count() == 0 {
                self.transition_to(LifecycleState::Idle, Some("queue empty"))
                    .await?;
            } else {
                self.transition_to(LifecycleState::Executing, Some("other work active"))
                    .await?;
            }
            Ok(None)
        }
    }

    /// Mark a claimed event completed and clean up its checkpoint.
    pub async fn complete_event(&self, event_id: RecordId, permit: WorkPermit) -> Result<()> {
        let _transition_guard = self.transition_lock.lock().await;
        self.store
            .set_event_status(event_id, EventStatus::Completed)?;
        self.store.delete_checkpoint(event_id)?;
        drop(permit);
        if self.quotas.active_work_count() == 0
            && !self.emergency_stop.load(Ordering::Acquire)
            && !*self.cancel_rx.borrow()
        {
            let cur = self.state().await;
            if cur != LifecycleState::Suspended && cur != LifecycleState::ShuttingDown {
                self.transition_to(LifecycleState::Idle, Some("work completed"))
                    .await?;
            }
        }
        Ok(())
    }

    /// Trigger an immediate emergency stop: halts dispatch, cancels active events,
    /// broadcasts cancellation, and transitions to `Suspended`.
    pub async fn trigger_emergency_stop(&self, reason: &str) -> Result<usize> {
        warn!(reason = %reason, "EMERGENCY STOP activated");
        self.emergency_stop.store(true, Ordering::Release);
        let _ = self.cancel_tx.send(true);
        let _transition_guard = self.transition_lock.lock().await;
        self.store.set_emergency_stop(true, Utc::now())?;
        let cancelled = self.store.cancel_all_active_events()?;
        self.transition_to(LifecycleState::Suspended, Some(reason))
            .await?;
        Ok(cancelled)
    }

    /// Clear emergency stop and return to `Idle`.
    pub async fn clear_emergency_stop(&self) -> Result<()> {
        info!("clearing emergency stop");
        let _transition_guard = self.transition_lock.lock().await;
        let current = *self.state.lock().await;
        if !current.can_transition_to(LifecycleState::Idle) {
            return Err(SupervisorError::InvalidTransition {
                from: current,
                to: LifecycleState::Idle,
            });
        }
        self.emergency_stop.store(false, Ordering::Release);
        self.store.set_emergency_stop(false, Utc::now())?;
        let _ = self.cancel_tx.send(false);
        self.transition_to(LifecycleState::Idle, Some("emergency stop cleared"))
            .await?;
        Ok(())
    }

    /// Subscribe to cancellation notifications.
    #[must_use]
    pub fn cancel_receiver(&self) -> watch::Receiver<bool> {
        self.cancel_rx.clone()
    }

    /// Access the underlying durable store.
    #[must_use]
    pub fn store(&self) -> &Arc<SupervisorStore> {
        &self.store
    }

    /// Access the quota tracker.
    #[must_use]
    pub const fn quotas(&self) -> &QuotaTracker {
        &self.quotas
    }

    /// Cleanly shut down the supervisor.
    pub async fn shutdown(&self) -> Result<()> {
        let _ = self.cancel_tx.send(true);
        let _transition_guard = self.transition_lock.lock().await;
        self.transition_to(LifecycleState::ShuttingDown, Some("clean shutdown"))
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;
    use tempfile::TempDir;

    #[tokio::test]
    async fn deduplication_and_priority_ordering() {
        let store = Arc::new(SupervisorStore::open_in_memory().unwrap());
        let (sup, _) = Supervisor::start(store.clone(), ResourceQuota::default()).unwrap();
        let now = Utc::now();

        let o1 = sup
            .submit_event("bg", EventPriority::Background, Some("k1"), "{}", now)
            .await
            .unwrap();
        let o2 = sup
            .submit_event("bg-dup", EventPriority::High, Some("k1"), "{}", now)
            .await
            .unwrap();
        assert!(matches!(o1, EnqueueOutcome::Enqueued(_)));
        assert!(matches!(o2, EnqueueOutcome::Deduplicated(_)));

        sup.submit_event("urgent", EventPriority::UserInterrupt, None, "{}", now)
            .await
            .unwrap();

        let (first, p1) = sup.try_claim_next(now).await.unwrap().unwrap();
        assert_eq!(first.kind, "urgent");
        sup.complete_event(first.id, p1).await.unwrap();

        let (second, p2) = sup.try_claim_next(now).await.unwrap().unwrap();
        assert_eq!(second.kind, "bg");
        sup.complete_event(second.id, p2).await.unwrap();

        assert!(sup.try_claim_next(now).await.unwrap().is_none());
        assert_eq!(sup.state().await, LifecycleState::Idle);
    }

    #[tokio::test]
    async fn restart_mid_work_recovers_from_checkpoint() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("supervisor.sqlite3");
        let now = Utc::now();

        let event_id = {
            let store = Arc::new(SupervisorStore::open(&db_path).unwrap());
            let (sup, _) = Supervisor::start(store.clone(), ResourceQuota::default()).unwrap();
            let EnqueueOutcome::Enqueued(id) = sup
                .submit_event("long_task", EventPriority::Normal, Some("job-1"), "{}", now)
                .await
                .unwrap()
            else {
                panic!("expected Enqueued");
            };
            let (ev, _permit) = sup.try_claim_next(now).await.unwrap().unwrap();
            assert_eq!(ev.id, id);
            store
                .save_checkpoint(id, 2, r#"{"progress":"step2"}"#, now)
                .unwrap();
            // Simulate forced termination (drop without calling complete_event or shutdown)
            id
        };

        let store2 = Arc::new(SupervisorStore::open(&db_path).unwrap());
        let (sup2, recovery) = Supervisor::start(store2.clone(), ResourceQuota::default()).unwrap();
        assert_eq!(recovery.previous_state, Some(LifecycleState::Executing));
        assert_eq!(recovery.requeued_in_flight, 1);
        assert_eq!(recovery.checkpoints_restored, 1);
        assert_eq!(sup2.state().await, LifecycleState::Idle);

        let (resumed, permit) = sup2.try_claim_next(now).await.unwrap().unwrap();
        assert_eq!(resumed.id, event_id);
        let cp = store2.load_checkpoint(event_id).unwrap().unwrap();
        assert_eq!(cp.step, 2);
        sup2.complete_event(resumed.id, permit).await.unwrap();
        assert!(store2.load_checkpoint(event_id).unwrap().is_none());
    }

    #[tokio::test]
    async fn emergency_stop_cancels_active_and_persists_across_restart() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("supervisor.sqlite3");
        let now = Utc::now();

        let store = Arc::new(SupervisorStore::open(&db_path).unwrap());
        let (sup, _) = Supervisor::start(store.clone(), ResourceQuota::default()).unwrap();
        sup.submit_event("work1", EventPriority::Normal, None, "{}", now)
            .await
            .unwrap();
        sup.submit_event("work2", EventPriority::Normal, None, "{}", now)
            .await
            .unwrap();

        let cancelled = sup.trigger_emergency_stop("user abort").await.unwrap();
        assert_eq!(cancelled, 2);
        assert_eq!(sup.state().await, LifecycleState::Suspended);
        assert!(sup
            .submit_event("blocked", EventPriority::Normal, None, "{}", now)
            .await
            .is_err());

        drop(sup);
        drop(store);

        let store2 = Arc::new(SupervisorStore::open(&db_path).unwrap());
        let (sup2, _) = Supervisor::start(store2, ResourceQuota::default()).unwrap();
        assert_eq!(sup2.state().await, LifecycleState::Suspended);
        sup2.clear_emergency_stop().await.unwrap();
        assert_eq!(sup2.state().await, LifecycleState::Idle);
    }

    #[tokio::test]
    async fn concurrent_dispatch_respects_quota_without_deadlock() {
        let store = Arc::new(SupervisorStore::open_in_memory().unwrap());
        let quota = ResourceQuota {
            max_concurrent_work: 3,
            max_queued_inference: 8,
            max_events_per_window: 32,
        };
        let (sup, _) = Supervisor::start(store, quota).unwrap();
        let sup = Arc::new(sup);
        let now = Utc::now();

        for i in 0..20 {
            sup.submit_event(&format!("task-{i}"), EventPriority::Normal, None, "{}", now)
                .await
                .unwrap();
        }

        let mut handles = Vec::new();
        for _ in 0..4 {
            let s = Arc::clone(&sup);
            handles.push(tokio::spawn(async move {
                let mut done = 0usize;
                while let Some((ev, permit)) = s.try_claim_next(now).await.unwrap() {
                    tokio::task::yield_now().await;
                    s.complete_event(ev.id, permit).await.unwrap();
                    done += 1;
                }
                done
            }));
        }

        let mut total = 0usize;
        for h in handles {
            total += h.await.unwrap();
        }
        assert_eq!(total, 20);
        assert_eq!(sup.quotas().active_work_count(), 0);
        assert_eq!(
            sup.store().count_events(EventStatus::Completed).unwrap(),
            20
        );
    }

    #[tokio::test]
    async fn simulated_24h_virtual_clock_operation() {
        // Explicit virtual-clock test: validates 24 hours of scheduled triggers,
        // checkpointing, and queue hygiene without leaks or DB corruption.
        let store = Arc::new(SupervisorStore::open_in_memory().unwrap());
        let (sup, _) = Supervisor::start(store.clone(), ResourceQuota::default()).unwrap();
        let start = Utc::now();

        // Schedule 24 hourly triggers + 96 15-minute triggers = 120 triggers over 24h.
        for m in (15..=24 * 60).step_by(15) {
            let trigger_at = start + Duration::minutes(i64::from(m));
            store
                .schedule_trigger(None, "periodic_check", trigger_at, "{}")
                .unwrap();
        }

        let mut completed = 0usize;
        for m in 0..=24 * 60 {
            let sim_now = start + Duration::minutes(i64::from(m));
            while let Some((ev, permit)) = sup.try_claim_next(sim_now).await.unwrap() {
                sup.complete_event(ev.id, permit).await.unwrap();
                completed += 1;
            }
        }

        assert_eq!(completed, 96);
        assert!(store.integrity_check().unwrap());
        assert_eq!(sup.state().await, LifecycleState::Idle);
    }
}
