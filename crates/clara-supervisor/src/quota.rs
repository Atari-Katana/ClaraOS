//! Resource quota enforcement for the Cognitive Supervisor.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

/// Default tumbling window duration for `max_events_per_window` (60 seconds).
pub const DEFAULT_EVENT_WINDOW_SECS: i64 = 60;

/// Configured concurrency and budget quotas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceQuota {
    /// Maximum concurrent active tasks/events being executed.
    pub max_concurrent_work: usize,
    /// Maximum queued inference requests allowed simultaneously.
    pub max_queued_inference: usize,
    /// Maximum events dispatched per cognitive window before yielding.
    pub max_events_per_window: usize,
}

impl Default for ResourceQuota {
    fn default() -> Self {
        Self {
            max_concurrent_work: 4,
            max_queued_inference: 16,
            max_events_per_window: 64,
        }
    }
}

#[derive(Debug)]
struct EventWindow {
    window_start: Option<DateTime<Utc>>,
    dispatched: usize,
    window_duration: Duration,
}

impl EventWindow {
    fn roll_if_expired(&mut self, now: DateTime<Utc>) {
        match self.window_start {
            Some(start) if now.signed_duration_since(start) >= self.window_duration => {
                self.window_start = Some(now);
                self.dispatched = 0;
            }
            None => {
                self.window_start = Some(now);
                self.dispatched = 0;
            }
            Some(_) => {}
        }
    }
}

/// Lock-free atomic tracker for active resource usage and per-window event dispatch.
#[derive(Debug, Clone)]
pub struct QuotaTracker {
    quota: ResourceQuota,
    active_work: Arc<AtomicUsize>,
    queued_inference: Arc<AtomicUsize>,
    event_window: Arc<Mutex<EventWindow>>,
}

impl QuotaTracker {
    /// Create a new quota tracker with the default 60-second event window.
    #[must_use]
    pub fn new(quota: ResourceQuota) -> Self {
        Self::with_event_window(quota, Duration::seconds(DEFAULT_EVENT_WINDOW_SECS))
    }

    /// Create a new quota tracker with an explicit event window duration.
    #[must_use]
    pub fn with_event_window(quota: ResourceQuota, window_duration: Duration) -> Self {
        Self {
            quota,
            active_work: Arc::new(AtomicUsize::new(0)),
            queued_inference: Arc::new(AtomicUsize::new(0)),
            event_window: Arc::new(Mutex::new(EventWindow {
                window_start: None,
                dispatched: 0,
                window_duration: window_duration.max(Duration::seconds(1)),
            })),
        }
    }

    /// Try to acquire one work execution slot. Returns `None` if at capacity.
    #[must_use]
    pub fn try_acquire_work(&self) -> Option<WorkPermit> {
        let mut cur = self.active_work.load(Ordering::Acquire);
        loop {
            if cur >= self.quota.max_concurrent_work {
                return None;
            }
            match self.active_work.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(WorkPermit {
                        counter: Arc::clone(&self.active_work),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Try to acquire one queued inference slot. Returns `None` if at capacity.
    #[must_use]
    pub fn try_acquire_queued_inference(&self) -> Option<InferencePermit> {
        let mut cur = self.queued_inference.load(Ordering::Acquire);
        loop {
            if cur >= self.quota.max_queued_inference {
                return None;
            }
            match self.queued_inference.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(InferencePermit {
                        counter: Arc::clone(&self.queued_inference),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Check whether `max_events_per_window` has remaining capacity at `now`.
    #[must_use]
    pub fn has_event_window_capacity(&self, now: DateTime<Utc>) -> bool {
        let mut guard = self
            .event_window
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.roll_if_expired(now);
        guard.dispatched < self.quota.max_events_per_window
    }

    /// Record one dispatched event in the current window at `now`.
    pub fn record_event_dispatched(&self, now: DateTime<Utc>) {
        let mut guard = self
            .event_window
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.roll_if_expired(now);
        guard.dispatched = guard.dispatched.saturating_add(1);
    }

    /// Number of events dispatched in the current window at `now`.
    #[must_use]
    pub fn events_dispatched_in_window(&self, now: DateTime<Utc>) -> usize {
        let mut guard = self
            .event_window
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.roll_if_expired(now);
        guard.dispatched
    }

    /// Current active work count.
    #[must_use]
    pub fn active_work_count(&self) -> usize {
        self.active_work.load(Ordering::Acquire)
    }

    /// Current queued inference count.
    #[must_use]
    pub fn queued_inference_count(&self) -> usize {
        self.queued_inference.load(Ordering::Acquire)
    }

    /// Configured quota limits.
    #[must_use]
    pub const fn limits(&self) -> ResourceQuota {
        self.quota
    }
}

/// RAII permit that releases a work slot on drop.
#[derive(Debug)]
pub struct WorkPermit {
    counter: Arc<AtomicUsize>,
}

impl Drop for WorkPermit {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII permit that releases a queued inference slot on drop.
#[derive(Debug)]
pub struct InferencePermit {
    counter: Arc<AtomicUsize>,
}

impl Drop for InferencePermit {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_enforces_limit_and_releases_on_drop() {
        let tracker = QuotaTracker::new(ResourceQuota {
            max_concurrent_work: 2,
            max_queued_inference: 4,
            max_events_per_window: 10,
        });

        let p1 = tracker.try_acquire_work().unwrap();
        let p2 = tracker.try_acquire_work().unwrap();
        assert!(tracker.try_acquire_work().is_none());
        assert_eq!(tracker.active_work_count(), 2);

        drop(p1);
        assert_eq!(tracker.active_work_count(), 1);
        let p3 = tracker.try_acquire_work().unwrap();
        assert_eq!(tracker.active_work_count(), 2);
        drop(p2);
        drop(p3);
        assert_eq!(tracker.active_work_count(), 0);
    }
}
