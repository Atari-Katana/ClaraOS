//! Resource quota enforcement for the Cognitive Supervisor.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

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

/// Lock-free atomic tracker for active resource usage.
#[derive(Debug, Clone)]
pub struct QuotaTracker {
    quota: ResourceQuota,
    active_work: Arc<AtomicUsize>,
    queued_inference: Arc<AtomicUsize>,
}

impl QuotaTracker {
    /// Create a new quota tracker.
    #[must_use]
    pub fn new(quota: ResourceQuota) -> Self {
        Self {
            quota,
            active_work: Arc::new(AtomicUsize::new(0)),
            queued_inference: Arc::new(AtomicUsize::new(0)),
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
