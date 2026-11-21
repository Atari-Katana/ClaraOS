//! Bounded priority scheduler and token accounting for shared inference.

use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use tokio::sync::{oneshot, watch, Mutex, Notify};

use crate::dreadnought::DreadnoughtBackend;
use crate::error::{InferenceError, Result};
use crate::types::{GenerateRequest, GenerateResponse, InferencePriority};

struct QueuedJob {
    priority: InferencePriority,
    seq: u64,
    req: GenerateRequest,
    cancel_rx: watch::Receiver<bool>,
    resp_tx: oneshot::Sender<Result<GenerateResponse>>,
}

impl PartialEq for QueuedJob {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.seq == other.seq
    }
}
impl Eq for QueuedJob {}
impl PartialOrd for QueuedJob {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}
impl Ord for QueuedJob {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.seq.cmp(&self.seq)) // FIFO within same priority
    }
}

/// Shared bounded inference scheduler ensuring agents and Clara share one Dreadnought instance.
pub struct InferenceScheduler {
    backend: Arc<DreadnoughtBackend>,
    max_queued: usize,
    queue: Mutex<BinaryHeap<QueuedJob>>,
    seq_gen: AtomicU64,
    notify: Notify,
    total_prompt_tokens: AtomicU64,
    total_completion_tokens: AtomicU64,
}

impl InferenceScheduler {
    /// Create a new bounded inference scheduler.
    #[must_use]
    pub fn new(backend: Arc<DreadnoughtBackend>, max_queued: usize) -> Self {
        Self {
            backend,
            max_queued: max_queued.max(1),
            queue: Mutex::new(BinaryHeap::new()),
            seq_gen: AtomicU64::new(0),
            notify: Notify::new(),
            total_prompt_tokens: AtomicU64::new(0),
            total_completion_tokens: AtomicU64::new(0),
        }
    }

    /// Submit a generation request into the priority queue and await its response.
    pub async fn submit(
        &self,
        req: GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
    ) -> Result<GenerateResponse> {
        let (resp_tx, resp_rx) = oneshot::channel();
        {
            let mut q = self.queue.lock().await;
            if q.len() >= self.max_queued {
                return Err(InferenceError::QueueFull(self.max_queued));
            }
            let seq = self.seq_gen.fetch_add(1, Ordering::Relaxed);
            q.push(QueuedJob {
                priority: req.priority,
                seq,
                req,
                cancel_rx,
                resp_tx,
            });
        }
        self.notify.notify_one();
        resp_rx.await.map_err(|_| InferenceError::Cancelled)?
    }

    /// Drain one highest-priority request from the queue and execute it against Dreadnought.
    pub async fn process_next(&self) -> bool {
        let job = {
            let mut q = self.queue.lock().await;
            q.pop()
        };
        let Some(job) = job else {
            return false;
        };

        let res = self.backend.generate(&job.req, job.cancel_rx).await;
        if let Ok(ref ok) = res {
            self.total_prompt_tokens
                .fetch_add(ok.usage.prompt_tokens as u64, Ordering::Relaxed);
            self.total_completion_tokens
                .fetch_add(ok.usage.completion_tokens as u64, Ordering::Relaxed);
        }
        let _ = job.resp_tx.send(res);
        true
    }

    /// Total accounted prompt and completion tokens across all completed jobs.
    #[must_use]
    pub fn token_totals(&self) -> (u64, u64) {
        (
            self.total_prompt_tokens.load(Ordering::Relaxed),
            self.total_completion_tokens.load(Ordering::Relaxed),
        )
    }

    /// Access the underlying Dreadnought backend.
    #[must_use]
    pub const fn backend(&self) -> &Arc<DreadnoughtBackend> {
        &self.backend
    }

    /// Run the scheduler worker loop until `shutdown_rx` signals `true`.
    pub async fn run_worker(&self, mut shutdown_rx: watch::Receiver<bool>) {
        loop {
            while self.process_next().await {
                if *shutdown_rx.borrow() {
                    return;
                }
            }
            tokio::select! {
                () = self.notify.notified() => {}
                res = shutdown_rx.changed() => {
                    if res.is_err() || *shutdown_rx.borrow() {
                        return;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dreadnought::DreadnoughtConfig;
    use tempfile::TempDir;

    #[tokio::test]
    async fn queue_enforces_capacity_and_priority_order() {
        let tmp = TempDir::new().unwrap();
        let cfg = DreadnoughtConfig::isolated(tmp.path(), None, 2048).unwrap();
        let backend = Arc::new(DreadnoughtBackend::new(cfg));
        let sched = InferenceScheduler::new(backend, 2);

        let (_tx, rx) = watch::channel(false);
        let req1 = GenerateRequest {
            priority: InferencePriority::Background,
            ..Default::default()
        };
        let req2 = GenerateRequest {
            priority: InferencePriority::UserInterrupt,
            ..Default::default()
        };

        let (tx1, _rx1) = oneshot::channel();
        let (tx2, _rx2) = oneshot::channel();
        {
            let mut q = sched.queue.lock().await;
            q.push(QueuedJob {
                priority: req1.priority,
                seq: 0,
                req: req1,
                cancel_rx: rx.clone(),
                resp_tx: tx1,
            });
            q.push(QueuedJob {
                priority: req2.priority,
                seq: 1,
                req: req2,
                cancel_rx: rx.clone(),
                resp_tx: tx2,
            });
            assert_eq!(q.pop().unwrap().priority, InferencePriority::UserInterrupt);
            assert_eq!(q.pop().unwrap().priority, InferencePriority::Background);
        }

        // Capacity check via submit when full
        let (t1, _r1) = oneshot::channel();
        let (t2, _r2) = oneshot::channel();
        {
            let mut q = sched.queue.lock().await;
            q.push(QueuedJob {
                priority: InferencePriority::Normal,
                seq: 2,
                req: GenerateRequest::default(),
                cancel_rx: rx.clone(),
                resp_tx: t1,
            });
            q.push(QueuedJob {
                priority: InferencePriority::Normal,
                seq: 3,
                req: GenerateRequest::default(),
                cancel_rx: rx.clone(),
                resp_tx: t2,
            });
        }
        let err = sched
            .submit(GenerateRequest::default(), rx)
            .await
            .unwrap_err();
        assert!(matches!(err, InferenceError::QueueFull(2)));
    }
}
