//! Bounded priority scheduler and token accounting for shared inference.

use std::any::Any;
use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use tokio::sync::{mpsc, oneshot, watch, Mutex, Notify};

use crate::error::{InferenceError, Result};
use crate::llamacpp::LlamaCppBackend;
use crate::types::{
    ChatMessage, ChatTokenCount, ContextWindowInfo, EngineTelemetry, GenerateRequest,
    GenerateResponse, InferenceBackend, InferencePriority,
};

/// Type-erased RAII permit held by a [`QueuedJob`] while waiting in the scheduler queue.
pub struct QueueSlotPermit(#[allow(dead_code)] Box<dyn Any + Send + Sync>);

impl QueueSlotPermit {
    /// Wrap any `Send + Sync + 'static` RAII guard (such as `clara_supervisor::InferencePermit`).
    #[must_use]
    pub fn new<T: Send + Sync + 'static>(permit: T) -> Self {
        Self(Box::new(permit))
    }
}

/// External queue quota gate (e.g., `QuotaTracker`) coupled to [`InferenceScheduler`].
pub trait InferenceQueueGate: Send + Sync {
    fn try_acquire(&self) -> Option<QueueSlotPermit>;
    fn limit(&self) -> usize;
}

struct ActiveJob {
    priority: InferencePriority,
    cancel_tx: watch::Sender<bool>,
}

struct QueuedJob {
    priority: InferencePriority,
    seq: u64,
    enqueued_at: Instant,
    req: GenerateRequest,
    cancel_rx: watch::Receiver<bool>,
    on_delta: Option<mpsc::Sender<String>>,
    resp_tx: oneshot::Sender<Result<GenerateResponse>>,
    quota_permit: Option<QueueSlotPermit>,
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

/// Shared bounded inference scheduler ensuring agents and Clara share one inference backend.
pub struct InferenceScheduler {
    backend: Arc<dyn InferenceBackend>,
    llamacpp_backend: Option<Arc<LlamaCppBackend>>,
    max_queued: usize,
    queue_gate: Option<Arc<dyn InferenceQueueGate>>,
    queue: Mutex<BinaryHeap<QueuedJob>>,
    active_job: Mutex<Option<ActiveJob>>,
    seq_gen: AtomicU64,
    notify: Notify,
    total_prompt_tokens: AtomicU64,
    total_completion_tokens: AtomicU64,
}

impl InferenceScheduler {
    /// Create a new bounded inference scheduler backed by `LlamaCppBackend`.
    #[must_use]
    pub fn new(backend: Arc<LlamaCppBackend>, max_queued: usize) -> Self {
        let dyn_backend: Arc<dyn InferenceBackend> = Arc::<LlamaCppBackend>::clone(&backend);
        Self {
            backend: dyn_backend,
            llamacpp_backend: Some(backend),
            max_queued: max_queued.max(1),
            queue_gate: None,
            queue: Mutex::new(BinaryHeap::new()),
            active_job: Mutex::new(None),
            seq_gen: AtomicU64::new(0),
            notify: Notify::new(),
            total_prompt_tokens: AtomicU64::new(0),
            total_completion_tokens: AtomicU64::new(0),
        }
    }

    /// Create a new bounded inference scheduler from any [`InferenceBackend`] implementation.
    #[must_use]
    pub fn from_backend(backend: Arc<dyn InferenceBackend>, max_queued: usize) -> Self {
        Self {
            backend,
            llamacpp_backend: None,
            max_queued: max_queued.max(1),
            queue_gate: None,
            queue: Mutex::new(BinaryHeap::new()),
            active_job: Mutex::new(None),
            seq_gen: AtomicU64::new(0),
            notify: Notify::new(),
            total_prompt_tokens: AtomicU64::new(0),
            total_completion_tokens: AtomicU64::new(0),
        }
    }

    /// Attach an external [`InferenceQueueGate`] (such as `QuotaTracker`) to enforce
    /// workspace-wide queued inference limits.
    #[must_use]
    pub fn with_queue_gate(mut self, gate: Arc<dyn InferenceQueueGate>) -> Self {
        self.queue_gate = Some(gate);
        self
    }

    /// Submit a non-streaming generation request into the priority queue and await its response.
    pub async fn submit(
        &self,
        req: GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
    ) -> Result<GenerateResponse> {
        self.enqueue_and_wait(req, cancel_rx, None).await
    }

    /// Submit a streaming generation request into the priority queue and await its response.
    pub async fn submit_stream(
        &self,
        req: GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
        on_delta: mpsc::Sender<String>,
    ) -> Result<GenerateResponse> {
        self.enqueue_and_wait(req, cancel_rx, Some(on_delta)).await
    }

    async fn enqueue_and_wait(
        &self,
        req: GenerateRequest,
        mut cancel_rx: watch::Receiver<bool>,
        on_delta: Option<mpsc::Sender<String>>,
    ) -> Result<GenerateResponse> {
        if *cancel_rx.borrow() {
            return Err(InferenceError::Cancelled);
        }
        let timeout = req.timeout;
        let priority = req.priority;
        let (resp_tx, mut resp_rx) = oneshot::channel();
        {
            let mut q = self.queue.lock().await;
            let mut permit = self.queue_gate.as_ref().and_then(|g| g.try_acquire());
            let gate_saturated = self.queue_gate.is_some() && permit.is_none();
            if q.len() >= self.max_queued || gate_saturated {
                // Prune jobs whose callers already timed out or cancelled before rejecting.
                let live: Vec<QueuedJob> = q
                    .drain()
                    .filter(|j| !j.resp_tx.is_closed() && !*j.cancel_rx.borrow())
                    .collect();
                *q = BinaryHeap::from(live);
                if q.len() >= self.max_queued {
                    return Err(InferenceError::QueueFull(self.max_queued));
                }
                if permit.is_none() {
                    if let Some(ref gate) = self.queue_gate {
                        permit = gate.try_acquire();
                        if permit.is_none() {
                            return Err(InferenceError::QueueFull(gate.limit()));
                        }
                    }
                }
            }
            let seq = self.seq_gen.fetch_add(1, Ordering::Relaxed);
            q.push(QueuedJob {
                priority,
                seq,
                enqueued_at: Instant::now(),
                req,
                cancel_rx: cancel_rx.clone(),
                on_delta,
                resp_tx,
                quota_permit: permit,
            });
        }
        if priority == InferencePriority::UserInterrupt {
            let active = self.active_job.lock().await;
            if let Some(ref job) = *active {
                if job.priority == InferencePriority::Background {
                    let _ = job.cancel_tx.send(true);
                }
            }
        }
        self.notify.notify_one();

        let timeout_sleep = tokio::time::sleep(timeout);
        tokio::pin!(timeout_sleep);
        let mut cancel_closed = false;

        loop {
            tokio::select! {
                res = &mut resp_rx => {
                    return res.map_err(|_| InferenceError::Cancelled)?;
                }
                res = cancel_rx.changed(), if !cancel_closed => {
                    if res.is_err() {
                        cancel_closed = true;
                    }
                    if *cancel_rx.borrow() {
                        return Err(InferenceError::Cancelled);
                    }
                }
                () = &mut timeout_sleep => {
                    return Err(InferenceError::Timeout(
                        u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
                    ));
                }
            }
        }
    }

    /// Drain one highest-priority request from the queue and execute it against the backend.
    pub async fn process_next(&self) -> bool {
        let job = {
            let mut q = self.queue.lock().await;
            q.pop()
        };
        let Some(mut job) = job else {
            return false;
        };
        drop(job.quota_permit.take());

        if job.resp_tx.is_closed() || *job.cancel_rx.borrow() {
            let _ = job.resp_tx.send(Err(InferenceError::Cancelled));
            return true;
        }
        if let Err(err) = self.backend.ensure_loaded().await {
            let _ = job.resp_tx.send(Err(err));
            return true;
        }

        let queue_wait_ms = job.enqueued_at.elapsed().as_secs_f64() * 1000.0;
        let (effective_cancel_tx, effective_cancel_rx) = watch::channel(false);
        {
            let mut active = self.active_job.lock().await;
            *active = Some(ActiveJob {
                priority: job.priority,
                cancel_tx: effective_cancel_tx.clone(),
            });
        }
        if job.priority == InferencePriority::Background {
            let has_interrupt = self
                .queue
                .lock()
                .await
                .peek()
                .is_some_and(|queued| queued.priority == InferencePriority::UserInterrupt);
            if has_interrupt {
                let _ = effective_cancel_tx.send(true);
            }
        }

        let mut caller_cancel_rx = job.cancel_rx;
        let forward_cancel_tx = effective_cancel_tx.clone();
        let cancel_forwarder = tokio::spawn(async move {
            loop {
                if *caller_cancel_rx.borrow() {
                    let _ = forward_cancel_tx.send(true);
                    break;
                }
                if caller_cancel_rx.changed().await.is_err() {
                    break;
                }
            }
        });

        let mut res = match job.on_delta {
            Some(on_delta) => {
                self.backend
                    .generate_stream(&job.req, effective_cancel_rx, on_delta)
                    .await
            }
            None => self.backend.generate(&job.req, effective_cancel_rx).await,
        };

        cancel_forwarder.abort();
        *self.active_job.lock().await = None;

        if let Ok(ref mut ok) = res {
            ok.scheduler_queue_wait_ms = queue_wait_ms;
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

    /// Access the underlying `llama.cpp` backend, if constructed with [`InferenceScheduler::new`].
    #[must_use]
    pub fn backend(&self) -> Option<&Arc<LlamaCppBackend>> {
        self.llamacpp_backend.as_ref()
    }

    /// Access the underlying trait-object inference backend.
    #[must_use]
    pub fn dyn_backend(&self) -> &Arc<dyn InferenceBackend> {
        &self.backend
    }

    /// Introspect the active backend's context window capacity.
    #[must_use]
    pub fn context_window(&self) -> ContextWindowInfo {
        self.backend.context_window()
    }

    /// Query KV-cache and radix-cache telemetry from the active backend.
    pub async fn kv_cache_metrics(&self) -> Result<EngineTelemetry> {
        self.backend.kv_cache_metrics().await
    }

    /// Count or estimate prompt tokens for `messages` via the active backend.
    pub async fn count_chat_tokens(&self, messages: &[ChatMessage]) -> Result<ChatTokenCount> {
        self.backend.count_chat_tokens(messages).await
    }

    /// Run the scheduler worker loop until `shutdown_rx` signals `true`.
    pub async fn run_worker(&self, mut shutdown_rx: watch::Receiver<bool>) {
        loop {
            while self.process_next().await {
                if *shutdown_rx.borrow() {
                    return;
                }
            }
            if *shutdown_rx.borrow() {
                return;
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
    use crate::llamacpp::LlamaCppConfig;
    use crate::types::TokenCountMethod;
    use std::future::Future;
    use std::pin::Pin;
    use std::time::Duration;
    use tempfile::TempDir;

    #[tokio::test]
    async fn queue_enforces_capacity_and_priority_order() {
        let tmp = TempDir::new().unwrap();
        let cfg = LlamaCppConfig::isolated(tmp.path(), None, 2048).unwrap();
        let backend = Arc::new(LlamaCppBackend::new(cfg));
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
                enqueued_at: Instant::now(),
                req: req1,
                cancel_rx: rx.clone(),
                on_delta: None,
                resp_tx: tx1,
                quota_permit: None,
            });
            q.push(QueuedJob {
                priority: req2.priority,
                seq: 1,
                enqueued_at: Instant::now(),
                req: req2,
                cancel_rx: rx.clone(),
                on_delta: None,
                resp_tx: tx2,
                quota_permit: None,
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
                enqueued_at: Instant::now(),
                req: GenerateRequest::default(),
                cancel_rx: rx.clone(),
                on_delta: None,
                resp_tx: t1,
                quota_permit: None,
            });
            q.push(QueuedJob {
                priority: InferencePriority::Normal,
                seq: 3,
                enqueued_at: Instant::now(),
                req: GenerateRequest::default(),
                cancel_rx: rx.clone(),
                on_delta: None,
                resp_tx: t2,
                quota_permit: None,
            });
        }
        let err = sched
            .submit(GenerateRequest::default(), rx)
            .await
            .unwrap_err();
        assert!(matches!(err, InferenceError::QueueFull(2)));
    }

    struct MockBackend;

    impl InferenceBackend for MockBackend {
        fn generate<'a>(
            &'a self,
            _req: &'a GenerateRequest,
            _cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse>> + Send + 'a>> {
            Box::pin(async {
                Ok(GenerateResponse {
                    content: "ok".to_string(),
                    finish_reason: Some("stop".to_string()),
                    usage: crate::types::TokenUsage {
                        prompt_tokens: 3,
                        completion_tokens: 2,
                        total_tokens: 5,
                    },
                    ttft_ms: 2.0,
                    total_ms: 2.0,
                    decode_tps: 100.0,
                    backend_ttft_ms: None,
                    scheduler_queue_wait_ms: 0.0,
                    end_to_end_tps: Some(1000.0),
                    engine_decode_tps: None,
                    reasoning_tokens: 0,
                    token_count_method: TokenCountMethod::BackendUsage,
                    cancellation_delay_ms: None,
                })
            })
        }

        fn generate_stream<'a>(
            &'a self,
            _req: &'a GenerateRequest,
            _cancel_rx: watch::Receiver<bool>,
            on_delta: mpsc::Sender<String>,
        ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse>> + Send + 'a>> {
            Box::pin(async move {
                let _ = on_delta.send("hello ".to_string()).await;
                let _ = on_delta.send("world".to_string()).await;
                Ok(GenerateResponse {
                    content: "hello world".to_string(),
                    finish_reason: Some("stop".to_string()),
                    usage: crate::types::TokenUsage {
                        prompt_tokens: 4,
                        completion_tokens: 2,
                        total_tokens: 6,
                    },
                    ttft_ms: 1.5,
                    total_ms: 5.0,
                    decode_tps: 285.7,
                    backend_ttft_ms: Some(1.5),
                    scheduler_queue_wait_ms: 0.0,
                    end_to_end_tps: Some(400.0),
                    engine_decode_tps: Some(285.7),
                    reasoning_tokens: 0,
                    token_count_method: TokenCountMethod::BackendUsage,
                    cancellation_delay_ms: None,
                })
            })
        }
    }

    #[tokio::test]
    async fn from_backend_executes_and_accounts_tokens() {
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend);
        let sched = Arc::new(InferenceScheduler::from_backend(backend, 4));
        assert!(sched.backend().is_none());

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let worker_sched = Arc::clone(&sched);
        let worker = tokio::spawn(async move {
            worker_sched.run_worker(shutdown_rx).await;
        });

        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let resp = sched
            .submit(GenerateRequest::default(), cancel_rx)
            .await
            .unwrap();
        assert_eq!(resp.content, "ok");
        assert_eq!(sched.token_totals(), (3, 2));

        let _ = shutdown_tx.send(true);
        let _ = worker.await;
    }

    #[tokio::test]
    async fn submit_stream_delivers_deltas_and_records_timings() {
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend);
        let sched = Arc::new(InferenceScheduler::from_backend(backend, 4));

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let worker_sched = Arc::clone(&sched);
        let worker = tokio::spawn(async move {
            worker_sched.run_worker(shutdown_rx).await;
        });

        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let (delta_tx, mut delta_rx) = mpsc::channel(16);
        let resp = sched
            .submit_stream(GenerateRequest::default(), cancel_rx, delta_tx)
            .await
            .unwrap();

        let mut streamed = String::new();
        while let Some(chunk) = delta_rx.recv().await {
            streamed.push_str(&chunk);
        }

        assert_eq!(streamed, "hello world");
        assert_eq!(resp.content, "hello world");
        assert_eq!(resp.backend_ttft_ms, Some(1.5));
        assert!(resp.scheduler_queue_wait_ms >= 0.0);
        assert_eq!(sched.token_totals(), (4, 2));

        let _ = shutdown_tx.send(true);
        let _ = worker.await;
    }

    struct PreemptibleMockBackend {
        bg_started_tx: Notify,
    }

    impl InferenceBackend for PreemptibleMockBackend {
        fn generate<'a>(
            &'a self,
            req: &'a GenerateRequest,
            mut cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse>> + Send + 'a>> {
            Box::pin(async move {
                if req.priority == InferencePriority::Background {
                    self.bg_started_tx.notify_one();
                    loop {
                        if *cancel_rx.borrow() {
                            return Err(InferenceError::Cancelled);
                        }
                        if cancel_rx.changed().await.is_err() {
                            return Err(InferenceError::Cancelled);
                        }
                    }
                }
                Ok(GenerateResponse {
                    content: "foreground".to_string(),
                    finish_reason: Some("stop".to_string()),
                    usage: crate::types::TokenUsage {
                        prompt_tokens: 2,
                        completion_tokens: 1,
                        total_tokens: 3,
                    },
                    ttft_ms: 1.0,
                    total_ms: 1.0,
                    decode_tps: 1000.0,
                    backend_ttft_ms: None,
                    scheduler_queue_wait_ms: 0.0,
                    end_to_end_tps: Some(1000.0),
                    engine_decode_tps: None,
                    reasoning_tokens: 0,
                    token_count_method: TokenCountMethod::BackendUsage,
                    cancellation_delay_ms: None,
                })
            })
        }

        fn generate_stream<'a>(
            &'a self,
            req: &'a GenerateRequest,
            cancel_rx: watch::Receiver<bool>,
            _on_delta: mpsc::Sender<String>,
        ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse>> + Send + 'a>> {
            self.generate(req, cancel_rx)
        }
    }

    #[tokio::test]
    async fn user_interrupt_preempts_background_job() {
        let backend = Arc::new(PreemptibleMockBackend {
            bg_started_tx: Notify::new(),
        });
        let dyn_backend: Arc<dyn InferenceBackend> = Arc::<PreemptibleMockBackend>::clone(&backend);
        let sched = Arc::new(InferenceScheduler::from_backend(dyn_backend, 8));

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let worker_sched = Arc::clone(&sched);
        let worker = tokio::spawn(async move {
            worker_sched.run_worker(shutdown_rx).await;
        });

        let (_bg_tx, bg_rx) = watch::channel(false);
        let bg_sched = Arc::clone(&sched);
        let bg_handle = tokio::spawn(async move {
            let req = GenerateRequest {
                priority: InferencePriority::Background,
                timeout: Duration::from_secs(5),
                ..Default::default()
            };
            bg_sched.submit(req, bg_rx).await
        });

        backend.bg_started_tx.notified().await;

        let (_fg_tx, fg_rx) = watch::channel(false);
        let fg_req = GenerateRequest {
            priority: InferencePriority::UserInterrupt,
            timeout: Duration::from_secs(2),
            ..Default::default()
        };
        let started = Instant::now();
        let fg_resp = sched.submit(fg_req, fg_rx).await.unwrap();
        assert_eq!(fg_resp.content, "foreground");
        assert!(started.elapsed() < Duration::from_millis(500));

        let bg_res = bg_handle.await.unwrap();
        assert!(matches!(bg_res, Err(InferenceError::Cancelled)));

        let _ = shutdown_tx.send(true);
        let _ = worker.await;
    }

    #[tokio::test]
    async fn non_streaming_generate_leaves_backend_ttft_none() {
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend);
        let sched = Arc::new(InferenceScheduler::from_backend(backend, 4));

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let worker_sched = Arc::clone(&sched);
        let worker = tokio::spawn(async move {
            worker_sched.run_worker(shutdown_rx).await;
        });

        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let resp = sched
            .submit(GenerateRequest::default(), cancel_rx)
            .await
            .unwrap();
        assert_eq!(resp.backend_ttft_ms, None);

        let _ = shutdown_tx.send(true);
        let _ = worker.await;
    }
}
