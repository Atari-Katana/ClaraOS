//! Central VRAM budget tracker and graceful eviction policy (Phase 1).
//!
//! Coordinates GPU memory allocations across the LLM, embedding models, and
//! voice (TTS/STT) models to prevent OOM crashes on 8GB-16GB GPUs.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{InferenceError, Result};

/// Subsystem category owning a GPU VRAM allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelCategory {
    Llm,
    Embedding,
    VoiceTts,
    VoiceStt,
}

impl ModelCategory {
    /// Eviction priority (higher = evict sooner when VRAM pressure occurs).
    #[must_use]
    pub const fn eviction_rank(self) -> u8 {
        match self {
            Self::VoiceTts => 4,
            Self::VoiceStt => 3,
            Self::Embedding => 2,
            Self::Llm => 1,
        }
    }
}

/// Action taken or recommended by the VRAM eviction policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvictionAction {
    /// Unload idle TTS/STT weights from VRAM.
    UnloadModel {
        id: String,
        category: ModelCategory,
        freed_mib: u64,
    },
    /// Offload embedding model weights from GPU VRAM to host CPU.
    OffloadToCpu {
        id: String,
        freed_mib: u64,
    },
}

/// Result of evaluating whether a requested VRAM allocation fits in budget.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramDecision {
    pub approved: bool,
    pub used_mib: u64,
    pub budget_mib: u64,
    pub requested_mib: u64,
    pub evictions: Vec<EvictionAction>,
}

/// Snapshot of a single tracked VRAM allocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramAllocationSnapshot {
    pub id: String,
    pub category: ModelCategory,
    pub vram_mib: u64,
    pub evictable: bool,
    pub idle_secs: u64,
}

/// Point-in-time snapshot of the central VRAM budget tracker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramBudgetSnapshot {
    pub total_vram_mib: u64,
    pub headroom_mib: u64,
    pub usable_budget_mib: u64,
    pub used_mib: u64,
    pub allocations: Vec<VramAllocationSnapshot>,
}

/// Tracked VRAM allocation entry.
#[derive(Debug, Clone)]
struct VramAllocation {
    id: String,
    category: ModelCategory,
    vram_mib: u64,
    evictable: bool,
    last_used: Instant,
}

/// Async callback for executing a VRAM eviction action on a live subsystem.
pub trait VramEvictionHandler: Send + Sync {
    fn execute_eviction<'a>(
        &'a self,
        action: &'a EvictionAction,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>>;
}

/// Central VRAM budget tracker across LLM, embedding, and voice models.
pub struct VramBudgetTracker {
    total_vram_mib: u64,
    headroom_mib: u64,
    idle_grace: Duration,
    allocations: Mutex<HashMap<String, VramAllocation>>,
    reservation_lock: tokio::sync::Mutex<()>,
}

impl VramBudgetTracker {
    /// Create a tracker for a GPU with `total_vram_mib` and reserved `headroom_mib`.
    #[must_use]
    pub fn new(total_vram_mib: u64, headroom_mib: u64) -> Self {
        Self {
            total_vram_mib,
            headroom_mib,
            idle_grace: Duration::from_secs(30),
            allocations: Mutex::new(HashMap::new()),
            reservation_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Configure how long a model must be idle before it is preferred for eviction.
    #[must_use]
    pub fn with_idle_grace(mut self, idle_grace: Duration) -> Self {
        self.idle_grace = idle_grace;
        self
    }

    /// Usable VRAM budget after subtracting safety headroom.
    #[must_use]
    pub const fn usable_budget_mib(&self) -> u64 {
        self.total_vram_mib.saturating_sub(self.headroom_mib)
    }

    /// Register or update a VRAM allocation.
    pub fn register_allocation(
        &self,
        id: impl Into<String>,
        category: ModelCategory,
        vram_mib: u64,
        evictable: bool,
    ) -> Result<()> {
        let id = id.into();
        let mut guard = self
            .allocations
            .lock()
            .map_err(|_| InferenceError::Process("VRAM tracker mutex poisoned".to_string()))?;
        guard.insert(
            id.clone(),
            VramAllocation {
                id,
                category,
                vram_mib,
                evictable,
                last_used: Instant::now(),
            },
        );
        Ok(())
    }

    /// Update the `last_used` timestamp of an allocation.
    pub fn touch(&self, id: &str) -> Result<()> {
        let mut guard = self
            .allocations
            .lock()
            .map_err(|_| InferenceError::Process("VRAM tracker mutex poisoned".to_string()))?;
        if let Some(entry) = guard.get_mut(id) {
            entry.last_used = Instant::now();
        }
        Ok(())
    }

    /// Release a tracked VRAM allocation.
    pub fn release(&self, id: &str) -> Result<Option<u64>> {
        let mut guard = self
            .allocations
            .lock()
            .map_err(|_| InferenceError::Process("VRAM tracker mutex poisoned".to_string()))?;
        Ok(guard.remove(id).map(|entry| entry.vram_mib))
    }

    /// Current total VRAM used across all tracked allocations.
    pub fn used_mib(&self) -> Result<u64> {
        let guard = self
            .allocations
            .lock()
            .map_err(|_| InferenceError::Process("VRAM tracker mutex poisoned".to_string()))?;
        Ok(guard.values().map(|a| a.vram_mib).sum())
    }

    /// Return whether `id` is currently registered in the tracker.
    pub fn is_registered(&self, id: &str) -> Result<bool> {
        let guard = self
            .allocations
            .lock()
            .map_err(|_| InferenceError::Process("VRAM tracker mutex poisoned".to_string()))?;
        Ok(guard.contains_key(id))
    }

    /// Update the measured VRAM footprint of an existing allocation.
    pub fn update_allocation_mib(&self, id: &str, vram_mib: u64) -> Result<()> {
        let mut guard = self
            .allocations
            .lock()
            .map_err(|_| InferenceError::Process("VRAM tracker mutex poisoned".to_string()))?;
        if let Some(entry) = guard.get_mut(id) {
            entry.vram_mib = vram_mib;
        }
        Ok(())
    }

    /// Capture a point-in-time snapshot of all tracked VRAM allocations.
    pub fn snapshot(&self) -> Result<VramBudgetSnapshot> {
        let now = Instant::now();
        let guard = self
            .allocations
            .lock()
            .map_err(|_| InferenceError::Process("VRAM tracker mutex poisoned".to_string()))?;
        let mut allocations: Vec<VramAllocationSnapshot> = guard
            .values()
            .map(|a| VramAllocationSnapshot {
                id: a.id.clone(),
                category: a.category,
                vram_mib: a.vram_mib,
                evictable: a.evictable,
                idle_secs: now.saturating_duration_since(a.last_used).as_secs(),
            })
            .collect();
        allocations.sort_by(|a, b| a.id.cmp(&b.id));
        let used_mib = allocations.iter().map(|a| a.vram_mib).sum();
        Ok(VramBudgetSnapshot {
            total_vram_mib: self.total_vram_mib,
            headroom_mib: self.headroom_mib,
            usable_budget_mib: self.usable_budget_mib(),
            used_mib,
            allocations,
        })
    }

    /// Evaluate whether `requested_mib` for `requested_category` fits, and compute
    /// a deterministic eviction plan if VRAM is over budget.
    pub fn evaluate_eviction(
        &self,
        requested_mib: u64,
        requested_category: ModelCategory,
    ) -> Result<VramDecision> {
        let budget_mib = self.usable_budget_mib();
        let guard = self
            .allocations
            .lock()
            .map_err(|_| InferenceError::Process("VRAM tracker mutex poisoned".to_string()))?;

        let used_mib: u64 = guard.values().map(|a| a.vram_mib).sum();
        if used_mib.saturating_add(requested_mib) <= budget_mib {
            return Ok(VramDecision {
                approved: true,
                used_mib,
                budget_mib,
                requested_mib,
                evictions: Vec::new(),
            });
        }

        let needed = used_mib
            .saturating_add(requested_mib)
            .saturating_sub(budget_mib);
        let now = Instant::now();

        let mut candidates: Vec<&VramAllocation> = guard
            .values()
            .filter(|a| a.evictable && a.category != requested_category)
            .collect();

        // Sort by: (1) idle beyond grace period, (2) category eviction rank desc,
        // (3) oldest last_used first, (4) id asc for determinism.
        candidates.sort_by(|a, b| {
            let a_idle = now.saturating_duration_since(a.last_used) >= self.idle_grace;
            let b_idle = now.saturating_duration_since(b.last_used) >= self.idle_grace;
            b_idle
                .cmp(&a_idle)
                .then_with(|| b.category.eviction_rank().cmp(&a.category.eviction_rank()))
                .then_with(|| a.last_used.cmp(&b.last_used))
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut freed = 0_u64;
        let mut evictions = Vec::new();
        for cand in candidates {
            if freed >= needed {
                break;
            }
            let action = match cand.category {
                ModelCategory::Embedding => EvictionAction::OffloadToCpu {
                    id: cand.id.clone(),
                    freed_mib: cand.vram_mib,
                },
                ModelCategory::VoiceTts | ModelCategory::VoiceStt | ModelCategory::Llm => {
                    EvictionAction::UnloadModel {
                        id: cand.id.clone(),
                        category: cand.category,
                        freed_mib: cand.vram_mib,
                    }
                }
            };
            freed = freed.saturating_add(cand.vram_mib);
            evictions.push(action);
        }

        Ok(VramDecision {
            approved: freed >= needed,
            used_mib,
            budget_mib,
            requested_mib,
            evictions,
        })
    }

    /// Evaluate and execute evictions via `handler`, then commit the allocation if approved.
    pub async fn ensure_capacity_and_reserve(
        &self,
        id: impl Into<String>,
        category: ModelCategory,
        requested_mib: u64,
        evictable: bool,
        handler: &dyn VramEvictionHandler,
    ) -> Result<VramDecision> {
        let _reserve_guard = self.reservation_lock.lock().await;
        let id = id.into();
        let decision = self.evaluate_eviction(requested_mib, category)?;
        if !decision.approved {
            return Err(InferenceError::Process(format!(
                "insufficient VRAM budget: used={} MiB, requested={} MiB, budget={} MiB",
                decision.used_mib, decision.requested_mib, decision.budget_mib
            )));
        }

        for action in &decision.evictions {
            handler.execute_eviction(action).await?;
            let evicted_id = match action {
                EvictionAction::UnloadModel { id, .. } | EvictionAction::OffloadToCpu { id, .. } => {
                    id.as_str()
                }
            };
            let _ = self.release(evicted_id)?;
        }

        self.register_allocation(id, category, requested_mib, evictable)?;
        Ok(decision)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingHandler {
        calls: AtomicUsize,
    }

    impl VramEvictionHandler for CountingHandler {
        fn execute_eviction<'a>(
            &'a self,
            _action: &'a EvictionAction,
        ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Box::pin(async { Ok(()) })
        }
    }

    #[test]
    fn evicts_idle_voice_before_embedding_on_8gb_gpu() {
        let tracker = VramBudgetTracker::new(8192, 512).with_idle_grace(Duration::ZERO);
        let _ = tracker.register_allocation("llm-main", ModelCategory::Llm, 5500, false);
        let _ = tracker.register_allocation("embed-bge", ModelCategory::Embedding, 1024, true);
        let _ = tracker.register_allocation("voice-tts", ModelCategory::VoiceTts, 900, true);

        let decision = tracker
            .evaluate_eviction(800, ModelCategory::Llm)
            .expect("evaluate_eviction");
        assert!(decision.approved);
        assert_eq!(
            decision.evictions,
            vec![EvictionAction::UnloadModel {
                id: "voice-tts".to_string(),
                category: ModelCategory::VoiceTts,
                freed_mib: 900,
            }]
        );
    }

    #[tokio::test]
    async fn ensure_capacity_and_reserve_offloads_embedding_when_needed() {
        let tracker = VramBudgetTracker::new(8192, 512).with_idle_grace(Duration::ZERO);
        let _ = tracker.register_allocation("llm-main", ModelCategory::Llm, 6000, false);
        let _ = tracker.register_allocation("embed-bge", ModelCategory::Embedding, 1200, true);
        let handler = CountingHandler {
            calls: AtomicUsize::new(0),
        };

        let decision = tracker
            .ensure_capacity_and_reserve("voice-stt", ModelCategory::VoiceStt, 1000, true, &handler)
            .await
            .expect("reserve after offloading embedding");
        assert!(decision.approved);
        assert_eq!(handler.calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            decision.evictions,
            vec![EvictionAction::OffloadToCpu {
                id: "embed-bge".to_string(),
                freed_mib: 1200,
            }]
        );
        assert_eq!(tracker.used_mib().expect("used_mib"), 7000);
    }
}
