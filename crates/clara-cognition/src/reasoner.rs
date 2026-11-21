//! Reasoning interface connecting `clara-cognition` to `InferenceScheduler` (Dreadnought).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use clara_inference::{ChatMessage, GenerateRequest, InferencePriority, InferenceScheduler};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::error::Result;

/// Structured decision produced by the Reason phase.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum CognitiveDecision {
    StayIdle {
        reason: String,
    },
    RecordInsight {
        content: String,
        subject_key: Option<String>,
    },
    ScheduleFollowup {
        kind: String,
        delay_seconds: i64,
        note: String,
    },
}

/// Output of a reasoning step including token accounting.
#[derive(Debug, Clone)]
pub struct ReasonOutput {
    pub decision: CognitiveDecision,
    pub tokens_used: usize,
}

/// Trait abstracting reasoning execution (implemented by `DreadnoughtReasoner` in production
/// and deterministic test doubles in unit tests).
pub trait CognitiveReasoner: Send + Sync {
    fn reason<'a>(
        &'a self,
        prompt: String,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<ReasonOutput>> + Send + 'a>>;
}

/// Production reasoner backed by `InferenceScheduler` (Dreadnought).
pub struct DreadnoughtReasoner {
    scheduler: Arc<InferenceScheduler>,
    model_name: String,
    max_tokens: usize,
    timeout: Duration,
}

impl DreadnoughtReasoner {
    /// Create a new Dreadnought-backed reasoner.
    #[must_use]
    pub fn new(
        scheduler: Arc<InferenceScheduler>,
        model_name: impl Into<String>,
        max_tokens: usize,
        timeout: Duration,
    ) -> Self {
        Self {
            scheduler,
            model_name: model_name.into(),
            max_tokens,
            timeout,
        }
    }
}

impl CognitiveReasoner for DreadnoughtReasoner {
    fn reason<'a>(
        &'a self,
        prompt: String,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<ReasonOutput>> + Send + 'a>> {
        Box::pin(async move {
            let req = GenerateRequest {
                model: self.model_name.clone(),
                messages: vec![
                    ChatMessage::system(
                        "You are Clara Pennington's bounded cognitive evaluator. \
                         Respond with one JSON object: \
                         {\"action\":\"stay_idle\",\"reason\":\"...\"} or \
                         {\"action\":\"record_insight\",\"content\":\"...\",\"subject_key\":null} or \
                         {\"action\":\"schedule_followup\",\"kind\":\"...\",\"delay_seconds\":60,\"note\":\"...\"}.",
                    ),
                    ChatMessage::user(prompt),
                ],
                max_tokens: self.max_tokens,
                temperature: 0.0,
                stop_token_ids: Vec::new(),
                priority: InferencePriority::Background,
                timeout: self.timeout,
            };

            let resp = self.scheduler.submit(req, cancel_rx).await?;
            let decision = parse_decision_or_insight(&resp.content);
            Ok(ReasonOutput {
                decision,
                tokens_used: resp.usage.total_tokens.max(1),
            })
        })
    }
}

/// Parse a structured JSON decision from model output, falling back safely to
/// `RecordInsight` (or `StayIdle` if empty) without failing the cycle.
#[must_use]
pub fn parse_decision_or_insight(raw: &str) -> CognitiveDecision {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return CognitiveDecision::StayIdle {
            reason: "empty model response".to_string(),
        };
    }
    if let Ok(parsed) = serde_json::from_str::<CognitiveDecision>(trimmed) {
        return parsed;
    }
    // Try extracting a JSON object substring if wrapped in markdown/text.
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if start < end {
            if let Ok(parsed) = serde_json::from_str::<CognitiveDecision>(&trimmed[start..=end]) {
                return parsed;
            }
        }
    }
    CognitiveDecision::RecordInsight {
        content: trimmed.to_string(),
        subject_key: None,
    }
}
