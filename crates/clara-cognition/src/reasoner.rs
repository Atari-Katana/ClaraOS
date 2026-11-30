//! Reasoning interface connecting `clara-cognition` to `InferenceScheduler` (Dreadnought).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use clara_core::config::{AutonomyConfig, PersonaConfig};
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

/// Structured output contract appended to the autonomous cognitive system prompt.
pub const COGNITIVE_OUTPUT_CONTRACT: &str = "\
Respond with one JSON object: \
{\"action\":\"stay_idle\",\"reason\":\"...\"} or \
{\"action\":\"record_insight\",\"content\":\"...\",\"subject_key\":null} or \
{\"action\":\"schedule_followup\",\"kind\":\"...\",\"delay_seconds\":60,\"note\":\"...\"}.";

/// Production reasoner backed by `InferenceScheduler` (Dreadnought).
pub struct DreadnoughtReasoner {
    scheduler: Arc<InferenceScheduler>,
    model_name: String,
    max_tokens: usize,
    timeout: Duration,
    persona_name: String,
    persona: PersonaConfig,
    autonomy: AutonomyConfig,
}

impl DreadnoughtReasoner {
    /// Create a new Dreadnought-backed reasoner with default Clara Pennington persona config.
    #[must_use]
    pub fn new(
        scheduler: Arc<InferenceScheduler>,
        model_name: impl Into<String>,
        max_tokens: usize,
        timeout: Duration,
    ) -> Self {
        Self::with_persona(
            scheduler,
            model_name,
            max_tokens,
            timeout,
            "Clara Pennington",
            PersonaConfig::default(),
        )
    }

    /// Create a Dreadnought-backed reasoner bound to the configured `PersonaConfig`.
    #[must_use]
    pub fn with_persona(
        scheduler: Arc<InferenceScheduler>,
        model_name: impl Into<String>,
        max_tokens: usize,
        timeout: Duration,
        persona_name: impl Into<String>,
        persona: PersonaConfig,
    ) -> Self {
        Self {
            scheduler,
            model_name: model_name.into(),
            max_tokens,
            timeout,
            persona_name: persona_name.into(),
            persona,
            autonomy: AutonomyConfig::default(),
        }
    }

    /// Bind an explicit [`AutonomyConfig`] to this reasoner.
    #[must_use]
    pub fn with_autonomy(mut self, autonomy: AutonomyConfig) -> Self {
        self.autonomy = autonomy;
        self
    }

    /// Assemble the full autonomous cognitive system prompt (identity + biography + cognitive
    /// instructions + authoritative autonomy policy + structured output contract).
    #[must_use]
    pub fn system_prompt(&self) -> String {
        self.persona.assemble_cognitive_system_prompt_with_autonomy(
            &self.persona_name,
            COGNITIVE_OUTPUT_CONTRACT,
            &self.autonomy,
        )
    }
}

impl CognitiveReasoner for DreadnoughtReasoner {
    fn reason<'a>(
        &'a self,
        prompt: String,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<ReasonOutput>> + Send + 'a>> {
        Box::pin(async move {
            let sys_prompt = self.system_prompt();
            let req = GenerateRequest {
                model: self.model_name.clone(),
                messages: vec![ChatMessage::system(sys_prompt), ChatMessage::user(prompt)],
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
/// `StayIdle` when empty or unparseable without promoting arbitrary text to `RecordInsight`.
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
    CognitiveDecision::StayIdle {
        reason: "unparseable model response".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clara_inference::{InferenceScheduler, LlamaCppBackend};

    #[test]
    fn reasoner_uses_shared_identity_bio_and_cognitive_contract() {
        let backend = Arc::new(LlamaCppBackend::connect_existing(
            "http://127.0.0.1:8080",
            2048,
        ));
        let scheduler = Arc::new(InferenceScheduler::new(backend, 4));
        let reasoner = DreadnoughtReasoner::with_persona(
            scheduler,
            "default",
            128,
            Duration::from_secs(30),
            "Clara Pennington",
            PersonaConfig::default(),
        );
        let sys = reasoner.system_prompt();
        assert!(sys.contains("Clara Pennington"));
        assert!(sys.contains("New Victoria Short Line Railway"));
        assert!(sys.contains("ONE BOUNDED CYCLE"));
        assert!(sys.contains("AUTHORITATIVE AUTONOMY POLICY"));
        assert!(sys.contains("Standing autonomous initiative is ENABLED"));
        assert!(sys.contains("RUNTIME OUTPUT CONTRACT"));
        assert!(sys.contains("\"action\":\"stay_idle\""));
        assert!(!sys.contains("VOICE AND PRESENCE"));
    }

    #[test]
    fn reasoner_respects_explicit_autonomy_config() {
        let backend = Arc::new(LlamaCppBackend::connect_existing(
            "http://127.0.0.1:8080",
            2048,
        ));
        let scheduler = Arc::new(InferenceScheduler::new(backend, 4));
        let reasoner = DreadnoughtReasoner::with_persona(
            scheduler,
            "default",
            128,
            Duration::from_secs(30),
            "Clara Pennington",
            PersonaConfig::default(),
        )
        .with_autonomy(AutonomyConfig {
            enabled: false,
            ..AutonomyConfig::default()
        });
        let sys = reasoner.system_prompt();
        assert!(sys.contains("AUTHORITATIVE AUTONOMY POLICY"));
        assert!(sys.contains("PAUSED/DISABLED"));
    }

    #[test]
    fn parse_decision_valid_json_variants() {
        assert_eq!(
            parse_decision_or_insight(r#"{"action":"stay_idle","reason":"quiet"}"#),
            CognitiveDecision::StayIdle {
                reason: "quiet".into(),
            }
        );
        assert_eq!(
            parse_decision_or_insight(
                r#"```json
{"action":"record_insight","content":"observed pattern","subject_key":"pat_1"}
```"#
            ),
            CognitiveDecision::RecordInsight {
                content: "observed pattern".into(),
                subject_key: Some("pat_1".into()),
            }
        );
        assert_eq!(
            parse_decision_or_insight(
                r#"{"action":"schedule_followup","kind":"probe","delay_seconds":120,"note":"recheck"}"#
            ),
            CognitiveDecision::ScheduleFollowup {
                kind: "probe".into(),
                delay_seconds: 120,
                note: "recheck".into(),
            }
        );
    }

    #[test]
    fn parse_decision_rejects_unparseable_and_refusal_prose_to_stay_idle() {
        for raw in [
            "",
            "   ",
            "I'm sorry, I cannot assist with that request.",
            "{not valid json}",
            r#"{"unexpected":"object"}"#,
        ] {
            let parsed = parse_decision_or_insight(raw);
            assert!(
                matches!(parsed, CognitiveDecision::StayIdle { .. }),
                "expected StayIdle for {raw:?}, got {parsed:?}"
            );
        }
    }
}
