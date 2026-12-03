//! Grounded, homeostatic affective state and emotional-cognitive modulation for `ClaraOS`.
//!
//! Clara's affective state tracks valence, arousal, dominance, warmth, curiosity, and concern
//! in bounded intervals and decays smoothly toward a calm, warm, curious baseline over time.
//! It modulates motivational drive weighting, memory salience, and conversational tone without
//! manufacturing artificial crises or overriding factual/governor constraints.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::autonomy::GoalStatus;

/// Discrete, human-readable affective label derived deterministically from [`AffectiveState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmotionLabel {
    Calm,
    Curious,
    Engaged,
    Warm,
    Focused,
    Concerned,
    Reflective,
    Playful,
}

impl EmotionLabel {
    /// Canonical `snake_case` label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Calm => "calm",
            Self::Curious => "curious",
            Self::Engaged => "engaged",
            Self::Warm => "warm",
            Self::Focused => "focused",
            Self::Concerned => "concerned",
            Self::Reflective => "reflective",
            Self::Playful => "playful",
        }
    }

    /// Parse a stored label string.
    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "calm" => Some(Self::Calm),
            "curious" => Some(Self::Curious),
            "engaged" => Some(Self::Engaged),
            "warm" => Some(Self::Warm),
            "focused" => Some(Self::Focused),
            "concerned" => Some(Self::Concerned),
            "reflective" => Some(Self::Reflective),
            "playful" => Some(Self::Playful),
            _ => None,
        }
    }
}

/// Bounded multidimensional affective state with homeostatic baseline regulation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AffectiveState {
    /// Hedonic tone in `[-1.0, 1.0]` (baseline `0.15`).
    pub valence: f64,
    /// Activation / alertness in `[0.0, 1.0]` (baseline `0.30`).
    pub arousal: f64,
    /// Grounded agency / confidence in `[0.0, 1.0]` (baseline `0.60`).
    pub dominance: f64,
    /// Interpersonal warmth / care in `[0.0, 1.0]` (baseline `0.65`).
    pub warmth: f64,
    /// Epistemic curiosity / exploratory drive in `[0.0, 1.0]` (baseline `0.55`).
    pub curiosity: f64,
    /// Grounded concern on errors, blockers, or storage pressure in `[0.0, 1.0]` (baseline `0.10`).
    pub concern: f64,
    /// Timestamp of last update or homeostatic decay.
    pub updated_at: DateTime<Utc>,
}

impl Default for AffectiveState {
    fn default() -> Self {
        Self {
            valence: 0.15,
            arousal: 0.30,
            dominance: 0.60,
            warmth: 0.65,
            curiosity: 0.55,
            concern: 0.10,
            updated_at: Utc::now(),
        }
    }
}

/// Real system/interaction events that shift [`AffectiveState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AffectiveTrigger {
    UserMessage {
        sentiment_hint: f64,
        is_question: bool,
        is_correction: bool,
    },
    GoalOutcome {
        status: GoalStatus,
        drive_relevance: f64,
    },
    MemoryConsolidation {
        consolidated_count: usize,
        promoted_patterns: usize,
        contradictions: usize,
    },
    StoragePressure {
        used_ratio: f64,
        high_water_exceeded: bool,
    },
    SystemError {
        severity: f64,
    },
    IdleDecay,
}

/// Deterministic record of an affective state transition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmotionTransition {
    pub previous_label: EmotionLabel,
    pub new_label: EmotionLabel,
    pub state: AffectiveState,
    pub trigger_kind: String,
    pub observed_at: DateTime<Utc>,
}

impl AffectiveState {
    /// Clamp all dimensions to their valid bounded ranges, replacing non-finite values with baseline.
    pub fn clamp_in_place(&mut self) {
        let base = Self::default();
        self.valence = if self.valence.is_finite() {
            self.valence.clamp(-1.0, 1.0)
        } else {
            base.valence
        };
        self.arousal = if self.arousal.is_finite() {
            self.arousal.clamp(0.0, 1.0)
        } else {
            base.arousal
        };
        self.dominance = if self.dominance.is_finite() {
            self.dominance.clamp(0.0, 1.0)
        } else {
            base.dominance
        };
        self.warmth = if self.warmth.is_finite() {
            self.warmth.clamp(0.0, 1.0)
        } else {
            base.warmth
        };
        self.curiosity = if self.curiosity.is_finite() {
            self.curiosity.clamp(0.0, 1.0)
        } else {
            base.curiosity
        };
        self.concern = if self.concern.is_finite() {
            self.concern.clamp(0.0, 1.0)
        } else {
            base.concern
        };
    }

    /// Derive the dominant [`EmotionLabel`] from current dimensions.
    #[must_use]
    pub fn label(&self) -> EmotionLabel {
        if self.concern >= 0.48 && self.valence < 0.05 {
            EmotionLabel::Concerned
        } else if self.curiosity >= 0.68 && self.arousal >= 0.35 {
            EmotionLabel::Curious
        } else if self.valence >= 0.45 && self.arousal >= 0.48 && self.warmth >= 0.60 {
            EmotionLabel::Playful
        } else if self.warmth >= 0.72 && self.valence >= 0.20 {
            EmotionLabel::Warm
        } else if self.arousal >= 0.50 && self.dominance >= 0.55 {
            EmotionLabel::Focused
        } else if self.arousal >= 0.38 && self.valence >= 0.15 {
            EmotionLabel::Engaged
        } else if self.arousal < 0.25 && self.curiosity >= 0.45 {
            EmotionLabel::Reflective
        } else {
            EmotionLabel::Calm
        }
    }

    /// Smoothly decay all dimensions toward the homeostatic baseline based on elapsed time.
    /// Half-life is 30 minutes (`1800` seconds).
    pub fn decay_toward_baseline(&mut self, now: DateTime<Utc>) {
        let elapsed_secs = (now - self.updated_at).num_seconds().max(0);
        if elapsed_secs == 0 {
            return;
        }
        let half_life_secs = 1800.0_f64;
        #[allow(clippy::cast_precision_loss)]
        let factor = 0.5_f64.powf(elapsed_secs as f64 / half_life_secs);
        let base = Self::default();
        self.valence = base.valence + (self.valence - base.valence) * factor;
        self.arousal = base.arousal + (self.arousal - base.arousal) * factor;
        self.dominance = base.dominance + (self.dominance - base.dominance) * factor;
        self.warmth = base.warmth + (self.warmth - base.warmth) * factor;
        self.curiosity = base.curiosity + (self.curiosity - base.curiosity) * factor;
        self.concern = base.concern + (self.concern - base.concern) * factor;
        self.updated_at = now;
        self.clamp_in_place();
    }

    /// Apply a real [`AffectiveTrigger`] after decaying toward baseline up to `now`.
    #[allow(clippy::too_many_lines)]
    pub fn apply_trigger(
        &mut self,
        trigger: &AffectiveTrigger,
        now: DateTime<Utc>,
    ) -> EmotionTransition {
        let previous_label = self.label();
        self.decay_toward_baseline(now);

        let trigger_kind = match trigger {
            AffectiveTrigger::UserMessage {
                sentiment_hint,
                is_question,
                is_correction,
            } => {
                let hint = if sentiment_hint.is_finite() {
                    sentiment_hint.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                self.valence += hint * 0.18;
                self.warmth += 0.05 + hint.max(0.0) * 0.10;
                self.arousal += 0.08;
                if *is_question {
                    self.curiosity += 0.14;
                }
                if *is_correction {
                    self.arousal += 0.06;
                    self.concern += 0.08;
                    self.dominance -= 0.04;
                } else {
                    self.concern -= 0.04;
                }
                "user_message".to_string()
            }
            AffectiveTrigger::GoalOutcome {
                status,
                drive_relevance,
            } => {
                let rel = if drive_relevance.is_finite() {
                    drive_relevance.clamp(0.0, 1.0)
                } else {
                    0.5
                };
                match status {
                    GoalStatus::Complete { .. } => {
                        self.valence += 0.12 * (0.5 + rel);
                        self.dominance += 0.08;
                        self.concern -= 0.10;
                        self.arousal += 0.04;
                    }
                    GoalStatus::Blocked { .. } => {
                        self.valence -= 0.08;
                        self.concern += 0.14;
                        self.dominance -= 0.05;
                        self.curiosity += 0.05;
                    }
                    GoalStatus::Overridden { .. } => {
                        self.arousal += 0.05;
                        self.dominance -= 0.02;
                    }
                }
                format!("goal_{}", status.as_str())
            }
            AffectiveTrigger::MemoryConsolidation {
                consolidated_count,
                promoted_patterns,
                contradictions,
            } => {
                if *consolidated_count > 0 || *promoted_patterns > 0 {
                    self.valence += 0.08;
                    self.dominance += 0.06;
                    self.arousal -= 0.04;
                }
                if *contradictions > 0 {
                    self.curiosity += 0.12;
                    self.concern += 0.08;
                }
                "memory_consolidation".to_string()
            }
            AffectiveTrigger::StoragePressure {
                used_ratio,
                high_water_exceeded,
            } => {
                if *high_water_exceeded {
                    let ratio = if used_ratio.is_finite() {
                        used_ratio.clamp(0.0, 1.0)
                    } else {
                        0.85
                    };
                    self.concern += 0.10 + ratio * 0.10;
                    self.valence -= 0.05;
                } else {
                    self.concern -= 0.03;
                }
                "storage_pressure".to_string()
            }
            AffectiveTrigger::SystemError { severity } => {
                let sev = if severity.is_finite() {
                    severity.clamp(0.0, 1.0)
                } else {
                    0.5
                };
                self.concern += 0.18 * sev;
                self.valence -= 0.10 * sev;
                self.arousal += 0.10 * sev;
                "system_error".to_string()
            }
            AffectiveTrigger::IdleDecay => "idle_decay".to_string(),
        };

        self.updated_at = now;
        self.clamp_in_place();
        let new_label = self.label();

        EmotionTransition {
            previous_label,
            new_label,
            state: *self,
            trigger_kind,
            observed_at: now,
        }
    }

    /// Compute motivational drive modulation `(curiosity_multiplier, caution_boost)`
    /// for `GoalGenerator` and `CuriosityEngine`.
    #[must_use]
    pub fn motivational_modulation(&self) -> (f64, f64) {
        let defaults = Self::default();
        let curiosity = if self.curiosity.is_finite() {
            self.curiosity
        } else {
            defaults.curiosity
        };
        let concern = if self.concern.is_finite() {
            self.concern
        } else {
            defaults.concern
        };
        let curiosity_mult = (0.85 + curiosity * 0.40 - concern * 0.15).clamp(0.65, 1.25);
        let caution_boost = (concern * 0.30).clamp(0.0, 0.30);
        (curiosity_mult, caution_boost)
    }

    /// Compute emotional salience `[0.0, 1.0]` for memory encoding and retrieval congruence.
    #[must_use]
    pub fn salience(&self) -> f64 {
        let raw = 0.45 * self.valence.abs() + 0.35 * self.arousal + 0.20 * self.concern;
        if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.25
        }
    }

    /// Concise, grounded affective-state context block for prompt assembly.
    #[must_use]
    pub fn prompt_guidance(&self) -> String {
        format!(
            "[AFFECTIVE_STATE label={} valence={:.2} arousal={:.2} warmth={:.2} curiosity={:.2} concern={:.2}]",
            self.label().as_str(),
            self.valence,
            self.arousal,
            self.warmth,
            self.curiosity,
            self.concern,
        )
    }
}

/// Lightweight lexical sentiment & intent heuristic for user messages (never grants authority).
#[must_use]
pub fn classify_user_message_trigger(text: &str) -> AffectiveTrigger {
    let lower = text.trim().to_ascii_lowercase();
    let is_question = lower.contains('?')
        || lower.starts_with("what ")
        || lower.starts_with("why ")
        || lower.starts_with("how ")
        || lower.starts_with("can you ");
    let is_correction = lower.starts_with("correction:")
        || lower.starts_with("actually,")
        || lower.starts_with("actually ")
        || lower.contains("that's wrong")
        || lower.contains("not right");

    let positive_markers = [
        "thank",
        "thanks",
        "great",
        "awesome",
        "nice",
        "love",
        "good",
        "helpful",
        "appreciate",
    ];
    let negative_markers = [
        "broken", "failed", "error", "crash", "bug", "stuck", "wrong", "annoying", "bad",
    ];
    let pos_hits = positive_markers
        .iter()
        .filter(|m| lower.contains(**m))
        .count();
    let neg_hits = negative_markers
        .iter()
        .filter(|m| lower.contains(**m))
        .count();

    #[allow(clippy::cast_precision_loss)]
    let sentiment_hint = ((pos_hits as f64) * 0.25 - (neg_hits as f64) * 0.25).clamp(-1.0, 1.0);

    AffectiveTrigger::UserMessage {
        sentiment_hint,
        is_question,
        is_correction,
    }
}

#[cfg(test)]
mod tests {
    use chrono::Duration;

    use super::*;

    #[test]
    fn triggers_shift_state_and_decay_restores_baseline() {
        let t0 = Utc::now();
        let mut state = AffectiveState {
            updated_at: t0,
            ..Default::default()
        };
        assert_eq!(state.label(), EmotionLabel::Calm);

        let tr = state.apply_trigger(
            &AffectiveTrigger::UserMessage {
                sentiment_hint: 0.8,
                is_question: true,
                is_correction: false,
            },
            t0 + Duration::seconds(5),
        );
        assert!(tr.state.curiosity > 0.55);
        assert!(tr.state.valence > 0.15);

        // Error spikes concern
        state.apply_trigger(
            &AffectiveTrigger::SystemError { severity: 1.0 },
            t0 + Duration::seconds(10),
        );
        assert!(state.concern > 0.20);

        // After 6 hours (12 half-lives), state decays back close to baseline
        state.decay_toward_baseline(t0 + Duration::hours(6));
        let base = AffectiveState::default();
        assert!((state.valence - base.valence).abs() < 0.01);
        assert!((state.concern - base.concern).abs() < 0.01);
    }

    #[test]
    fn motivational_modulation_and_prompt_guidance_are_bounded() {
        let state = AffectiveState::default();
        let (curiosity_mult, caution_boost) = state.motivational_modulation();
        assert!((0.65..=1.25).contains(&curiosity_mult));
        assert!((0.0..=0.30).contains(&caution_boost));
        let guidance = state.prompt_guidance();
        assert!(guidance.contains("[AFFECTIVE_STATE label=calm"));
    }

    #[test]
    fn motivational_modulation_handles_non_finite_inputs() {
        for (curiosity, concern) in [
            (f64::NAN, 0.5),
            (0.5, f64::NAN),
            (f64::NAN, f64::NAN),
            (f64::INFINITY, f64::NEG_INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY),
        ] {
            let state = AffectiveState {
                curiosity,
                concern,
                ..AffectiveState::default()
            };
            let (curiosity_mult, caution_boost) = state.motivational_modulation();
            assert!(curiosity_mult.is_finite());
            assert!((0.65..=1.25).contains(&curiosity_mult));
            assert!(caution_boost.is_finite());
            assert!((0.0..=0.30).contains(&caution_boost));
        }
    }
}
