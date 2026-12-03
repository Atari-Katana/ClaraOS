//! Durable incremental learning outbox worker.

use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use clara_conversation::{OutboxItem, SessionStore, TurnRecord};
use clara_core::temporal::{Actor, RecordId};
use clara_inference::{ChatMessage, GenerateRequest, InferencePriority, InferenceScheduler};
use clara_memory::{AccessClass, MemoryClass, MemoryEngine, NewMemory, VerificationStatus};
use tokio::sync::watch;
use tracing::warn;

use crate::error::Result;

const EXPLICIT_MARKERS: &[(&str, &str)] = &[
    ("correction:", "user.correction"),
    ("actually", "user.correction"),
    ("update:", "user.correction"),
    ("remember that", "user.fact"),
    ("my preference is", "user.preference"),
    ("i prefer", "user.preference"),
    ("call me", "user.identity.preferred_name"),
];

/// Claim and process up to `batch_size` pending items from `SessionStore`'s `learning_outbox`.
pub async fn process_learning_outbox_batch(
    sessions: &SessionStore,
    memory: &MemoryEngine,
    scheduler: Option<&Arc<InferenceScheduler>>,
    batch_size: usize,
    now: DateTime<Utc>,
) -> Result<usize> {
    if batch_size == 0 {
        return Ok(0);
    }

    let items = sessions.claim_pending_outbox(batch_size, now)?;
    let mut completed = 0usize;

    for item in items {
        match process_single_item(sessions, memory, scheduler, &item, now).await {
            Ok(seq) => {
                sessions.complete_outbox_item(&item.id, seq, now)?;
                completed = completed.saturating_add(1);
            }
            Err(err) => {
                warn!(outbox_id = %item.id, error = %err, "learning outbox item failed");
                let _ = sessions.fail_outbox_item(&item.id, &err.to_string(), now);
            }
        }
    }

    Ok(completed)
}

async fn process_single_item(
    sessions: &SessionStore,
    memory: &MemoryEngine,
    scheduler: Option<&Arc<InferenceScheduler>>,
    item: &OutboxItem,
    now: DateTime<Utc>,
) -> Result<u64> {
    let Some(turn) = find_source_turn(sessions, item)? else {
        return Err(crate::error::RuntimeError::NotFound(format!(
            "source turn {} for outbox item {}",
            item.source_id, item.id
        )));
    };

    let idem_key = format!("learning:{}", item.id);
    let is_user = turn.role.eq_ignore_ascii_case("user");

    if is_user {
        if let Some((subject_key, extracted_content)) =
            extract_explicit_user_learning(&turn.content)
        {
            memory.write_sourced_record(
                NewMemory {
                    memory_class: MemoryClass::Semantic,
                    content: extracted_content,
                    subject_key: Some(subject_key.clone()),
                    actor: Actor::User,
                    source_provenance: "learning_outbox".to_string(),
                    untrusted_source: false,
                    observed_at: now,
                    valid_from: Some(now),
                    valid_until: None,
                    confidence: 1.0,
                    verification_status: VerificationStatus::Verified,
                    access_class: AccessClass::PrivateUser,
                    project_id: None,
                    event_id: None,
                    idempotency_key: Some(idem_key.clone()),
                },
                Some(item.source_id.clone()),
                item.source_revision,
                Some(item.payload_hash.clone()),
            )?;

            // Supersede earlier claims on the same subject_key while preserving history.
            let _ =
                memory.supersede_by_subject_key_excluding(&subject_key, Some(&idem_key), now)?;
            return Ok(turn.seq);
        }
    }

    // Optional background LLM extraction when scheduler is available and turn has substance.
    if let Some(sched) = scheduler {
        if turn.content.trim().len() >= 24 {
            if let Some(summary) = extract_with_scheduler(sched, &turn).await {
                let actor = if is_user { Actor::User } else { Actor::Clara };
                // Assistant speculation must remain Unverified.
                let verification_status = if is_user {
                    VerificationStatus::Verified
                } else {
                    VerificationStatus::Unverified
                };
                memory.write_sourced_record(
                    NewMemory {
                        memory_class: MemoryClass::Semantic,
                        content: summary,
                        subject_key: None,
                        actor,
                        source_provenance: "learning_outbox_bg".to_string(),
                        untrusted_source: false,
                        observed_at: now,
                        valid_from: Some(now),
                        valid_until: None,
                        confidence: if is_user { 0.9 } else { 0.65 },
                        verification_status,
                        access_class: AccessClass::PrivateUser,
                        project_id: None,
                        event_id: None,
                        idempotency_key: Some(idem_key),
                    },
                    Some(item.source_id.clone()),
                    item.source_revision,
                    Some(item.payload_hash.clone()),
                )?;
            }
        }
    }

    Ok(turn.seq)
}

fn find_source_turn(sessions: &SessionStore, item: &OutboxItem) -> Result<Option<TurnRecord>> {
    let Some(ref sid_str) = item.session_id else {
        return Ok(None);
    };
    let Ok(session_id) = RecordId::from_str(sid_str) else {
        return Ok(None);
    };

    let mut before_seq: Option<u64> = None;
    loop {
        let page = sessions.list_turns_page(session_id, before_seq, 64)?;
        if page.is_empty() {
            return Ok(None);
        }
        for turn in &page {
            if turn.id.to_string() == item.source_id {
                return Ok(Some(turn.clone()));
            }
        }
        let oldest_seq = page.first().map(|t| t.seq);
        if oldest_seq == before_seq || oldest_seq == Some(0) {
            return Ok(None);
        }
        before_seq = oldest_seq;
    }
}

/// Deterministic structured extraction for explicit user corrections and preferences.
fn extract_explicit_user_learning(content: &str) -> Option<(String, String)> {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_lowercase();

    for &(marker, prefix) in EXPLICIT_MARKERS {
        if let Some(pos) = lower.find(marker) {
            let after = lower[pos + marker.len()..].trim();
            let subject_key = if prefix == "user.identity.preferred_name" {
                prefix.to_string()
            } else {
                let slug: String = after
                    .split_whitespace()
                    .take(3)
                    .collect::<Vec<_>>()
                    .join("_")
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .take(32)
                    .collect();
                if slug.is_empty() {
                    prefix.to_string()
                } else {
                    format!("{prefix}.{slug}")
                }
            };
            return Some((subject_key, trimmed.to_string()));
        }
    }

    None
}

async fn extract_with_scheduler(
    scheduler: &Arc<InferenceScheduler>,
    turn: &TurnRecord,
) -> Option<String> {
    let (_tx, cancel_rx) = watch::channel(false);
    let req = GenerateRequest {
        model: "default".to_string(),
        messages: vec![
            ChatMessage::system(
                "Extract one concise factual note or preference from the turn, or reply NONE if there is nothing durable to remember.",
            ),
            ChatMessage::user(format!("[{}] {}", turn.role, turn.content)),
        ],
        max_tokens: 96,
        temperature: 0.1,
        stop_token_ids: Vec::new(),
        priority: InferencePriority::Background,
        timeout: Duration::from_secs(10),
    };

    let resp = scheduler.submit(req, cancel_rx).await.ok()?;
    let text = resp.content.trim().to_string();
    if text.is_empty() || text.eq_ignore_ascii_case("NONE") {
        None
    } else {
        Some(text)
    }
}

#[cfg(test)]
mod tests {
    use clara_memory::LexicalHashEmbedder;

    use super::*;

    #[tokio::test]
    async fn learning_outbox_extracts_explicit_corrections_and_supersedes_prior_claims() {
        let sessions = SessionStore::open_in_memory().unwrap();
        let memory =
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap();
        let now = Utc::now();

        let session = sessions.create_session("Learning", false, now).unwrap();
        let _t1 = sessions
            .submit_user_turn(session.id, "req-1", "Call me Dave", now)
            .unwrap();
        let processed1 = process_learning_outbox_batch(&sessions, &memory, None, 10, now)
            .await
            .unwrap();
        assert_eq!(processed1, 1);

        let _t2 = sessions
            .submit_user_turn(session.id, "req-2", "Call me David", now)
            .unwrap();
        let processed2 = process_learning_outbox_batch(&sessions, &memory, None, 10, now)
            .await
            .unwrap();
        assert_eq!(processed2, 1);

        let active = memory
            .list_by_subject_key(
                "user.identity.preferred_name",
                AccessClass::PrivateUser,
                false,
            )
            .unwrap();
        assert_eq!(active.len(), 1);
        assert!(active[0].content.contains("David"));

        let all_with_history = memory
            .list_by_subject_key(
                "user.identity.preferred_name",
                AccessClass::PrivateUser,
                true,
            )
            .unwrap();
        assert_eq!(all_with_history.len(), 2);

        let (pending, cursor_seq) = sessions.outbox_stats().unwrap();
        assert_eq!(pending, 0);
        assert!(cursor_seq >= 2);
    }

    #[test]
    #[allow(clippy::unicode_not_nfc)]
    fn extract_explicit_user_learning_handles_unicode_case_expansion() {
        // 'İ' (U+0130, 2 bytes) -> "i\u{307}" (3 bytes)
        let res = extract_explicit_user_learning("İstanbul: I prefer dark mode");
        assert_eq!(
            res,
            Some((
                "user.preference.dark_mode".to_string(),
                "İstanbul: I prefer dark mode".to_string()
            ))
        );

        // 'K' (Kelvin sign U+212A, 3 bytes) -> "k" (1 byte)
        let res = extract_explicit_user_learning("Keep in mind: remember that Rust is great");
        assert_eq!(
            res,
            Some((
                "user.fact.rust_is_great".to_string(),
                "Keep in mind: remember that Rust is great".to_string()
            ))
        );

        // 'ẞ' (Capital sharp S U+1E9E, 3 bytes) -> "ß" (2 bytes)
        let res = extract_explicit_user_learning("ẞeta: correction: use UTC");
        assert_eq!(
            res,
            Some((
                "user.correction.use_utc".to_string(),
                "ẞeta: correction: use UTC".to_string()
            ))
        );
    }
}
