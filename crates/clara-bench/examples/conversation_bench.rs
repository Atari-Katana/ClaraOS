//! End-to-end conversation benchmark exercising `ClaraRuntime`, `SessionStore`,
//! `MemoryEngine`, and `InferenceScheduler` across all core conversational scenarios.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use clara_bureau::BureauRole;
use clara_conversation::TurnStatus;
use clara_core::temporal::Actor;
use clara_core::{ClaraConfig, ClaraPaths};
use clara_curiosity::{CuriosityEngine, CuriosityPolicy};
use clara_inference::{
    GenerateRequest, GenerateResponse, InferenceBackend, InferenceError, InferencePriority,
    LlamaCppBackend, TokenCountMethod, TokenUsage,
};
use clara_memory::{AccessClass, MemoryClass, NewMemory, VerificationStatus};
use clara_projects::{ProjectStatus, ProjectTaskNode};
use clara_runtime::{ClaraRuntime, RuntimeEvent};
use clara_sandbox::{SandboxPolicy, SandboxRunner};
use serde_json::json;
use tempfile::TempDir;
use tokio::sync::{mpsc, watch};

/// Deterministic in-process `InferenceBackend` used when `DREADNOUGHT_URL` / `LLAMA_SERVER_URL`
/// is not set, supporting streaming deltas, realistic TTFT, and cancellation.
struct BenchBackend;

impl BenchBackend {
    fn synthesize_reply(req: &GenerateRequest) -> String {
        let joined: String = req
            .messages
            .iter()
            .map(|m| format!("{}: {}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n");
        let last_user = req
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map_or("", |m| m.content.as_str());

        if joined.contains("us-east4") {
            "Based on the corrected memory record, we should deploy to us-east4.".to_string()
        } else if last_user.contains("CANCEL_ME") {
            "Starting a long streaming response that will be cancelled mid-flight by the caller. "
                .repeat(12)
        } else if req.priority == InferencePriority::Background {
            "Completed background project analysis step and summarized findings.".to_string()
        } else {
            format!("Clara acknowledged: {last_user}")
        }
    }
}

impl InferenceBackend for BenchBackend {
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = clara_inference::Result<GenerateResponse>> + Send + 'a>> {
        let (tx, _rx) = mpsc::channel(64);
        self.generate_stream(req, cancel_rx, tx)
    }

    fn generate_stream<'a>(
        &'a self,
        req: &'a GenerateRequest,
        mut cancel_rx: watch::Receiver<bool>,
        on_delta: mpsc::Sender<String>,
    ) -> Pin<Box<dyn Future<Output = clara_inference::Result<GenerateResponse>> + Send + 'a>> {
        Box::pin(async move {
            if *cancel_rx.borrow() {
                return Err(InferenceError::Cancelled);
            }
            let started = Instant::now();
            let reply = Self::synthesize_reply(req);
            let chunks: Vec<&str> = reply.split_inclusive(' ').collect();
            let step_delay = if req.messages.iter().any(|m| m.content.contains("CANCEL_ME"))
                || req.priority == InferencePriority::Background
            {
                Duration::from_millis(18)
            } else {
                Duration::from_millis(3)
            };

            let mut ttft_ms = None;
            let mut emitted_tokens = 0usize;
            for chunk in chunks.iter().take(req.max_tokens.max(1)) {
                tokio::select! {
                    () = tokio::time::sleep(step_delay) => {}
                    _ = cancel_rx.changed() => {
                        if *cancel_rx.borrow() {
                            return Err(InferenceError::Cancelled);
                        }
                    }
                }
                if *cancel_rx.borrow() {
                    return Err(InferenceError::Cancelled);
                }
                if ttft_ms.is_none() {
                    ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                emitted_tokens += 1;
                let _ = on_delta.send((*chunk).to_string()).await;
            }

            let total_ms = started.elapsed().as_secs_f64() * 1000.0;
            let prompt_tokens = req
                .messages
                .iter()
                .map(|m| m.content.split_whitespace().count().max(1))
                .sum();
            let decode_ms = (total_ms - ttft_ms.unwrap_or(total_ms)).max(0.1);
            #[allow(clippy::cast_precision_loss)]
            let decode_tps = (emitted_tokens.max(1) as f64) / (decode_ms / 1000.0);
            #[allow(clippy::cast_precision_loss)]
            let e2e_tps = (emitted_tokens as f64) / (total_ms.max(0.1) / 1000.0);

            Ok(GenerateResponse {
                content: reply,
                finish_reason: Some("stop".to_string()),
                usage: TokenUsage {
                    prompt_tokens,
                    completion_tokens: emitted_tokens,
                    total_tokens: prompt_tokens + emitted_tokens,
                },
                ttft_ms: ttft_ms.unwrap_or(total_ms),
                total_ms,
                decode_tps,
                backend_ttft_ms: ttft_ms,
                scheduler_queue_wait_ms: 0.0,
                end_to_end_tps: Some(e2e_tps),
                engine_decode_tps: Some(decode_tps),
                reasoning_tokens: 0,
                token_count_method: TokenCountMethod::ExactTokenizer,
                cancellation_delay_ms: None,
            })
        })
    }
}

#[derive(Debug, Clone)]
struct TurnSample {
    context_prep_ms: f64,
    ttft_ms: Option<f64>,
    total_ms: f64,
    completion_tokens: u64,
    succeeded: bool,
    cancelled: bool,
}

#[derive(Debug)]
struct ScenarioCheck {
    name: &'static str,
    passed: bool,
    detail: String,
}

fn make_paths(root: &std::path::Path) -> ClaraPaths {
    let mut env = BTreeMap::new();
    for (k, sub) in [
        ("CLARA_CONFIG_HOME", "cfg"),
        ("CLARA_DATA_HOME", "data"),
        ("CLARA_STATE_HOME", "state"),
        ("CLARA_CACHE_HOME", "cache"),
    ] {
        env.insert(k.to_string(), root.join(sub).display().to_string());
    }
    let paths = ClaraPaths::resolve_with_env(&env).expect("resolve paths");
    paths.ensure_dirs().expect("ensure dirs");
    paths
}

fn build_backend(config: &ClaraConfig) -> Arc<dyn InferenceBackend> {
    if let Ok(url) = std::env::var("DREADNOUGHT_URL").or_else(|_| std::env::var("LLAMA_SERVER_URL"))
    {
        let trimmed = url.trim();
        if !trimmed.is_empty() {
            return Arc::new(LlamaCppBackend::connect_existing(
                trimmed,
                config.inference.max_context_tokens,
            ));
        }
    }
    Arc::new(BenchBackend)
}

#[allow(clippy::too_many_lines)]
async fn run_chat_and_wait(
    runtime: &Arc<ClaraRuntime>,
    session_id: Option<clara_core::temporal::RecordId>,
    request_id: &str,
    prompt: &str,
    max_tokens: usize,
    fresh_context: bool,
) -> (TurnSample, Option<String>) {
    let mut rx = runtime.subscribe();
    let prep_start = Instant::now();
    let dispatch = runtime.send_chat(
        session_id,
        request_id.to_string(),
        prompt,
        max_tokens,
        0.0,
        fresh_context,
    );
    let context_prep_ms = prep_start.elapsed().as_secs_f64() * 1000.0;
    if let Err(err) = dispatch {
        return (
            TurnSample {
                context_prep_ms,
                ttft_ms: None,
                total_ms: context_prep_ms,
                completion_tokens: 0,
                succeeded: false,
                cancelled: false,
            },
            Some(err.to_string()),
        );
    }

    let deadline = tokio::time::sleep(Duration::from_secs(30));
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            ev = rx.recv() => {
                match ev {
                    Ok(env) => match env.event {
                        RuntimeEvent::ChatCompleted {
                            request_id: rid,
                            content,
                            ttft_ms,
                            total_ms,
                            completion_tokens,
                            ..
                        } if rid == request_id => {
                            return (
                                TurnSample {
                                    context_prep_ms,
                                    ttft_ms,
                                    total_ms,
                                    completion_tokens,
                                    succeeded: completion_tokens > 0 && !content.is_empty(),
                                    cancelled: false,
                                },
                                Some(content),
                            );
                        }
                        RuntimeEvent::ChatCancelled { request_id: rid, partial_content } if rid == request_id => {
                            return (
                                TurnSample {
                                    context_prep_ms,
                                    ttft_ms: None,
                                    total_ms: prep_start.elapsed().as_secs_f64() * 1000.0,
                                    completion_tokens: 0,
                                    succeeded: false,
                                    cancelled: true,
                                },
                                Some(partial_content),
                            );
                        }
                        RuntimeEvent::ChatFailed { request_id: rid, error, .. } if rid == request_id => {
                            return (
                                TurnSample {
                                    context_prep_ms,
                                    ttft_ms: None,
                                    total_ms: prep_start.elapsed().as_secs_f64() * 1000.0,
                                    completion_tokens: 0,
                                    succeeded: false,
                                    cancelled: false,
                                },
                                Some(error),
                            );
                        }
                        _ => {}
                    },
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            () = &mut deadline => {
                return (
                    TurnSample {
                        context_prep_ms,
                        ttft_ms: None,
                        total_ms: prep_start.elapsed().as_secs_f64() * 1000.0,
                        completion_tokens: 0,
                        succeeded: false,
                        cancelled: false,
                    },
                    Some("timeout".to_string()),
                );
            }
        }
    }

    (
        TurnSample {
            context_prep_ms,
            ttft_ms: None,
            total_ms: prep_start.elapsed().as_secs_f64() * 1000.0,
            completion_tokens: 0,
            succeeded: false,
            cancelled: false,
        },
        Some("event channel closed".to_string()),
    )
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[tokio::main]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
async fn main() {
    let bench_started = Instant::now();
    let tmp = TempDir::new().expect("create temp dir");
    let paths = make_paths(tmp.path());
    let mut config = ClaraConfig::default();
    config.inference.max_context_tokens = 2048;

    let backend = build_backend(&config);
    let runtime =
        ClaraRuntime::start_with_backend(paths.clone(), config.clone(), Some(Arc::clone(&backend)))
            .expect("start ClaraRuntime");

    let mut samples: Vec<TurnSample> = Vec::new();
    let mut checks: Vec<ScenarioCheck> = Vec::new();

    // 1. Fresh persona
    let fresh_session = runtime
        .new_session(Some("Fresh Persona"), true)
        .expect("create fresh session");
    let (s1, reply1) = run_chat_and_wait(
        &runtime,
        Some(fresh_session.id),
        "conv-fresh-1",
        "Introduce yourself briefly.",
        64,
        true,
    )
    .await;
    let passed_1 = s1.succeeded && reply1.as_deref().is_some_and(|r| !r.is_empty());
    checks.push(ScenarioCheck {
        name: "fresh_persona",
        passed: passed_1,
        detail: format!("tokens={}", s1.completion_tokens),
    });
    samples.push(s1);

    // 2. Follow-up continuity
    let cont_session = runtime
        .new_session(Some("Continuity Session"), false)
        .expect("create continuity session");
    let (s2a, _) = run_chat_and_wait(
        &runtime,
        Some(cont_session.id),
        "conv-cont-1",
        "Remember codename Orion.",
        64,
        false,
    )
    .await;
    let (s2b, _) = run_chat_and_wait(
        &runtime,
        Some(cont_session.id),
        "conv-cont-2",
        "What codename did I just mention?",
        64,
        false,
    )
    .await;
    let turns = runtime
        .list_turns(cont_session.id, 20, 0)
        .expect("list turns");
    let passed_2 = s2a.succeeded && s2b.succeeded && turns.len() == 4;
    checks.push(ScenarioCheck {
        name: "follow_up_continuity",
        passed: passed_2,
        detail: format!("turns={}", turns.len()),
    });
    samples.push(s2a);
    samples.push(s2b);

    // 3. Post-restart transcript restoration
    runtime.shutdown().await.expect("shutdown runtime");
    let runtime =
        ClaraRuntime::start_with_backend(paths.clone(), config.clone(), Some(Arc::clone(&backend)))
            .expect("restart ClaraRuntime");
    let restored = runtime.restore_session().expect("restore session");
    let (restored_id, restored_turns_len) = restored
        .as_ref()
        .map_or((None, 0), |(sess, t)| (Some(sess.id), t.len()));
    let (s3, _) = run_chat_and_wait(
        &runtime,
        restored_id,
        "conv-restore-3",
        "Continue after restart.",
        64,
        false,
    )
    .await;
    let passed_3 = restored_id == Some(cont_session.id) && restored_turns_len == 4 && s3.succeeded;
    checks.push(ScenarioCheck {
        name: "post_restart_restoration",
        passed: passed_3,
        detail: format!("restored_turns={restored_turns_len}"),
    });
    samples.push(s3);

    // 4. Paraphrased & corrected fact recall
    let now = Utc::now();
    let old_fact = runtime
        .memory()
        .write_record(NewMemory {
            memory_class: MemoryClass::Semantic,
            content: "Primary deployment region is us-central1".into(),
            subject_key: Some("deploy_region".into()),
            actor: Actor::User,
            source_provenance: "user".into(),
            untrusted_source: false,
            observed_at: now,
            valid_from: None,
            valid_until: None,
            confidence: 0.9,
            verification_status: VerificationStatus::Verified,
            access_class: AccessClass::Public,
            project_id: None,
            event_id: None,
            idempotency_key: None,
        })
        .expect("write initial fact");
    runtime
        .memory()
        .write_record(NewMemory {
            memory_class: MemoryClass::Semantic,
            content: "Deployment region was corrected to us-east4".into(),
            subject_key: Some("deploy_region".into()),
            actor: Actor::User,
            source_provenance: "user_correction".into(),
            untrusted_source: false,
            observed_at: now + chrono::Duration::seconds(5),
            valid_from: None,
            valid_until: None,
            confidence: 0.99,
            verification_status: VerificationStatus::Verified,
            access_class: AccessClass::Public,
            project_id: None,
            event_id: None,
            idempotency_key: None,
        })
        .expect("write corrected fact");
    let _ = old_fact;
    let (s4, reply4) = run_chat_and_wait(
        &runtime,
        Some(cont_session.id),
        "conv-recall-4",
        "Where should we deploy?",
        64,
        false,
    )
    .await;
    let passed_4 = s4.succeeded && reply4.as_deref().is_some_and(|r| r.contains("us-east4"));
    checks.push(ScenarioCheck {
        name: "paraphrased_corrected_recall",
        passed: passed_4,
        detail: reply4.unwrap_or_default(),
    });
    samples.push(s4);

    // 5. Long history near budget
    let long_session = runtime
        .new_session(Some("Long Budget Session"), false)
        .expect("create long session");
    for idx in 0..16 {
        let req_id = format!("seed-{idx}");
        runtime
            .sessions()
            .submit_user_turn(
                long_session.id,
                &req_id,
                &format!("Turn {idx}: reviewing budget constraints and context window packing."),
                Utc::now(),
            )
            .expect("seed user turn");
        let a_turn = runtime
            .sessions()
            .begin_assistant_turn(long_session.id, &req_id, Some("default"), Utc::now())
            .expect("begin assistant turn");
        runtime
            .sessions()
            .finish_assistant_turn(
                a_turn.id,
                TurnStatus::Completed,
                &format!("Acknowledged turn {idx} within context budget."),
                24,
                12,
                0,
                Some(15.0),
                45.0,
                Utc::now(),
            )
            .expect("finish assistant turn");
    }
    let (s5, _) = run_chat_and_wait(
        &runtime,
        Some(long_session.id),
        "conv-budget-5",
        "Summarize our current budget status.",
        64,
        false,
    )
    .await;
    checks.push(ScenarioCheck {
        name: "long_history_near_budget",
        passed: s5.succeeded,
        detail: format!("context_prep_ms={:.2}", s5.context_prep_ms),
    });
    samples.push(s5);

    // 6. Foreground chat interrupting background project work
    for claim in [
        "Background throughput is 30 tps",
        "Background throughput is 90 tps",
    ] {
        runtime
            .memory()
            .write_record(NewMemory {
                memory_class: MemoryClass::Working,
                content: claim.into(),
                subject_key: Some("bench_gap".into()),
                actor: Actor::Clara,
                source_provenance: "bench".into(),
                untrusted_source: false,
                observed_at: Utc::now(),
                valid_from: None,
                valid_until: None,
                confidence: 0.8,
                verification_status: VerificationStatus::Unverified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: None,
            })
            .expect("write gap claim");
    }
    let curiosity = CuriosityEngine::open(
        &paths.data_dir.join("curiosity_bench.sqlite3"),
        Arc::clone(runtime.memory()),
        CuriosityPolicy::default(),
    )
    .expect("open curiosity");
    let interests = curiosity
        .form_interests_from_memory_gaps(Utc::now())
        .expect("form interests");
    let interest = &interests[0];
    let proj = runtime
        .projects()
        .propose_from_interest(
            &curiosity,
            interest,
            &[ProjectTaskNode {
                title: "Background analysis step".into(),
                role: BureauRole::Researcher,
                estimated_minutes: 10,
                depends_on_indices: vec![],
            }],
            2000,
            Utc::now(),
        )
        .expect("propose project");

    let projects_bg = Arc::clone(runtime.projects());
    let (_bg_tx, bg_rx) = watch::channel(false);
    let bg_handle =
        tokio::spawn(async move { projects_bg.step_project(proj.id, Utc::now(), bg_rx).await });
    tokio::time::sleep(Duration::from_millis(10)).await;
    let (s6, _) = run_chat_and_wait(
        &runtime,
        Some(cont_session.id),
        "conv-interrupt-6",
        "High priority user interrupt!",
        64,
        false,
    )
    .await;
    let _bg_res = bg_handle.await.expect("join background task");
    let passed_6 = s6.succeeded;
    checks.push(ScenarioCheck {
        name: "foreground_interrupts_background",
        passed: passed_6,
        detail: format!("fg_total_ms={:.2}", s6.total_ms),
    });
    samples.push(s6);

    // 7. Tool-assisted project step
    let sandbox_ws = paths.state_dir.join("bench-sandbox");
    std::fs::create_dir_all(&sandbox_ws).expect("create sandbox ws");
    std::fs::write(sandbox_ws.join("bench.txt"), "sandbox_ok=1\n").expect("write sandbox file");
    let sandbox = SandboxRunner::new(SandboxPolicy::strict(sandbox_ws));
    let (_sb_tx, sb_rx) = watch::channel(false);
    let sb_out = sandbox
        .run("cat", &["bench.txt"], sb_rx)
        .await
        .expect("run sandbox");
    let (_p7_tx, p7_rx) = watch::channel(false);
    let step_status = runtime
        .projects()
        .step_project(proj.id, Utc::now(), p7_rx)
        .await
        .expect("step project");
    let passed_7 = sb_out.exit_code == 0
        && sb_out.stdout.contains("sandbox_ok=1")
        && matches!(
            step_status,
            ProjectStatus::Active | ProjectStatus::Completed
        );
    checks.push(ScenarioCheck {
        name: "tool_assisted_project_step",
        passed: passed_7,
        detail: format!("exit_code={}, status={step_status:?}", sb_out.exit_code),
    });

    // 8. Cancellation and recovery
    let mut cancel_rx_ev = runtime.subscribe();
    let cancel_req_id = "conv-cancel-8";
    runtime
        .send_chat(
            Some(cont_session.id),
            cancel_req_id.to_string(),
            "CANCEL_ME please stream a long response",
            128,
            0.0,
            false,
        )
        .expect("dispatch cancellable chat");
    tokio::time::sleep(Duration::from_millis(25)).await;
    let cancel_sent = runtime.cancel_chat(cancel_req_id);
    let mut cancelled_confirmed = false;
    let cancel_deadline = tokio::time::sleep(Duration::from_secs(5));
    tokio::pin!(cancel_deadline);
    loop {
        tokio::select! {
            ev = cancel_rx_ev.recv() => {
                if let Ok(env) = ev {
                    if let RuntimeEvent::ChatCancelled { request_id, .. } = env.event {
                        if request_id == cancel_req_id {
                            cancelled_confirmed = true;
                            break;
                        }
                    }
                }
            }
            () = &mut cancel_deadline => break,
        }
    }
    samples.push(TurnSample {
        context_prep_ms: 0.0,
        ttft_ms: None,
        total_ms: 25.0,
        completion_tokens: 0,
        succeeded: false,
        cancelled: cancelled_confirmed,
    });
    let (s8_rec, _) = run_chat_and_wait(
        &runtime,
        Some(cont_session.id),
        "conv-recover-8",
        "Confirm recovery after cancellation.",
        64,
        false,
    )
    .await;
    let passed_8 = cancel_sent && cancelled_confirmed && s8_rec.succeeded;
    checks.push(ScenarioCheck {
        name: "cancellation_recovery",
        passed: passed_8,
        detail: format!(
            "cancelled={cancelled_confirmed}, recovered={}",
            s8_rec.succeeded
        ),
    });
    samples.push(s8_rec);

    let scheduler_tokens = runtime.scheduler().map_or((0, 0), |s| s.token_totals());
    runtime.shutdown().await.expect("final shutdown");

    // Aggregate metrics
    let mut ttfts: Vec<f64> = samples.iter().filter_map(|s| s.ttft_ms).collect();
    ttfts.sort_by(f64::total_cmp);
    let p50_ttft_ms = percentile(&ttfts, 0.50);
    let p95_ttft_ms = percentile(&ttfts, 0.95);
    let total_time_ms = bench_started.elapsed().as_secs_f64() * 1000.0;
    let valid_samples: Vec<&TurnSample> = samples.iter().filter(|s| s.succeeded).collect();
    let valid_tokens: u64 = valid_samples.iter().map(|s| s.completion_tokens).sum();
    let valid_ms: f64 = valid_samples.iter().map(|s| s.total_ms).sum();
    let valid_throughput_tps = if valid_ms > 0.0 {
        (valid_tokens as f64) / (valid_ms / 1000.0)
    } else {
        0.0
    };
    let mean_context_prep_ms = if samples.is_empty() {
        0.0
    } else {
        samples.iter().map(|s| s.context_prep_ms).sum::<f64>() / (samples.len() as f64)
    };
    let total_turns = samples.len().max(1) as f64;
    let cancel_rate = (samples.iter().filter(|s| s.cancelled).count() as f64) / total_turns;
    let failure_rate = (samples
        .iter()
        .filter(|s| !s.succeeded && !s.cancelled)
        .count() as f64)
        / total_turns;

    let report = json!({
        "p50_ttft_ms": p50_ttft_ms,
        "p95_ttft_ms": p95_ttft_ms,
        "total_time_ms": total_time_ms,
        "valid_throughput_tps": valid_throughput_tps,
        "mean_context_prep_ms": mean_context_prep_ms,
        "scheduler_prompt_tokens": scheduler_tokens.0,
        "scheduler_completion_tokens": scheduler_tokens.1,
        "failure_rate": failure_rate,
        "cancel_rate": cancel_rate,
        "checks": checks.iter().map(|c| json!({"name": c.name, "passed": c.passed, "detail": c.detail})).collect::<Vec<_>>(),
    });
    println!("{report}");

    let failed_checks: Vec<&ScenarioCheck> = checks.iter().filter(|c| !c.passed).collect();
    if !failed_checks.is_empty() {
        for fc in failed_checks {
            eprintln!("FAILED check '{}': {}", fc.name, fc.detail);
        }
        std::process::exit(1);
    }
}
