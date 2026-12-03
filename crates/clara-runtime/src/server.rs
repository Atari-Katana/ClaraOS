//! Unix-domain socket IPC server for `ClaraRuntime`.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::broadcast::error::RecvError;
use tokio::task::JoinHandle;
use tracing::{debug, warn};

use crate::error::{Result, RuntimeError};
use crate::protocol::{
    IpcRequest, IpcResponse, RuntimeEventEnvelope, RuntimeOp, RuntimePayload, PROTOCOL_VERSION,
};
use crate::runtime::ClaraRuntime;

const MAX_IPC_LINE_BYTES: usize = 1024 * 1024; // 1 MiB
const IPC_READ_TIMEOUT: Duration = Duration::from_secs(30);
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Unix-domain socket server exposing [`ClaraRuntime`] over JSON-line IPC.
pub struct RuntimeServer {
    listener: UnixListener,
    sock_path: PathBuf,
    runtime: Arc<ClaraRuntime>,
}

impl RuntimeServer {
    /// Bind `state_dir/runtime.sock` with `0o600` permissions.
    pub fn bind(state_dir: &Path, runtime: Arc<ClaraRuntime>) -> Result<Self> {
        std::fs::create_dir_all(state_dir)?;
        let sock_path = state_dir.join("runtime.sock");
        if sock_path.exists() {
            std::fs::remove_file(&sock_path)?;
        }
        let listener = UnixListener::bind(&sock_path)?;
        std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))?;
        Ok(Self {
            listener,
            sock_path,
            runtime,
        })
    }

    /// Path to the bound Unix socket.
    #[must_use]
    pub fn sock_path(&self) -> &Path {
        &self.sock_path
    }

    /// Spawn the accept loop onto the current Tokio runtime.
    #[must_use]
    pub fn spawn(self) -> JoinHandle<()> {
        tokio::spawn(async move {
            self.serve().await;
        })
    }

    /// Run the accept loop until the shutdown signal or listener error.
    pub async fn serve(self) {
        let mut shutdown_rx = self.runtime.shutdown_rx();
        let mut connections: Vec<JoinHandle<()>> = Vec::new();

        loop {
            connections.retain(|handle| !handle.is_finished());

            if *shutdown_rx.borrow_and_update() {
                debug!("RuntimeServer received shutdown signal");
                break;
            }

            tokio::select! {
                res = self.listener.accept() => {
                    match res {
                        Ok((stream, _addr)) => {
                            let rt = Arc::clone(&self.runtime);
                            let handle = tokio::spawn(async move {
                                if let Err(err) = handle_connection(stream, rt).await {
                                    debug!(error = %err, "IPC connection closed with error");
                                }
                            });
                            connections.push(handle);
                        }
                        Err(err) => {
                            warn!(error = %err, "RuntimeServer accept error");
                            break;
                        }
                    }
                }
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        debug!("RuntimeServer received shutdown signal");
                        break;
                    }
                }
            }
        }

        drain_connections(connections).await;
    }
}

impl Drop for RuntimeServer {
    fn drop(&mut self) {
        if self.sock_path.exists() {
            if let Err(err) = std::fs::remove_file(&self.sock_path) {
                if err.kind() != std::io::ErrorKind::NotFound {
                    debug!(
                        path = %self.sock_path.display(),
                        error = %err,
                        "failed to remove runtime socket on drop"
                    );
                }
            }
        }
    }
}

async fn drain_connections(mut connections: Vec<JoinHandle<()>>) {
    connections.retain(|handle| !handle.is_finished());
    if connections.is_empty() {
        return;
    }

    let deadline = tokio::time::Instant::now() + SHUTDOWN_DRAIN_TIMEOUT;
    let mut remaining = Vec::new();

    for mut handle in connections {
        if handle.is_finished() {
            let _ = (&mut handle).await;
            continue;
        }
        let now = tokio::time::Instant::now();
        if now >= deadline {
            remaining.push(handle);
            continue;
        }
        if tokio::time::timeout(deadline - now, &mut handle)
            .await
            .is_err()
        {
            remaining.push(handle);
        }
    }

    for handle in remaining {
        handle.abort();
        let _ = handle.await;
    }
}

async fn read_bounded_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    max_bytes: usize,
    read_timeout: Duration,
) -> Result<Option<String>> {
    tokio::time::timeout(read_timeout, read_bounded_line_inner(reader, max_bytes))
        .await
        .map_err(|_| {
            RuntimeError::Timeout(format!(
                "IPC line read timed out after {} ms",
                read_timeout.as_millis()
            ))
        })?
}

async fn read_bounded_line_inner<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>> {
    let mut buf = Vec::new();
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }

        if let Some(newline_pos) = available.iter().position(|&b| b == b'\n') {
            let line_end = if newline_pos > 0 && available[newline_pos - 1] == b'\r' {
                newline_pos - 1
            } else {
                newline_pos
            };
            if buf.len() + line_end > max_bytes {
                return Err(RuntimeError::Protocol(format!(
                    "IPC line exceeds maximum length of {max_bytes} bytes"
                )));
            }
            buf.extend_from_slice(&available[..line_end]);
            reader.consume(newline_pos + 1);
            if buf.ends_with(b"\r") {
                buf.pop();
            }
            break;
        }

        if buf.len() + available.len() > max_bytes {
            return Err(RuntimeError::Protocol(format!(
                "IPC line exceeds maximum length of {max_bytes} bytes"
            )));
        }
        let len = available.len();
        buf.extend_from_slice(available);
        reader.consume(len);
    }

    let line = String::from_utf8(buf)
        .map_err(|e| RuntimeError::Protocol(format!("invalid UTF-8 in IPC line: {e}")))?;
    Ok(Some(line))
}

async fn handle_connection(stream: UnixStream, runtime: Arc<ClaraRuntime>) -> Result<()> {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);

    while let Some(line) =
        read_bounded_line(&mut reader, MAX_IPC_LINE_BYTES, IPC_READ_TIMEOUT).await?
    {
        if line.trim().is_empty() {
            continue;
        }
        let req: IpcRequest = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(err) => {
                let resp = IpcResponse::err("", format!("invalid JSON request: {err}"));
                write_json_line(&mut write_half, &resp).await?;
                continue;
            }
        };

        if req.protocol_version != PROTOCOL_VERSION {
            let resp = IpcResponse::err(
                req.request_id,
                format!(
                    "unsupported protocol_version {}, expected {PROTOCOL_VERSION}",
                    req.protocol_version
                ),
            );
            write_json_line(&mut write_half, &resp).await?;
            continue;
        }

        if let RuntimeOp::SubscribeEvents { since_seq } = req.op {
            stream_events(&mut write_half, &runtime, since_seq).await?;
            return Ok(());
        }

        let is_shutdown = matches!(req.op, RuntimeOp::Shutdown);
        let resp = dispatch_op(&runtime, req).await;
        write_json_line(&mut write_half, &resp).await?;

        if is_shutdown && resp.ok {
            let _ = runtime.shutdown().await;
            return Ok(());
        }
    }

    Ok(())
}

async fn stream_events<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    runtime: &Arc<ClaraRuntime>,
    since_seq: u64,
) -> Result<()> {
    // Subscribe before reading the snapshot so no events are missed across the boundary.
    let mut rx = runtime.subscribe();
    let backlog = runtime.events_since(since_seq);
    let mut last_sent_seq = since_seq;

    for env in backlog {
        if env.seq > last_sent_seq {
            last_sent_seq = env.seq;
            write_json_line(writer, &env).await?;
        }
    }

    loop {
        match rx.recv().await {
            Ok(env) => {
                if env.seq > last_sent_seq {
                    last_sent_seq = env.seq;
                    write_json_line(writer, &env).await?;
                }
            }
            Err(RecvError::Lagged(skipped)) => {
                warn!(skipped, "event subscriber lagged; replaying buffered tail");
                for env in runtime.events_since(last_sent_seq) {
                    if env.seq > last_sent_seq {
                        last_sent_seq = env.seq;
                        write_json_line(writer, &env).await?;
                    }
                }
            }
            Err(RecvError::Closed) => break,
        }
    }

    Ok(())
}

#[allow(clippy::too_many_lines)]
async fn dispatch_op(runtime: &Arc<ClaraRuntime>, req: IpcRequest) -> IpcResponse {
    let req_id = req.request_id;
    let result: Result<RuntimePayload> = match req.op {
        RuntimeOp::Ping => Ok(RuntimePayload::Pong),
        RuntimeOp::GetStatus => runtime.status().map(RuntimePayload::Status),
        RuntimeOp::Configure { core_config } => {
            runtime.configure(*core_config);
            runtime.status().map(RuntimePayload::Status)
        }
        RuntimeOp::SendChat {
            session_id,
            request_id,
            content,
            max_tokens,
            temperature,
            fresh_context,
        } => runtime
            .send_chat(
                session_id,
                request_id,
                &content,
                max_tokens,
                temperature,
                fresh_context,
            )
            .map(|ack| RuntimePayload::ChatAccepted {
                session_id: ack.session_id,
                user_turn_id: ack.user_turn_id,
                request_id: ack.request_id,
            }),
        RuntimeOp::CancelChat { request_id } => {
            if runtime.cancel_chat(&request_id) {
                Ok(RuntimePayload::Pong)
            } else {
                Err(RuntimeError::NotFound(format!("chat request {request_id}")))
            }
        }
        RuntimeOp::RestoreSession => runtime.restore_session().map(|res| match res {
            Some((session, turns)) => RuntimePayload::SessionRestored {
                session: Some(session),
                turns,
            },
            None => RuntimePayload::SessionRestored {
                session: None,
                turns: Vec::new(),
            },
        }),
        RuntimeOp::NewSession {
            title,
            fresh_context,
        } => runtime
            .new_session(title.as_deref(), fresh_context)
            .map(RuntimePayload::SessionCreated),
        RuntimeOp::ListTurns {
            session_id,
            limit,
            offset,
        } => runtime
            .list_turns(session_id, limit, offset)
            .map(RuntimePayload::Turns),
        RuntimeOp::ListProjects => runtime.list_projects().map(RuntimePayload::Projects),
        RuntimeOp::StopProject { project_id, reason } => runtime
            .stop_project(project_id, reason.as_deref())
            .map(|run_generation| RuntimePayload::ProjectStopped {
                project_id,
                run_generation,
            }),
        RuntimeOp::ResumeProject { project_id } => {
            runtime.resume_project(project_id).map(|run_generation| {
                RuntimePayload::ProjectResumed {
                    project_id,
                    run_generation,
                }
            })
        }
        RuntimeOp::StepProjects => {
            runtime
                .evaluate_projects()
                .map(
                    |(advanced_project_id, summary)| RuntimePayload::ProjectStepped {
                        advanced_project_id,
                        summary,
                    },
                )
        }
        RuntimeOp::ToggleEmergencyStop => runtime
            .toggle_emergency_stop()
            .await
            .map(|stopped| RuntimePayload::EmergencyStopState { stopped }),
        RuntimeOp::GetVramStatus => runtime.vram_snapshot().map(RuntimePayload::VramStatus),
        RuntimeOp::VoiceSpeakText { text } => runtime
            .speak_text(&text)
            .await
            .map(|()| RuntimePayload::Pong),
        RuntimeOp::VoiceCancel => {
            runtime.cancel_voice();
            Ok(RuntimePayload::Pong)
        }
        RuntimeOp::SubscribeEvents { .. } => {
            Err(RuntimeError::Protocol("handled separately".to_string()))
        }
        RuntimeOp::GetContextStatus => runtime.context_status().map(RuntimePayload::ContextStatus),
        RuntimeOp::InspectMemorySources { query, limit } => runtime
            .inspect_memory_sources(query.as_deref(), limit)
            .map(RuntimePayload::MemoryRecords),
        RuntimeOp::PinMemory { memory_id, pinned } => runtime
            .pin_memory(memory_id, pinned)
            .map(|()| RuntimePayload::Pong),
        RuntimeOp::CorrectMemory {
            target_id,
            corrected_content,
            reason,
        } => runtime
            .correct_memory(target_id, &corrected_content, &reason)
            .map(RuntimePayload::MemoryRecord),
        RuntimeOp::GetRetentionPolicy => runtime
            .retention_policy()
            .map(RuntimePayload::RetentionPolicy),
        RuntimeOp::SetRetentionPolicy { policy, grant } => runtime
            .set_retention_policy(policy, grant.as_ref())
            .map(RuntimePayload::RetentionPolicy),
        RuntimeOp::RevokeRetentionPolicy => runtime
            .revoke_retention_policy()
            .map(RuntimePayload::RetentionPolicy),
        RuntimeOp::PreviewRetentionSweep {
            reason,
            explicit_forget,
            target_ids,
        } => runtime
            .preview_retention_sweep(&reason, explicit_forget, &target_ids)
            .map(RuntimePayload::DeletionPlan),
        RuntimeOp::ExecuteRetentionSweep {
            plan,
            explicit_grant,
        } => runtime
            .execute_retention_sweep(&plan, explicit_grant.as_ref())
            .map(|deleted_count| RuntimePayload::RetentionSweepExecuted { deleted_count }),
        RuntimeOp::RestoreTombstoned { memory_id } => runtime
            .restore_tombstoned_memory(memory_id)
            .map(|()| RuntimePayload::Pong),
        RuntimeOp::CreateContextCheckpoint => {
            runtime
                .create_context_checkpoint()
                .map(
                    |(checkpoint_dir, files)| RuntimePayload::CheckpointCreated {
                        checkpoint_dir,
                        files,
                    },
                )
        }
        RuntimeOp::GetEmotionState => {
            runtime
                .emotion_state(20)
                .map(|(state, label, recent)| RuntimePayload::EmotionState {
                    state,
                    label,
                    recent,
                })
        }
        RuntimeOp::GetSandboxCapabilities => Ok(RuntimePayload::SandboxCapabilities(
            runtime.sandbox_capabilities(),
        )),
        RuntimeOp::RunSandboxedCommand { program, args } => runtime
            .run_sandboxed_command(&program, &args)
            .await
            .map(RuntimePayload::SandboxResult),
        RuntimeOp::GetTruthGuardMetrics => Ok(RuntimePayload::TruthGuardMetrics(
            runtime.truth_guard_metrics(),
        )),
        RuntimeOp::ListLibraryFiles => {
            let runtime = Arc::clone(runtime);
            match tokio::task::spawn_blocking(move || runtime.list_library_files()).await {
                Ok(result) => result.map(RuntimePayload::LibraryStatus),
                Err(err) => Err(RuntimeError::Unavailable(format!(
                    "library listing task failed: {err}"
                ))),
            }
        }
        RuntimeOp::IngestLibraryFiles { source_paths } => {
            let runtime = Arc::clone(runtime);
            match tokio::task::spawn_blocking(move || runtime.ingest_library_files(&source_paths))
                .await
            {
                Ok(result) => result.map(RuntimePayload::LibraryStatus),
                Err(err) => Err(RuntimeError::Unavailable(format!(
                    "library ingest task failed: {err}"
                ))),
            }
        }
        RuntimeOp::Shutdown => Ok(RuntimePayload::ShuttingDown),
    };

    match result {
        Ok(payload) => IpcResponse::ok(req_id, payload),
        Err(err) => IpcResponse::err(req_id, err.to_string()),
    }
}

async fn write_json_line<W: AsyncWriteExt + Unpin, T: serde::Serialize>(
    writer: &mut W,
    value: &T,
) -> Result<()> {
    let json = serde_json::to_string(value)
        .map_err(|e| RuntimeError::Protocol(format!("JSON encode failed: {e}")))?;
    writer.write_all(json.as_bytes()).await?;
    writer.write_all(b"\n").await?;
    writer.flush().await?;
    Ok(())
}

/// Helper to read a single [`RuntimeEventEnvelope`] from a JSON line (used by clients/tests).
pub fn decode_event_line(line: &str) -> Result<RuntimeEventEnvelope> {
    serde_json::from_str(line).map_err(|e| RuntimeError::Protocol(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clara_core::{ClaraConfig, ClaraPaths};
    use tempfile::TempDir;
    use tokio::io::AsyncWriteExt;

    #[tokio::test]
    async fn read_bounded_line_enforces_cap_and_handles_crlf() {
        let data = b"hello\r\nworld\n";
        let mut reader = BufReader::new(&data[..]);

        assert_eq!(
            read_bounded_line(&mut reader, 16, Duration::from_secs(1))
                .await
                .unwrap(),
            Some("hello".to_string())
        );
        assert_eq!(
            read_bounded_line(&mut reader, 16, Duration::from_secs(1))
                .await
                .unwrap(),
            Some("world".to_string())
        );
        assert_eq!(
            read_bounded_line(&mut reader, 16, Duration::from_secs(1))
                .await
                .unwrap(),
            None
        );

        let oversized = b"0123456789abcdef\n";
        let mut oversized_reader = BufReader::new(&oversized[..]);
        let err = read_bounded_line(&mut oversized_reader, 8, Duration::from_secs(1))
            .await
            .unwrap_err();
        assert!(matches!(err, RuntimeError::Protocol(_)));
    }

    #[tokio::test]
    async fn read_bounded_line_times_out_on_stalled_stream() {
        let (mut writer, reader) = tokio::io::duplex(64);
        writer.write_all(b"partial-no-newline").await.unwrap();
        let mut buf_reader = BufReader::new(reader);

        let err = read_bounded_line(&mut buf_reader, 1024, Duration::from_millis(50))
            .await
            .unwrap_err();
        assert!(matches!(err, RuntimeError::Timeout(_)));
    }

    #[tokio::test]
    async fn server_drop_cleans_up_sock_path_and_serve_exits_on_shutdown() {
        let tmp = TempDir::new().unwrap();
        let base = tmp.path();
        let paths = ClaraPaths {
            config_dir: base.join("config"),
            data_dir: base.join("data"),
            state_dir: base.join("state"),
            cache_dir: base.join("cache"),
            config_file: base.join("config/clara.toml"),
        };
        let runtime = ClaraRuntime::start_with_backend(paths.clone(), ClaraConfig::default(), None)
            .expect("runtime should start");

        // Drop without serving still removes sock_path.
        let server =
            RuntimeServer::bind(&paths.state_dir, Arc::clone(&runtime)).expect("server binds");
        let sock_path = server.sock_path().to_path_buf();
        assert!(sock_path.exists());
        drop(server);
        assert!(!sock_path.exists());

        // Serve, hold an idle connection open, then trigger runtime shutdown.
        let server =
            RuntimeServer::bind(&paths.state_dir, Arc::clone(&runtime)).expect("server binds");
        let sock_path = server.sock_path().to_path_buf();
        let server_handle = server.spawn();

        let _stalled_client = UnixStream::connect(&sock_path)
            .await
            .expect("client connects");

        runtime.shutdown().await.expect("shutdown succeeds");

        tokio::time::timeout(Duration::from_secs(5), server_handle)
            .await
            .expect("server should exit on shutdown")
            .expect("server task should not panic");

        assert!(!sock_path.exists(), "sock_path must be cleaned up on drop");
    }
}
