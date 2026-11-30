//! Unix-domain socket IPC server for `ClaraRuntime`.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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
        loop {
            match self.listener.accept().await {
                Ok((stream, _addr)) => {
                    let rt = Arc::clone(&self.runtime);
                    tokio::spawn(async move {
                        if let Err(err) = handle_connection(stream, rt).await {
                            debug!(error = %err, "IPC connection closed with error");
                        }
                    });
                }
                Err(err) => {
                    warn!(error = %err, "RuntimeServer accept error");
                    break;
                }
            }
        }
    }
}

async fn handle_connection(stream: UnixStream, runtime: Arc<ClaraRuntime>) -> Result<()> {
    let (read_half, mut write_half) = stream.into_split();
    let mut lines = BufReader::new(read_half).lines();

    while let Some(line) = lines.next_line().await? {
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
