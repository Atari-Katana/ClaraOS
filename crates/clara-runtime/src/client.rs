//! Unix-domain socket IPC client for `ClaraRuntime`.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use clara_core::ClaraPaths;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::net::unix::OwnedReadHalf;
use tokio::net::UnixStream;

use crate::error::{Result, RuntimeError};
use crate::protocol::{IpcRequest, IpcResponse, RuntimeEventEnvelope, RuntimeOp, RuntimePayload};

const DAEMON_SPAWN_TIMEOUT: Duration = Duration::from_secs(10);
const DAEMON_POLL_INTERVAL: Duration = Duration::from_millis(50);
const DEFAULT_IPC_TIMEOUT: Duration = Duration::from_secs(10);

/// Streaming subscription handle yielding [`RuntimeEventEnvelope`]s from `RuntimeServer`.
pub struct EventSubscription {
    lines: Lines<BufReader<OwnedReadHalf>>,
}

impl EventSubscription {
    /// Receive the next event envelope, or `None` when the server closes the stream.
    pub async fn next(&mut self) -> Result<Option<RuntimeEventEnvelope>> {
        match self.lines.next_line().await? {
            Some(line) => {
                let env: RuntimeEventEnvelope = serde_json::from_str(&line)
                    .map_err(|e| RuntimeError::Protocol(format!("invalid event JSON: {e}")))?;
                Ok(Some(env))
            }
            None => Ok(None),
        }
    }
}

/// Client for communicating with a `RuntimeServer` over a Unix-domain socket.
#[derive(Debug)]
pub struct RuntimeClient {
    sock_path: PathBuf,
    req_seq: AtomicU64,
}

impl RuntimeClient {
    /// Connect to an existing `RuntimeServer` at `sock_path`, verifying it responds to `Ping`.
    pub async fn connect(sock_path: &Path) -> Result<Self> {
        let client = Self {
            sock_path: sock_path.to_path_buf(),
            req_seq: AtomicU64::new(0),
        };
        match client.call(RuntimeOp::Ping).await? {
            RuntimePayload::Pong => Ok(client),
            other => Err(RuntimeError::Protocol(format!(
                "unexpected Ping response: {other:?}"
            ))),
        }
    }

    /// Connect to `paths.state_dir/runtime.sock`, or spawn `daemon_bin` if the socket is absent
    /// or unreachable, polling until `Ping` succeeds.
    pub async fn connect_or_spawn_daemon(paths: &ClaraPaths, daemon_bin: &Path) -> Result<Self> {
        let sock_path = paths.state_dir.join("runtime.sock");
        if sock_path.exists() {
            if let Ok(client) = Self::connect(&sock_path).await {
                return Ok(client);
            }
        }

        let mut child = Command::new(daemon_bin)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;

        let deadline = tokio::time::Instant::now() + DAEMON_SPAWN_TIMEOUT;
        loop {
            if let Ok(client) = Self::connect(&sock_path).await {
                return Ok(client);
            }
            if let Ok(Some(status)) = child.try_wait() {
                return Err(RuntimeError::Protocol(format!(
                    "daemon exited prematurely with {status} before socket {} became ready",
                    sock_path.display()
                )));
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(RuntimeError::Timeout(format!(
                    "daemon did not become ready at {} within {}s",
                    sock_path.display(),
                    DAEMON_SPAWN_TIMEOUT.as_secs()
                )));
            }
            tokio::time::sleep(DAEMON_POLL_INTERVAL).await;
        }
    }

    /// Path to the target Unix-domain socket.
    #[must_use]
    pub fn sock_path(&self) -> &Path {
        &self.sock_path
    }

    /// Execute a single request/response IPC operation with the default timeout.
    pub async fn call(&self, op: RuntimeOp) -> Result<RuntimePayload> {
        self.call_with_timeout(op, DEFAULT_IPC_TIMEOUT).await
    }

    /// Execute a single request/response IPC operation with an explicit timeout.
    pub async fn call_with_timeout(
        &self,
        op: RuntimeOp,
        timeout: Duration,
    ) -> Result<RuntimePayload> {
        tokio::time::timeout(timeout, self.call_inner(op))
            .await
            .map_err(|_| {
                RuntimeError::Timeout(format!(
                    "IPC call timed out after {} ms",
                    timeout.as_millis()
                ))
            })?
    }

    /// Execute an IPC operation, automatically respawning the daemon once if the
    /// worker socket is closed or unreachable.
    pub async fn call_or_respawn(
        &self,
        op: RuntimeOp,
        paths: &ClaraPaths,
        daemon_bin: &Path,
    ) -> Result<RuntimePayload> {
        match self.call(op.clone()).await {
            Ok(payload) => Ok(payload),
            Err(RuntimeError::Io(_)) => {
                let client = Self::connect_or_spawn_daemon(paths, daemon_bin).await?;
                client.call(op).await
            }
            Err(other) => Err(other),
        }
    }

    async fn call_inner(&self, op: RuntimeOp) -> Result<RuntimePayload> {
        let stream = UnixStream::connect(&self.sock_path).await?;
        let (read_half, mut write_half) = stream.into_split();

        let seq = self.req_seq.fetch_add(1, Ordering::Relaxed);
        let req = IpcRequest::new(format!("ipc-{seq}"), op);
        let line = serde_json::to_string(&req)
            .map_err(|e| RuntimeError::Protocol(format!("JSON encode failed: {e}")))?;
        write_half.write_all(line.as_bytes()).await?;
        write_half.write_all(b"\n").await?;
        write_half.flush().await?;

        let mut reader = BufReader::new(read_half);
        let mut resp_line = String::new();
        let n = reader.read_line(&mut resp_line).await?;
        if n == 0 {
            return Err(RuntimeError::Protocol(
                "server closed connection".to_string(),
            ));
        }

        let resp: IpcResponse = serde_json::from_str(&resp_line)
            .map_err(|e| RuntimeError::Protocol(format!("invalid response JSON: {e}")))?;
        if !resp.ok {
            return Err(RuntimeError::Protocol(
                resp.error
                    .unwrap_or_else(|| "unknown server error".to_string()),
            ));
        }
        resp.payload
            .ok_or_else(|| RuntimeError::Protocol("missing payload in ok response".to_string()))
    }

    /// Open a streaming event subscription replaying events with `seq > since_seq`.
    pub async fn subscribe_events(&self, since_seq: u64) -> Result<EventSubscription> {
        let stream = UnixStream::connect(&self.sock_path).await?;
        let (read_half, mut write_half) = stream.into_split();

        let seq = self.req_seq.fetch_add(1, Ordering::Relaxed);
        let req = IpcRequest::new(
            format!("sub-{seq}"),
            RuntimeOp::SubscribeEvents { since_seq },
        );
        let line = serde_json::to_string(&req)
            .map_err(|e| RuntimeError::Protocol(format!("JSON encode failed: {e}")))?;
        write_half.write_all(line.as_bytes()).await?;
        write_half.write_all(b"\n").await?;
        write_half.flush().await?;

        Ok(EventSubscription {
            lines: BufReader::new(read_half).lines(),
        })
    }
}
