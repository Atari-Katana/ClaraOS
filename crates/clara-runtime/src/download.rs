//! Resumable HTTP `Range` model downloader with SHA-256 verification.

use std::path::{Path, PathBuf};
use std::time::Duration;

use clara_core::{verify_sha256_file, ClaraError, Result, ResumableDownloadPlan};
use futures_util::StreamExt;
use reqwest::header::RANGE;
use tokio::io::AsyncWriteExt;

const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_CHUNK_TIMEOUT: Duration = Duration::from_secs(60);

/// Progress snapshot emitted during [`execute_resumable_download`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
}

async fn verify_existing_dest_blocking(
    dest_path: &Path,
    expected_sha256_hex: &str,
) -> Result<bool> {
    let dest_path = dest_path.to_path_buf();
    let expected_sha256_hex = expected_sha256_hex.to_string();
    tokio::task::spawn_blocking(move || {
        if !dest_path.exists() {
            return Ok(false);
        }
        verify_sha256_file(&dest_path, &expected_sha256_hex)
    })
    .await
    .map_err(|e| ClaraError::InvalidConfig(format!("SHA-256 verification task failed: {e}")))?
}

async fn finalize_verified_blocking(plan: &ResumableDownloadPlan) -> Result<bool> {
    let plan = plan.clone();
    tokio::task::spawn_blocking(move || plan.finalize_verified())
        .await
        .map_err(|e| ClaraError::InvalidConfig(format!("download verification task failed: {e}")))?
}

/// Download `plan.url` to `plan.part_path` using HTTP `Range` resumption, verify
/// SHA-256, and atomically promote to `plan.dest_path`.
pub async fn execute_resumable_download<F>(
    client: &reqwest::Client,
    plan: &mut ResumableDownloadPlan,
    on_progress: F,
) -> Result<PathBuf>
where
    F: FnMut(DownloadProgress) + Send,
{
    execute_resumable_download_with_timeouts(
        client,
        plan,
        DEFAULT_REQUEST_TIMEOUT,
        DEFAULT_CHUNK_TIMEOUT,
        on_progress,
    )
    .await
}

#[allow(clippy::too_many_lines)]
async fn execute_resumable_download_with_timeouts<F>(
    client: &reqwest::Client,
    plan: &mut ResumableDownloadPlan,
    request_timeout: Duration,
    chunk_timeout: Duration,
    mut on_progress: F,
) -> Result<PathBuf>
where
    F: FnMut(DownloadProgress) + Send,
{
    if let Some(parent) = plan
        .dest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|source| ClaraError::Io {
                path: parent.display().to_string(),
                source,
            })?;
    }

    if verify_existing_dest_blocking(&plan.dest_path, &plan.expected_sha256_hex).await? {
        return Ok(plan.dest_path.clone());
    }

    let mut attempt = 0_u8;
    loop {
        let existing_len = tokio::fs::metadata(&plan.part_path)
            .await
            .map_or(0, |m| m.len());
        plan.resume_from_bytes = existing_len;

        let mut req = client.get(&plan.url);
        if existing_len > 0 {
            req = req.header(RANGE, format!("bytes={existing_len}-"));
        }

        let resp = tokio::time::timeout(request_timeout, req.send())
            .await
            .map_err(|_| {
                ClaraError::InvalidConfig(format!(
                    "download request timed out after {}s",
                    request_timeout.as_secs()
                ))
            })?
            .map_err(|e| ClaraError::InvalidConfig(format!("download request failed: {e}")))?;
        let status = resp.status();

        if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            if finalize_verified_blocking(plan).await? {
                return Ok(plan.dest_path.clone());
            }
            let _ = tokio::fs::remove_file(&plan.part_path).await;
            if attempt == 0 {
                attempt += 1;
                continue;
            }
            return Err(ClaraError::InvalidConfig(
                "HTTP 416 and existing .part failed SHA-256 verification".to_string(),
            ));
        }

        if !status.is_success() {
            return Err(ClaraError::InvalidConfig(format!(
                "download failed with HTTP {status}"
            )));
        }

        let (mut file, mut downloaded_bytes) = if status == reqwest::StatusCode::PARTIAL_CONTENT {
            let f = tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&plan.part_path)
                .await
                .map_err(|source| ClaraError::Io {
                    path: plan.part_path.display().to_string(),
                    source,
                })?;
            (f, existing_len)
        } else {
            let f = tokio::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&plan.part_path)
                .await
                .map_err(|source| ClaraError::Io {
                    path: plan.part_path.display().to_string(),
                    source,
                })?;
            (f, 0)
        };

        let total_bytes = resp
            .content_length()
            .map(|len| len.saturating_add(downloaded_bytes));
        let mut stream = resp.bytes_stream();
        while let Some(chunk_res) = tokio::time::timeout(chunk_timeout, stream.next())
            .await
            .map_err(|_| {
                ClaraError::InvalidConfig(format!(
                    "download chunk timed out after {}s",
                    chunk_timeout.as_secs()
                ))
            })?
        {
            let chunk = chunk_res
                .map_err(|e| ClaraError::InvalidConfig(format!("download stream error: {e}")))?;
            file.write_all(&chunk)
                .await
                .map_err(|source| ClaraError::Io {
                    path: plan.part_path.display().to_string(),
                    source,
                })?;
            downloaded_bytes = downloaded_bytes.saturating_add(chunk.len() as u64);
            on_progress(DownloadProgress {
                downloaded_bytes,
                total_bytes,
            });
        }
        file.flush().await.map_err(|source| ClaraError::Io {
            path: plan.part_path.display().to_string(),
            source,
        })?;
        file.sync_all().await.map_err(|source| ClaraError::Io {
            path: plan.part_path.display().to_string(),
            source,
        })?;
        drop(file);

        if finalize_verified_blocking(plan).await? {
            return Ok(plan.dest_path.clone());
        }
        let _ = tokio::fs::remove_file(&plan.part_path).await;
        return Err(ClaraError::InvalidConfig(
            "downloaded model failed SHA-256 verification".to_string(),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    const HELLO_WORLD_SHA256: &str =
        "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";

    #[tokio::test]
    async fn download_and_resume_verifies_sha256() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0_u8; 1024];
            let n = socket.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(
                req.to_ascii_lowercase().contains("range: bytes=6-"),
                "unexpected req: {req}"
            );
            let body = b"world";
            let resp = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            socket.write_all(body).await.unwrap();
        });

        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("model.bin");
        let mut plan = ResumableDownloadPlan::new(
            format!("http://{addr}/model.bin"),
            &dest,
            HELLO_WORLD_SHA256,
        );
        tokio::fs::write(&plan.part_path, b"hello ").await.unwrap();

        let client = reqwest::Client::new();
        let mut last_progress = None;
        let out = execute_resumable_download(&client, &mut plan, |p| {
            last_progress = Some(p);
        })
        .await
        .unwrap();

        server.await.unwrap();
        assert_eq!(out, dest);
        assert_eq!(tokio::fs::read(&dest).await.unwrap(), b"hello world");
        assert!(!plan.part_path.exists());
        assert_eq!(
            last_progress,
            Some(DownloadProgress {
                downloaded_bytes: 11,
                total_bytes: Some(11),
            })
        );
    }

    #[tokio::test]
    async fn download_times_out_when_request_stalls() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let _server = tokio::spawn(async move {
            let (_socket, _) = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(5)).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("stalled.bin");
        let mut plan = ResumableDownloadPlan::new(
            format!("http://{addr}/stalled.bin"),
            &dest,
            HELLO_WORLD_SHA256,
        );

        let client = reqwest::Client::new();
        let err = execute_resumable_download_with_timeouts(
            &client,
            &mut plan,
            Duration::from_millis(100),
            Duration::from_millis(100),
            |_| {},
        )
        .await
        .unwrap_err();

        assert!(
            err.to_string().contains("timed out"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn download_times_out_when_stream_chunk_stalls() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let _server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0_u8; 1024];
            let _ = socket.read(&mut buf).await.unwrap();
            let resp = "HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\nhello ";
            socket.write_all(resp.as_bytes()).await.unwrap();
            tokio::time::sleep(Duration::from_secs(5)).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("chunk_stalled.bin");
        let mut plan = ResumableDownloadPlan::new(
            format!("http://{addr}/chunk_stalled.bin"),
            &dest,
            HELLO_WORLD_SHA256,
        );

        let client = reqwest::Client::new();
        let err = execute_resumable_download_with_timeouts(
            &client,
            &mut plan,
            Duration::from_secs(2),
            Duration::from_millis(100),
            |_| {},
        )
        .await
        .unwrap_err();

        assert!(
            err.to_string().contains("timed out"),
            "unexpected error: {err}"
        );
    }
}
