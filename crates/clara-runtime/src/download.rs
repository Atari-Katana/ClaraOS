//! Resumable HTTP `Range` model downloader with SHA-256 verification.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;

use clara_core::{verify_sha256_file, ClaraError, ResumableDownloadPlan, Result};
use futures_util::StreamExt;
use reqwest::header::RANGE;

/// Progress snapshot emitted during [`execute_resumable_download`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
}

/// Download `plan.url` to `plan.part_path` using HTTP `Range` resumption, verify
/// SHA-256, and atomically promote to `plan.dest_path`.
#[allow(clippy::too_many_lines)]
pub async fn execute_resumable_download<F>(
    client: &reqwest::Client,
    plan: &mut ResumableDownloadPlan,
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
        std::fs::create_dir_all(parent).map_err(|source| ClaraError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }

    if plan.dest_path.exists()
        && verify_sha256_file(&plan.dest_path, &plan.expected_sha256_hex)?
    {
        return Ok(plan.dest_path.clone());
    }

    let mut attempt = 0_u8;
    loop {
        let existing_len = std::fs::metadata(&plan.part_path).map_or(0, |m| m.len());
        plan.resume_from_bytes = existing_len;

        let mut req = client.get(&plan.url);
        if existing_len > 0 {
            req = req.header(RANGE, format!("bytes={existing_len}-"));
        }

        let resp = req
            .send()
            .await
            .map_err(|e| ClaraError::InvalidConfig(format!("download request failed: {e}")))?;
        let status = resp.status();

        if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            if plan.finalize_verified()? {
                return Ok(plan.dest_path.clone());
            }
            let _ = std::fs::remove_file(&plan.part_path);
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
            let f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&plan.part_path)
                .map_err(|source| ClaraError::Io {
                    path: plan.part_path.display().to_string(),
                    source,
                })?;
            (f, existing_len)
        } else {
            let f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&plan.part_path)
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
        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res.map_err(|e| {
                ClaraError::InvalidConfig(format!("download stream error: {e}"))
            })?;
            file.write_all(&chunk).map_err(|source| ClaraError::Io {
                path: plan.part_path.display().to_string(),
                source,
            })?;
            downloaded_bytes = downloaded_bytes.saturating_add(chunk.len() as u64);
            on_progress(DownloadProgress {
                downloaded_bytes,
                total_bytes,
            });
        }
        file.sync_all().map_err(|source| ClaraError::Io {
            path: plan.part_path.display().to_string(),
            source,
        })?;
        drop(file);

        if plan.finalize_verified()? {
            return Ok(plan.dest_path.clone());
        }
        let _ = std::fs::remove_file(&plan.part_path);
        return Err(ClaraError::InvalidConfig(
            "downloaded model failed SHA-256 verification".to_string(),
        ));
    }
}
