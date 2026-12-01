//! Local subprocess Speech-to-Text engine (`whisper-cli`).

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use clara_core::VoiceConfig;
use tokio::process::Command;
use tokio::sync::watch;

use crate::audio::{find_first_bin, wait_cancelled};
use crate::error::{Result, VoiceError};
use crate::pipeline::{SttEngine, TranscriptResult};
use crate::wav::encode_pcm16_wav;

static WAV_SEQ: AtomicU64 = AtomicU64::new(0);
const STT_TIMEOUT: Duration = Duration::from_secs(120);

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Local `whisper-cli` STT engine writing a temporary WAV and reading stdout.
#[derive(Debug, Clone)]
pub struct WhisperCliSttEngine {
    binary_path: PathBuf,
    model_path: PathBuf,
}

impl WhisperCliSttEngine {
    /// Construct a `whisper-cli` STT engine with explicit binary and GGML model paths.
    #[must_use]
    pub fn new(binary_path: PathBuf, model_path: PathBuf) -> Self {
        Self {
            binary_path,
            model_path,
        }
    }

    /// Resolve a `WhisperCliSttEngine` from [`VoiceConfig`] and environment overrides.
    #[must_use]
    pub fn from_config(cfg: &VoiceConfig) -> Option<Self> {
        let binary_path = cfg
            .stt_binary
            .clone()
            .or_else(|| std::env::var_os("CLARA_WHISPER_BIN").map(PathBuf::from))
            .or_else(|| find_first_bin(&["whisper-cli", "whisper-cpp", "main"]))?;
        let model_path = cfg.stt_model.clone()?;
        if !binary_path.is_file() || !model_path.is_file() {
            return None;
        }
        Some(Self::new(binary_path, model_path))
    }
}

impl SttEngine for WhisperCliSttEngine {
    fn transcribe<'a>(
        &'a self,
        pcm_16k_mono: &'a [i16],
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<TranscriptResult>> + Send + 'a>> {
        Box::pin(async move {
            if *cancel_rx.borrow() {
                return Err(VoiceError::Cancelled);
            }
            let started = Instant::now();
            let wav_bytes = encode_pcm16_wav(pcm_16k_mono, 16_000, 1);
            let seq = WAV_SEQ.fetch_add(1, Ordering::Relaxed);
            let wav_path = std::env::temp_dir()
                .join(format!("clara-stt-{}-{seq}.wav", std::process::id()));
            std::fs::write(&wav_path, &wav_bytes)
                .map_err(|e| VoiceError::Engine(format!("write temp WAV failed: {e}")))?;
            let _wav_guard = TempFileGuard(wav_path.clone());

            let mut cmd = Command::new(&self.binary_path);
            cmd.arg("-m")
                .arg(&self.model_path)
                .arg("-f")
                .arg(&wav_path)
                .arg("--no-timestamps")
                .arg("-nt")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);

            let child = cmd
                .spawn()
                .map_err(|e| VoiceError::Engine(format!("spawn whisper-cli failed: {e}")))?;

            let output = tokio::select! {
                () = wait_cancelled(&mut cancel_rx) => {
                    return Err(VoiceError::Cancelled);
                }
                () = tokio::time::sleep(STT_TIMEOUT) => {
                    return Err(VoiceError::Engine(format!(
                        "whisper-cli timed out after {}s",
                        STT_TIMEOUT.as_secs()
                    )));
                }
                res = child.wait_with_output() => {
                    res.map_err(|e| VoiceError::Engine(format!("whisper-cli failed: {e}")))?
                }
            };

            if !output.status.success() {
                let err_txt = String::from_utf8_lossy(&output.stderr);
                return Err(VoiceError::Engine(format!(
                    "whisper-cli exited with {}: {}",
                    output.status,
                    err_txt.trim()
                )));
            }

            let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
            let audio_ms =
                (f64::from(u32::try_from(pcm_16k_mono.len()).unwrap_or(u32::MAX)) / 16_000.0)
                    * 1000.0;
            let real_time_factor = if audio_ms > 0.0 {
                latency_ms / audio_ms
            } else {
                0.0
            };

            Ok(TranscriptResult {
                text,
                latency_ms,
                real_time_factor,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn spawn_failure_removes_temp_wav_file() {
        let seq_before = WAV_SEQ.load(Ordering::Relaxed);
        let expected_wav = std::env::temp_dir()
            .join(format!("clara-stt-{}-{seq_before}.wav", std::process::id()));

        let engine = WhisperCliSttEngine::new(
            PathBuf::from("/nonexistent-clara-whisper-bin"),
            PathBuf::from("/nonexistent-clara-whisper-model"),
        );
        let (_tx, rx) = watch::channel(false);
        let err = engine.transcribe(&[0_i16; 160], rx).await.unwrap_err();
        assert!(matches!(err, VoiceError::Engine(_)));
        assert!(
            !expected_wav.exists(),
            "temporary WAV file should be removed on spawn failure"
        );
    }

    #[tokio::test]
    async fn transcribe_returns_cancelled_when_already_cancelled() {
        let engine = WhisperCliSttEngine::new(
            PathBuf::from("/nonexistent-clara-whisper-bin"),
            PathBuf::from("/nonexistent-clara-whisper-model"),
        );
        let (_tx, rx) = watch::channel(true);
        let err = engine
            .transcribe(&[0_i16; 160], rx)
            .await
            .expect_err("expected cancellation");
        assert!(matches!(err, VoiceError::Cancelled));
    }

    #[tokio::test]
    async fn transcribe_ignores_dropped_sender_and_completes() {
        let engine = WhisperCliSttEngine::new(PathBuf::from("true"), PathBuf::from("ignored"));
        let (tx, rx) = watch::channel(false);
        drop(tx);
        let res = engine
            .transcribe(&[0_i16; 160], rx)
            .await
            .expect("dropped sender must not cancel");
        assert!(res.text.is_empty());
    }
}
