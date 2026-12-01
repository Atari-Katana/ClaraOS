//! Local subprocess Text-to-Speech engines (`piper` and `espeak-ng`).

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clara_core::VoiceConfig;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, Command};
use tokio::sync::watch;

use crate::audio::find_first_bin;
use crate::error::{Result, VoiceError};
use crate::pipeline::{SynthesizedAudio, TtsEngine};
use crate::wav::decode_pcm16_wav;

const TTS_TIMEOUT: Duration = Duration::from_secs(30);

async fn wait_cancelled(cancel_rx: &mut watch::Receiver<bool>) {
    loop {
        if *cancel_rx.borrow_and_update() {
            return;
        }
        if cancel_rx.changed().await.is_err() {
            // Sender dropped without cancelling; never resolve as cancelled.
            std::future::pending::<()>().await;
        }
    }
}

async fn write_tts_stdin_with_timeout(
    mut stdin: tokio::process::ChildStdin,
    clause: &str,
    cancel_rx: &mut watch::Receiver<bool>,
    engine_name: &str,
    timeout: Duration,
) -> Result<()> {
    if *cancel_rx.borrow() {
        return Err(VoiceError::Cancelled);
    }
    let write_fut = async {
        let _ = stdin.write_all(clause.as_bytes()).await;
        let _ = stdin.write_all(b"\n").await;
        let _ = stdin.flush().await;
    };
    tokio::select! {
        () = wait_cancelled(cancel_rx) => Err(VoiceError::Cancelled),
        () = tokio::time::sleep(timeout) => Err(VoiceError::Engine(format!(
            "{engine_name} timed out after {}s",
            timeout.as_secs()
        ))),
        () = write_fut => Ok(()),
    }
}

async fn wait_for_tts_child_with_timeout(
    child: Child,
    mut cancel_rx: watch::Receiver<bool>,
    engine_name: &str,
    timeout: Duration,
) -> Result<std::process::Output> {
    if *cancel_rx.borrow() {
        return Err(VoiceError::Cancelled);
    }
    tokio::select! {
        () = wait_cancelled(&mut cancel_rx) => {
            Err(VoiceError::Cancelled)
        }
        () = tokio::time::sleep(timeout) => {
            Err(VoiceError::Engine(format!(
                "{engine_name} timed out after {}s",
                timeout.as_secs()
            )))
        }
        res = child.wait_with_output() => {
            res.map_err(|e| VoiceError::Engine(format!("{engine_name} wait failed: {e}")))
        }
    }
}

async fn wait_for_tts_child(
    child: Child,
    cancel_rx: watch::Receiver<bool>,
    engine_name: &str,
) -> Result<std::process::Output> {
    wait_for_tts_child_with_timeout(child, cancel_rx, engine_name, TTS_TIMEOUT).await
}

/// Local `piper` neural TTS engine reading raw `s16le` PCM from stdout.
#[derive(Debug, Clone)]
pub struct PiperTtsEngine {
    binary_path: PathBuf,
    model_path: PathBuf,
    sample_rate_hz: u32,
}

impl PiperTtsEngine {
    /// Construct a `PiperTtsEngine` with explicit binary, ONNX model, and sample rate.
    #[must_use]
    pub fn new(binary_path: PathBuf, model_path: PathBuf, sample_rate_hz: u32) -> Self {
        Self {
            binary_path,
            model_path,
            sample_rate_hz,
        }
    }
}

impl TtsEngine for PiperTtsEngine {
    fn synthesize_clause<'a>(
        &'a self,
        clause: &'a str,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<SynthesizedAudio>> + Send + 'a>> {
        Box::pin(async move {
            if *cancel_rx.borrow() {
                return Err(VoiceError::Cancelled);
            }
            let started = Instant::now();
            let mut cmd = Command::new(&self.binary_path);
            cmd.arg("--model")
                .arg(&self.model_path)
                .arg("--output-raw")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);

            let mut child = cmd
                .spawn()
                .map_err(|e| VoiceError::Engine(format!("spawn piper failed: {e}")))?;
            if let Some(stdin) = child.stdin.take() {
                write_tts_stdin_with_timeout(stdin, clause, &mut cancel_rx, "piper", TTS_TIMEOUT)
                    .await?;
            }

            let output = wait_for_tts_child(child, cancel_rx, "piper").await?;
            if !output.status.success() {
                return Err(VoiceError::Engine(format!(
                    "piper exited with {}",
                    output.status
                )));
            }

            let mut pcm_s16 = Vec::with_capacity(output.stdout.len() / 2);
            for pair in output.stdout.chunks_exact(2) {
                pcm_s16.push(i16::from_le_bytes([pair[0], pair[1]]));
            }
            let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
            let audio_ms = (f64::from(u32::try_from(pcm_s16.len()).unwrap_or(u32::MAX))
                / f64::from(self.sample_rate_hz.max(1)))
                * 1000.0;
            let real_time_factor = if audio_ms > 0.0 {
                latency_ms / audio_ms
            } else {
                0.0
            };

            Ok(SynthesizedAudio {
                sample_rate_hz: self.sample_rate_hz,
                pcm_s16,
                latency_ms,
                real_time_factor,
            })
        })
    }
}

/// Local `espeak-ng` TTS fallback engine (decodes `--stdout` WAV).
#[derive(Debug, Clone)]
pub struct EspeakNgTtsEngine {
    binary_path: PathBuf,
    voice: Option<String>,
}

impl EspeakNgTtsEngine {
    /// Construct an `EspeakNgTtsEngine` using `binary_path`.
    #[must_use]
    pub fn new(binary_path: PathBuf, voice: Option<String>) -> Self {
        Self { binary_path, voice }
    }
}

impl TtsEngine for EspeakNgTtsEngine {
    fn synthesize_clause<'a>(
        &'a self,
        clause: &'a str,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<SynthesizedAudio>> + Send + 'a>> {
        Box::pin(async move {
            if *cancel_rx.borrow() {
                return Err(VoiceError::Cancelled);
            }
            let started = Instant::now();
            let mut cmd = Command::new(&self.binary_path);
            cmd.arg("--stdout");
            if let Some(ref v) = self.voice {
                cmd.arg("-v").arg(v);
            }
            cmd.arg(clause)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);

            let child = cmd
                .spawn()
                .map_err(|e| VoiceError::Engine(format!("spawn espeak-ng failed: {e}")))?;

            let output = wait_for_tts_child(child, cancel_rx, "espeak-ng").await?;
            if !output.status.success() {
                return Err(VoiceError::Engine(format!(
                    "espeak-ng exited with {}",
                    output.status
                )));
            }

            let (sample_rate_hz, _channels, pcm_s16) = decode_pcm16_wav(&output.stdout)?;
            let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
            let audio_ms = (f64::from(u32::try_from(pcm_s16.len()).unwrap_or(u32::MAX))
                / f64::from(sample_rate_hz.max(1)))
                * 1000.0;
            let real_time_factor = if audio_ms > 0.0 {
                latency_ms / audio_ms
            } else {
                0.0
            };

            Ok(SynthesizedAudio {
                sample_rate_hz,
                pcm_s16,
                latency_ms,
                real_time_factor,
            })
        })
    }
}

/// Resolve the best available local TTS engine (`piper` preferred if configured, else `espeak-ng`).
#[must_use]
pub fn build_tts_engine(cfg: &VoiceConfig) -> Option<Arc<dyn TtsEngine>> {
    if cfg.tts_engine != "espeak-ng" {
        let piper_bin = cfg
            .tts_binary
            .clone()
            .or_else(|| std::env::var_os("CLARA_PIPER_BIN").map(PathBuf::from))
            .or_else(|| find_first_bin(&["piper"]));
        if let (Some(bin), Some(model)) = (piper_bin, cfg.tts_model.clone()) {
            if bin.is_file() && model.is_file() {
                return Some(Arc::new(PiperTtsEngine::new(bin, model, 22_050)));
            }
        }
    }

    let espeak_bin = cfg
        .tts_binary
        .clone()
        .or_else(|| std::env::var_os("CLARA_ESPEAK_BIN").map(PathBuf::from))
        .or_else(|| find_first_bin(&["espeak-ng", "espeak"]))?;
    if espeak_bin.is_file() {
        return Some(Arc::new(EspeakNgTtsEngine::new(espeak_bin, None)));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spawn_sleep(secs: &str) -> Child {
        Command::new("sleep")
            .arg(secs)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn sleep")
    }

    #[tokio::test]
    async fn wait_for_tts_child_returns_cancelled_when_already_cancelled() {
        let (_tx, rx) = watch::channel(true);
        let child = spawn_sleep("5");
        let err = wait_for_tts_child_with_timeout(child, rx, "test", Duration::from_secs(5))
            .await
            .expect_err("expected cancellation");
        assert!(matches!(err, VoiceError::Cancelled));
    }

    #[tokio::test]
    async fn wait_for_tts_child_ignores_dropped_sender_and_completes() {
        let (tx, rx) = watch::channel(false);
        drop(tx);
        let child = Command::new("true")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn true");
        let output = wait_for_tts_child_with_timeout(child, rx, "test", Duration::from_secs(5))
            .await
            .expect("dropped sender must not cancel");
        assert!(output.status.success());
    }

    #[tokio::test]
    async fn wait_for_tts_child_ignores_false_update_and_cancels_on_true() {
        let (tx, rx) = watch::channel(false);
        let child = spawn_sleep("5");
        let canceller = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            let _ = tx.send(false);
            tokio::time::sleep(Duration::from_millis(20)).await;
            let _ = tx.send(true);
        });
        let err = wait_for_tts_child_with_timeout(child, rx, "test", Duration::from_secs(5))
            .await
            .expect_err("expected cancellation on true");
        canceller.await.expect("canceller task");
        assert!(matches!(err, VoiceError::Cancelled));
    }

    #[tokio::test]
    async fn wait_for_tts_child_times_out() {
        let (_tx, rx) = watch::channel(false);
        let child = spawn_sleep("5");
        let err = wait_for_tts_child_with_timeout(child, rx, "test", Duration::from_millis(30))
            .await
            .expect_err("expected timeout");
        assert!(matches!(err, VoiceError::Engine(msg) if msg.contains("timed out")));
    }

    #[tokio::test]
    async fn write_tts_stdin_returns_cancelled_when_already_cancelled() {
        let (_tx, mut rx) = watch::channel(true);
        let mut child = Command::new("cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn cat");
        let stdin = child.stdin.take().expect("stdin");
        let err = write_tts_stdin_with_timeout(
            stdin,
            "hello",
            &mut rx,
            "piper",
            Duration::from_secs(5),
        )
        .await
        .expect_err("expected cancellation");
        assert!(matches!(err, VoiceError::Cancelled));
    }

    #[tokio::test]
    async fn write_tts_stdin_cancels_and_times_out_on_blocked_pipe() {
        // `sleep 5` never reads stdin; writing > pipe buffer (~64 KiB) blocks in write_all.
        let payload = "x".repeat(256 * 1024);

        let (_tx, mut rx) = watch::channel(false);
        let mut child = Command::new("sleep")
            .arg("5")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn sleep");
        let stdin = child.stdin.take().expect("stdin");
        let err = write_tts_stdin_with_timeout(
            stdin,
            &payload,
            &mut rx,
            "piper",
            Duration::from_millis(30),
        )
        .await
        .expect_err("expected stdin write timeout");
        assert!(matches!(err, VoiceError::Engine(msg) if msg.contains("timed out")));
    }
}
