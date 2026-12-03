//! Local subprocess audio capture and playback abstractions (`PipeWire` / `PulseAudio` / ALSA).

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::watch;

use crate::error::{Result, VoiceError};
use crate::pipeline::SynthesizedAudio;

/// Maximum raw PCM capture buffer size (32 MiB).
const MAX_CAPTURE_BYTES: usize = 32 * 1024 * 1024;
const PLAYBACK_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

pub(crate) async fn wait_cancelled(cancel_rx: &mut watch::Receiver<bool>) {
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

async fn write_playback_stdin_with_timeout(
    mut stdin: tokio::process::ChildStdin,
    pcm_s16: &[i16],
    cancel_rx: &mut watch::Receiver<bool>,
    timeout: Duration,
) -> Result<()> {
    if *cancel_rx.borrow() {
        return Err(VoiceError::Cancelled);
    }
    let mut bytes = Vec::with_capacity(pcm_s16.len() * 2);
    for &s in pcm_s16 {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    let write_fut = async {
        let _ = stdin.write_all(&bytes).await;
        let _ = stdin.flush().await;
    };
    tokio::select! {
        () = wait_cancelled(cancel_rx) => Err(VoiceError::Cancelled),
        () = tokio::time::sleep(timeout) => Err(VoiceError::Engine(format!(
            "audio playback stdin write timed out after {}s",
            timeout.as_secs()
        ))),
        () = write_fut => Ok(()),
    }
}

/// Local microphone audio capture abstraction.
pub trait AudioCapture: Send + Sync {
    fn record_until_cancel<'a>(
        &'a self,
        sample_rate_hz: u32,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<i16>>> + Send + 'a>>;
}

/// Local speaker audio playback abstraction.
pub trait AudioPlayback: Send + Sync {
    fn play_pcm<'a>(
        &'a self,
        audio: &'a SynthesizedAudio,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>>;
}

/// Subprocess-backed audio I/O using `pw-record`/`pw-play`, `parec`/`paplay`, or `arecord`/`aplay`.
#[derive(Debug, Clone)]
pub struct SubprocessAudioBackend {
    record_bin: Option<PathBuf>,
    play_bin: Option<PathBuf>,
}

impl SubprocessAudioBackend {
    /// Probe the host for available `PipeWire`, `PulseAudio`, or ALSA CLI tools.
    #[must_use]
    pub fn probe() -> Self {
        Self {
            record_bin: find_first_bin(&["pw-record", "parec", "arecord"]),
            play_bin: find_first_bin(&["pw-play", "paplay", "aplay"]),
        }
    }

    /// Construct with explicit record/play binaries (useful for tests).
    #[must_use]
    pub fn with_binaries(record_bin: Option<PathBuf>, play_bin: Option<PathBuf>) -> Self {
        Self {
            record_bin,
            play_bin,
        }
    }
}

impl AudioCapture for SubprocessAudioBackend {
    fn record_until_cancel<'a>(
        &'a self,
        sample_rate_hz: u32,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<i16>>> + Send + 'a>> {
        Box::pin(async move {
            let Some(ref bin) = self.record_bin else {
                return Err(VoiceError::Engine(
                    "no local audio capture binary found (pw-record/parec/arecord)".to_string(),
                ));
            };
            if *cancel_rx.borrow() {
                return Err(VoiceError::Cancelled);
            }

            let name = bin.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            let mut cmd = Command::new(bin);
            if name == "arecord" {
                cmd.args([
                    "-q",
                    "-f",
                    "S16_LE",
                    "-c",
                    "1",
                    "-r",
                    &sample_rate_hz.to_string(),
                    "-t",
                    "raw",
                    "-",
                ]);
            } else if name == "parec" {
                cmd.args([
                    "--format=s16le",
                    "--channels=1",
                    &format!("--rate={sample_rate_hz}"),
                ]);
            } else {
                cmd.args([
                    "--format=s16",
                    "--channels=1",
                    &format!("--rate={sample_rate_hz}"),
                    "-",
                ]);
            }
            cmd.stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true);

            let mut child = cmd
                .spawn()
                .map_err(|e| VoiceError::Engine(format!("spawn audio capture failed: {e}")))?;
            let mut stdout = child
                .stdout
                .take()
                .ok_or_else(|| VoiceError::Engine("capture stdout missing".to_string()))?;

            let mut raw = Vec::new();
            let mut buf = [0_u8; 4096];
            loop {
                tokio::select! {
                    () = wait_cancelled(&mut cancel_rx) => {
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                        break;
                    }
                    read_res = stdout.read(&mut buf) => {
                        match read_res {
                            Ok(0) => break,
                            Ok(n) => {
                                let remaining = MAX_CAPTURE_BYTES.saturating_sub(raw.len());
                                let take = n.min(remaining);
                                raw.extend_from_slice(&buf[..take]);
                                if raw.len() >= MAX_CAPTURE_BYTES {
                                    let _ = child.kill().await;
                                    let _ = child.wait().await;
                                    break;
                                }
                            }
                            Err(e) => {
                                let _ = child.kill().await;
                                return Err(VoiceError::Engine(format!("audio capture read failed: {e}")));
                            }
                        }
                    }
                }
            }

            let mut samples = Vec::with_capacity(raw.len() / 2);
            for pair in raw.chunks_exact(2) {
                samples.push(i16::from_le_bytes([pair[0], pair[1]]));
            }
            Ok(samples)
        })
    }
}

impl AudioPlayback for SubprocessAudioBackend {
    fn play_pcm<'a>(
        &'a self,
        audio: &'a SynthesizedAudio,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move {
            let Some(ref bin) = self.play_bin else {
                return Err(VoiceError::Engine(
                    "no local audio playback binary found (pw-play/paplay/aplay)".to_string(),
                ));
            };
            if *cancel_rx.borrow() {
                return Err(VoiceError::Cancelled);
            }

            let name = bin.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            let mut cmd = Command::new(bin);
            if name == "aplay" {
                cmd.args([
                    "-q",
                    "-f",
                    "S16_LE",
                    "-c",
                    "1",
                    "-r",
                    &audio.sample_rate_hz.to_string(),
                    "-t",
                    "raw",
                    "-",
                ]);
            } else if name == "paplay" {
                cmd.args([
                    "--raw",
                    "--format=s16le",
                    "--channels=1",
                    &format!("--rate={}", audio.sample_rate_hz),
                ]);
            } else {
                cmd.args([
                    "--format=s16",
                    "--channels=1",
                    &format!("--rate={}", audio.sample_rate_hz),
                    "-",
                ]);
            }
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true);

            let mut child = cmd
                .spawn()
                .map_err(|e| VoiceError::Engine(format!("spawn audio playback failed: {e}")))?;
            if let Some(stdin) = child.stdin.take() {
                if let Err(err) = write_playback_stdin_with_timeout(
                    stdin,
                    &audio.pcm_s16,
                    &mut cancel_rx,
                    PLAYBACK_WRITE_TIMEOUT,
                )
                .await
                {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    return Err(err);
                }
            }

            tokio::select! {
                () = wait_cancelled(&mut cancel_rx) => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    Err(VoiceError::Cancelled)
                }
                status = child.wait() => {
                    let exit = status.map_err(|e| VoiceError::Engine(format!("audio playback wait failed: {e}")))?;
                    if !exit.success() {
                        return Err(VoiceError::Engine(format!("audio playback exited with {exit}")));
                    }
                    Ok(())
                }
            }
        })
    }
}

pub(crate) fn find_first_bin(candidates: &[&str]) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for cand in candidates {
            let full = dir.join(cand);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spawn_sleep(secs: &str) -> tokio::process::Child {
        Command::new("sleep")
            .arg(secs)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn sleep")
    }

    #[tokio::test]
    async fn wait_cancelled_ignores_dropped_sender_and_false_updates() {
        let (tx, mut rx) = watch::channel(false);
        let _ = tx.send(false);
        assert!(
            tokio::time::timeout(Duration::from_millis(20), wait_cancelled(&mut rx))
                .await
                .is_err()
        );
        drop(tx);
        assert!(
            tokio::time::timeout(Duration::from_millis(20), wait_cancelled(&mut rx))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn write_playback_stdin_returns_cancelled_when_already_cancelled() {
        let (_tx, mut rx) = watch::channel(true);
        let mut child = spawn_sleep("5");
        let stdin = child.stdin.take().expect("stdin");
        let pcm = vec![0_i16; 16];
        let err = write_playback_stdin_with_timeout(stdin, &pcm, &mut rx, Duration::from_secs(5))
            .await
            .expect_err("expected cancellation");
        assert!(matches!(err, VoiceError::Cancelled));
    }

    #[tokio::test]
    async fn write_playback_stdin_cancels_on_barge_in_with_large_audio() {
        // >64 KiB payload (256 KiB) blocks in write_all when child never reads stdin.
        let pcm = vec![1_i16; 128 * 1024];
        let (tx, mut rx) = watch::channel(false);
        let mut child = spawn_sleep("5");
        let stdin = child.stdin.take().expect("stdin");

        let canceller = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            let _ = tx.send(false);
            tokio::time::sleep(Duration::from_millis(20)).await;
            let _ = tx.send(true);
        });

        let err = write_playback_stdin_with_timeout(stdin, &pcm, &mut rx, Duration::from_secs(5))
            .await
            .expect_err("expected barge-in cancellation");
        canceller.await.expect("canceller task");
        assert!(matches!(err, VoiceError::Cancelled));
    }

    #[tokio::test]
    async fn write_playback_stdin_times_out_on_blocked_pipe() {
        let pcm = vec![1_i16; 128 * 1024];
        let (_tx, mut rx) = watch::channel(false);
        let mut child = spawn_sleep("5");
        let stdin = child.stdin.take().expect("stdin");

        let err =
            write_playback_stdin_with_timeout(stdin, &pcm, &mut rx, Duration::from_millis(30))
                .await
                .expect_err("expected stdin write timeout");
        assert!(matches!(err, VoiceError::Engine(msg) if msg.contains("timed out")));
    }
}
