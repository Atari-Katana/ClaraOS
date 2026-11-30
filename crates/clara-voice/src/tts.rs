//! Local subprocess Text-to-Speech engines (`piper` and `espeak-ng`).

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;

use clara_core::VoiceConfig;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::watch;

use crate::audio::find_first_bin;
use crate::error::{Result, VoiceError};
use crate::pipeline::{SynthesizedAudio, TtsEngine};
use crate::wav::decode_pcm16_wav;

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
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(clause.as_bytes()).await;
                let _ = stdin.write_all(b"\n").await;
                let _ = stdin.flush().await;
            }

            let output = tokio::select! {
                _ = cancel_rx.changed(), if !*cancel_rx.borrow() => {
                    return Err(VoiceError::Cancelled);
                }
                res = child.wait_with_output() => {
                    res.map_err(|e| VoiceError::Engine(format!("piper wait failed: {e}")))?
                }
            };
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
        mut cancel_rx: watch::Receiver<bool>,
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

            let output = tokio::select! {
                _ = cancel_rx.changed(), if !*cancel_rx.borrow() => {
                    return Err(VoiceError::Cancelled);
                }
                res = child.wait_with_output() => {
                    res.map_err(|e| VoiceError::Engine(format!("espeak-ng wait failed: {e}")))?
                }
            };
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
