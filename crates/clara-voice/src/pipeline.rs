//! Interruptible local voice pipeline (STT -> `ConversationCoordinator` -> `ClauseChunker` -> TTS).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use clara_conversation::ConversationCoordinator;
use tokio::sync::{mpsc, watch};

use crate::audio::AudioPlayback;
use crate::cadence::ClauseChunker;
use crate::error::{Result, VoiceError};

/// Result of speech-to-text transcription.
#[derive(Debug, Clone)]
pub struct TranscriptResult {
    pub text: String,
    pub latency_ms: f64,
    pub real_time_factor: f64,
}

/// Result of text-to-speech synthesis for one clause.
#[derive(Debug, Clone)]
pub struct SynthesizedAudio {
    pub sample_rate_hz: u32,
    pub pcm_s16: Vec<i16>,
    pub latency_ms: f64,
    pub real_time_factor: f64,
}

/// Local native Speech-to-Text engine trait (zero paid APIs / Python).
pub trait SttEngine: Send + Sync {
    fn transcribe<'a>(
        &'a self,
        pcm_16k_mono: &'a [i16],
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<TranscriptResult>> + Send + 'a>>;
}

/// Local native Text-to-Speech engine trait (zero paid APIs / Python).
pub trait TtsEngine: Send + Sync {
    fn synthesize_clause<'a>(
        &'a self,
        clause: &'a str,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<SynthesizedAudio>> + Send + 'a>>;
}

/// Metrics captured for a complete voice turn.
#[derive(Debug, Clone)]
pub struct VoiceTurnMetrics {
    pub transcript: String,
    pub reply_text: String,
    pub stt_latency_ms: f64,
    pub stt_rtf: f64,
    pub tts_first_clause_ms: f64,
    pub tts_clauses_spoken: usize,
    pub total_samples: usize,
}

/// Coordinates local STT, `ConversationCoordinator`, natural clause chunking, and TTS
/// with barge-in cancellation.
pub struct VoicePipeline {
    stt: Arc<dyn SttEngine>,
    tts: Arc<dyn TtsEngine>,
    playback: Option<Arc<dyn AudioPlayback>>,
    conversation: Arc<ConversationCoordinator>,
}

/// Standalone streaming TTS + playback sink decoupled from [`ConversationCoordinator`].
pub struct TtsStreamSink {
    tts: Arc<dyn TtsEngine>,
    playback: Option<Arc<dyn AudioPlayback>>,
}

impl TtsStreamSink {
    /// Construct a new standalone TTS stream sink.
    #[must_use]
    pub fn new(tts: Arc<dyn TtsEngine>, playback: Option<Arc<dyn AudioPlayback>>) -> Self {
        Self { tts, playback }
    }

    /// Consume streaming LLM token deltas, chunk into clauses, synthesize, and play back.
    pub async fn consume_deltas(
        &self,
        mut delta_rx: mpsc::Receiver<String>,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<VoiceTurnMetrics> {
        if *cancel_rx.borrow() {
            return Err(VoiceError::Cancelled);
        }

        let stream_start = Instant::now();
        let mut chunker = ClauseChunker::default();
        let mut full_reply = String::new();
        let mut first_clause_ms = None;
        let mut total_samples = 0usize;
        let mut spoken = 0usize;
        let mut cancel_closed = false;

        loop {
            let maybe_delta = tokio::select! {
                res = cancel_rx.changed(), if !cancel_closed => {
                    if res.is_err() {
                        cancel_closed = true;
                    }
                    if *cancel_rx.borrow() {
                        return Err(VoiceError::Cancelled);
                    }
                    continue;
                }
                delta = delta_rx.recv() => delta,
            };
            let Some(delta) = maybe_delta else {
                break;
            };

            full_reply.push_str(&delta);
            for clause in chunker.push_delta(&delta) {
                let audio = self
                    .tts
                    .synthesize_clause(&clause, cancel_rx.clone())
                    .await?;
                if let Some(ref pb) = self.playback {
                    pb.play_pcm(&audio, cancel_rx.clone()).await?;
                }
                if first_clause_ms.is_none() {
                    first_clause_ms = Some(stream_start.elapsed().as_secs_f64() * 1000.0);
                }
                total_samples += audio.pcm_s16.len();
                spoken += 1;
            }
        }

        if let Some(tail) = chunker.flush() {
            let audio = self.tts.synthesize_clause(&tail, cancel_rx.clone()).await?;
            if let Some(ref pb) = self.playback {
                pb.play_pcm(&audio, cancel_rx.clone()).await?;
            }
            if first_clause_ms.is_none() {
                first_clause_ms = Some(stream_start.elapsed().as_secs_f64() * 1000.0);
            }
            total_samples += audio.pcm_s16.len();
            spoken += 1;
        }

        Ok(VoiceTurnMetrics {
            transcript: String::new(),
            reply_text: full_reply,
            stt_latency_ms: 0.0,
            stt_rtf: 0.0,
            tts_first_clause_ms: first_clause_ms.unwrap_or(0.0),
            tts_clauses_spoken: spoken,
            total_samples,
        })
    }
}

impl VoicePipeline {
    /// Create a new interruptible voice pipeline.
    #[must_use]
    pub fn new(
        stt: Arc<dyn SttEngine>,
        tts: Arc<dyn TtsEngine>,
        conversation: Arc<ConversationCoordinator>,
    ) -> Self {
        Self {
            stt,
            tts,
            playback: None,
            conversation,
        }
    }

    /// Attach an [`AudioPlayback`] sink for live PCM output per clause.
    #[must_use]
    pub fn with_playback(mut self, playback: Arc<dyn AudioPlayback>) -> Self {
        self.playback = Some(playback);
        self
    }

    /// Process one spoken user turn with barge-in cancellation support.
    pub async fn process_voice_turn(
        &self,
        pcm_16k_mono: &[i16],
        cancel_rx: watch::Receiver<bool>,
    ) -> Result<VoiceTurnMetrics> {
        if *cancel_rx.borrow() {
            return Err(VoiceError::Cancelled);
        }

        let stt_res = self.stt.transcribe(pcm_16k_mono, cancel_rx.clone()).await?;
        if stt_res.text.trim().is_empty() {
            return Err(VoiceError::EmptyTranscript);
        }
        let reply = self
            .conversation
            .handle_user_turn(&stt_res.text, cancel_rx.clone())
            .await?;

        let mut chunker = ClauseChunker::default();
        let mut clauses = chunker.push_delta(&reply);
        if let Some(tail) = chunker.flush() {
            clauses.push(tail);
        }

        let tts_start = Instant::now();
        let mut first_clause_ms = None;
        let mut total_samples = 0usize;
        let mut spoken = 0usize;
        let total_clauses = clauses.len();

        for clause in clauses {
            if *cancel_rx.borrow() {
                self.record_barge_in(spoken, total_clauses, &reply);
                return Err(VoiceError::Cancelled);
            }
            let audio = match self.tts.synthesize_clause(&clause, cancel_rx.clone()).await {
                Ok(audio) => audio,
                Err(VoiceError::Cancelled) => {
                    self.record_barge_in(spoken, total_clauses, &reply);
                    return Err(VoiceError::Cancelled);
                }
                Err(err) => return Err(err),
            };
            if let Some(ref pb) = self.playback {
                if let Err(err) = pb.play_pcm(&audio, cancel_rx.clone()).await {
                    if matches!(err, VoiceError::Cancelled) {
                        self.record_barge_in(spoken, total_clauses, &reply);
                    }
                    return Err(err);
                }
            }
            if first_clause_ms.is_none() {
                first_clause_ms = Some(tts_start.elapsed().as_secs_f64() * 1000.0);
            }
            total_samples += audio.pcm_s16.len();
            spoken += 1;
        }

        Ok(VoiceTurnMetrics {
            transcript: stt_res.text,
            reply_text: reply,
            stt_latency_ms: stt_res.latency_ms,
            stt_rtf: stt_res.real_time_factor,
            tts_first_clause_ms: first_clause_ms.unwrap_or(0.0),
            tts_clauses_spoken: spoken,
            total_samples,
        })
    }

    fn record_barge_in(&self, spoken: usize, total_clauses: usize, reply: &str) {
        let _ = self.conversation.record_episodic_note(
            format!("Clara (voice interrupted after {spoken}/{total_clauses} clauses): {reply}"),
            clara_core::temporal::Actor::Clara,
            "voice_barge_in",
        );
    }

    /// Pipe streaming LLM token deltas through [`ClauseChunker`] directly into
    /// [`TtsEngine`] so audio synthesis begins on the first completed clause.
    pub async fn stream_tokens_to_tts(
        &self,
        mut delta_rx: mpsc::Receiver<String>,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<VoiceTurnMetrics> {
        if *cancel_rx.borrow() {
            return Err(VoiceError::Cancelled);
        }

        let stream_start = Instant::now();
        let mut chunker = ClauseChunker::default();
        let mut full_reply = String::new();
        let mut first_clause_ms = None;
        let mut total_samples = 0usize;
        let mut spoken = 0usize;
        let mut cancel_closed = false;

        loop {
            let maybe_delta = tokio::select! {
                res = cancel_rx.changed(), if !cancel_closed => {
                    if res.is_err() {
                        cancel_closed = true;
                    }
                    if *cancel_rx.borrow() {
                        self.record_barge_in(spoken, spoken, &full_reply);
                        return Err(VoiceError::Cancelled);
                    }
                    continue;
                }
                delta = delta_rx.recv() => delta,
            };
            let Some(delta) = maybe_delta else {
                break;
            };

            full_reply.push_str(&delta);
            for clause in chunker.push_delta(&delta) {
                self.synthesize_and_play_stream_clause(
                    &clause,
                    &cancel_rx,
                    stream_start,
                    &mut first_clause_ms,
                    &mut total_samples,
                    &mut spoken,
                    &full_reply,
                )
                .await?;
            }
        }

        if let Some(tail) = chunker.flush() {
            self.synthesize_and_play_stream_clause(
                &tail,
                &cancel_rx,
                stream_start,
                &mut first_clause_ms,
                &mut total_samples,
                &mut spoken,
                &full_reply,
            )
            .await?;
        }

        Ok(VoiceTurnMetrics {
            transcript: String::new(),
            reply_text: full_reply,
            stt_latency_ms: 0.0,
            stt_rtf: 0.0,
            tts_first_clause_ms: first_clause_ms.unwrap_or(0.0),
            tts_clauses_spoken: spoken,
            total_samples,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn synthesize_and_play_stream_clause(
        &self,
        clause: &str,
        cancel_rx: &watch::Receiver<bool>,
        stream_start: Instant,
        first_clause_ms: &mut Option<f64>,
        total_samples: &mut usize,
        spoken: &mut usize,
        full_reply: &str,
    ) -> Result<()> {
        if *cancel_rx.borrow() {
            self.record_barge_in(*spoken, *spoken + 1, full_reply);
            return Err(VoiceError::Cancelled);
        }
        let audio = match self.tts.synthesize_clause(clause, cancel_rx.clone()).await {
            Ok(audio) => audio,
            Err(VoiceError::Cancelled) => {
                self.record_barge_in(*spoken, *spoken + 1, full_reply);
                return Err(VoiceError::Cancelled);
            }
            Err(err) => return Err(err),
        };
        if let Some(ref pb) = self.playback {
            if let Err(err) = pb.play_pcm(&audio, cancel_rx.clone()).await {
                if matches!(err, VoiceError::Cancelled) {
                    self.record_barge_in(*spoken, *spoken + 1, full_reply);
                }
                return Err(err);
            }
        }
        if first_clause_ms.is_none() {
            *first_clause_ms = Some(stream_start.elapsed().as_secs_f64() * 1000.0);
        }
        *total_samples += audio.pcm_s16.len();
        *spoken += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clara_conversation::ChatResponder;
    use clara_core::temporal::RecordId;
    use clara_inference::ChatMessage;
    use clara_memory::{LexicalHashEmbedder, MemoryEngine};
    use clara_supervisor::{ResourceQuota, Supervisor, SupervisorStore};

    struct FixtureStt;
    impl SttEngine for FixtureStt {
        fn transcribe<'a>(
            &'a self,
            pcm_16k_mono: &'a [i16],
            cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = Result<TranscriptResult>> + Send + 'a>> {
            Box::pin(async move {
                if *cancel_rx.borrow() {
                    return Err(VoiceError::Cancelled);
                }
                #[allow(clippy::cast_precision_loss)]
                let audio_ms = (pcm_16k_mono.len() as f64 / 16_000.0) * 1000.0;
                Ok(TranscriptResult {
                    text: "Status report please.".into(),
                    latency_ms: 12.0,
                    real_time_factor: 12.0 / audio_ms.max(1.0),
                })
            })
        }
    }

    struct FixtureTts {
        cancel_after_first: Option<watch::Sender<bool>>,
    }
    impl TtsEngine for FixtureTts {
        fn synthesize_clause<'a>(
            &'a self,
            clause: &'a str,
            cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = Result<SynthesizedAudio>> + Send + 'a>> {
            Box::pin(async move {
                if *cancel_rx.borrow() {
                    return Err(VoiceError::Cancelled);
                }
                if let Some(ref tx) = self.cancel_after_first {
                    let _ = tx.send(true);
                }
                Ok(SynthesizedAudio {
                    sample_rate_hz: 24_000,
                    pcm_s16: vec![0; clause.len() * 100],
                    latency_ms: 8.0,
                    real_time_factor: 0.05,
                })
            })
        }
    }

    struct MockChat;
    impl ChatResponder for MockChat {
        fn reply<'a>(
            &'a self,
            _messages: Vec<ChatMessage>,
            _cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = clara_conversation::Result<String>> + Send + 'a>> {
            Box::pin(async move { Ok("First clause complete. Second clause follows.".to_string()) })
        }
    }

    #[tokio::test]
    async fn voice_turn_preserves_continuity_and_supports_barge_in_cancellation() {
        let sup_store = Arc::new(SupervisorStore::open_in_memory().unwrap());
        let (sup, _) = Supervisor::start(sup_store, ResourceQuota::default()).unwrap();
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let conv = Arc::new(ConversationCoordinator::new(
            Arc::new(sup),
            mem.clone(),
            Arc::new(MockChat),
        ));
        conv.set_active_work(RecordId::new(), "Background task", 1)
            .await;

        // 1. Normal voice turn
        let pipe = VoicePipeline::new(
            Arc::new(FixtureStt),
            Arc::new(FixtureTts {
                cancel_after_first: None,
            }),
            conv.clone(),
        );
        let (_tx, rx) = watch::channel(false);
        let metrics = pipe
            .process_voice_turn(&vec![0i16; 16_000], rx)
            .await
            .unwrap();
        assert_eq!(metrics.tts_clauses_spoken, 2);
        assert!(metrics.total_samples > 0);

        // 2. Barge-in cancellation after first clause
        let (barge_tx, barge_rx) = watch::channel(false);
        let pipe_barge = VoicePipeline::new(
            Arc::new(FixtureStt),
            Arc::new(FixtureTts {
                cancel_after_first: Some(barge_tx),
            }),
            conv,
        );
        let err = pipe_barge
            .process_voice_turn(&vec![0i16; 16_000], barge_rx)
            .await
            .unwrap_err();
        assert!(matches!(err, VoiceError::Cancelled));

        let hits = mem
            .search_semantic(
                "voice interrupted",
                5,
                clara_memory::AccessClass::Internal,
                false,
                None,
            )
            .unwrap();
        assert!(
            hits.iter()
                .any(|h| h.record.content.starts_with("Clara (voice interrupted")),
            "expected barge-in interruption episodic note in memory"
        );
    }

    struct WhitespaceStt;
    impl SttEngine for WhitespaceStt {
        fn transcribe<'a>(
            &'a self,
            _pcm_16k_mono: &'a [i16],
            _cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = Result<TranscriptResult>> + Send + 'a>> {
            Box::pin(async move {
                Ok(TranscriptResult {
                    text: "   \n\t ".into(),
                    latency_ms: 4.0,
                    real_time_factor: 0.01,
                })
            })
        }
    }

    #[tokio::test]
    async fn empty_transcript_is_filtered_without_persisting_turn() {
        let sup_store = Arc::new(SupervisorStore::open_in_memory().unwrap());
        let (sup, _) = Supervisor::start(sup_store, ResourceQuota::default()).unwrap();
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let conv = Arc::new(ConversationCoordinator::new(
            Arc::new(sup),
            mem.clone(),
            Arc::new(MockChat),
        ));
        let pipe = VoicePipeline::new(
            Arc::new(WhitespaceStt),
            Arc::new(FixtureTts {
                cancel_after_first: None,
            }),
            conv,
        );
        let (_tx, rx) = watch::channel(false);
        let err = pipe
            .process_voice_turn(&vec![0i16; 16_000], rx)
            .await
            .unwrap_err();
        assert!(matches!(err, VoiceError::EmptyTranscript));

        let hits = mem
            .search_semantic(
                "First clause complete",
                5,
                clara_memory::AccessClass::Internal,
                false,
                None,
            )
            .unwrap();
        assert!(hits.is_empty(), "blank transcript must not persist a turn");
    }

    struct RecordingPlayback {
        played_samples: Arc<std::sync::atomic::AtomicUsize>,
        played_clauses: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl AudioPlayback for RecordingPlayback {
        fn play_pcm<'a>(
            &'a self,
            audio: &'a SynthesizedAudio,
            cancel_rx: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
            Box::pin(async move {
                if *cancel_rx.borrow() {
                    return Err(VoiceError::Cancelled);
                }
                self.played_clauses
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                self.played_samples
                    .fetch_add(audio.pcm_s16.len(), std::sync::atomic::Ordering::SeqCst);
                Ok(())
            })
        }
    }

    #[tokio::test]
    async fn stream_tokens_to_tts_plays_pcm_via_playback() {
        let sup_store = Arc::new(SupervisorStore::open_in_memory().unwrap());
        let (sup, _) = Supervisor::start(sup_store, ResourceQuota::default()).unwrap();
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let conv = Arc::new(ConversationCoordinator::new(
            Arc::new(sup),
            mem,
            Arc::new(MockChat),
        ));
        let played_samples = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let played_clauses = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let playback = Arc::new(RecordingPlayback {
            played_samples: played_samples.clone(),
            played_clauses: played_clauses.clone(),
        });

        let pipe = VoicePipeline::new(
            Arc::new(FixtureStt),
            Arc::new(FixtureTts {
                cancel_after_first: None,
            }),
            conv,
        )
        .with_playback(playback);

        let (delta_tx, delta_rx) = mpsc::channel(8);
        delta_tx.send("First clause. ".to_string()).await.unwrap();
        delta_tx.send("Second clause.".to_string()).await.unwrap();
        drop(delta_tx);

        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let metrics = pipe
            .stream_tokens_to_tts(delta_rx, cancel_rx)
            .await
            .unwrap();

        assert_eq!(metrics.tts_clauses_spoken, 2);
        assert_eq!(played_clauses.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(
            played_samples.load(std::sync::atomic::Ordering::SeqCst),
            metrics.total_samples
        );
    }
}
