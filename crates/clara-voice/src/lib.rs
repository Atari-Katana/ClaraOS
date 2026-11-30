//! Optional local voice subsystem (`clara-voice`, Stage 13).

pub mod audio;
pub mod cadence;
pub mod error;
pub mod pipeline;
pub mod stt;
pub mod tts;
pub mod wav;

pub use audio::{AudioCapture, AudioPlayback, SubprocessAudioBackend};
pub use cadence::ClauseChunker;
pub use error::{Result, VoiceError};
pub use pipeline::{
    SttEngine, SynthesizedAudio, TranscriptResult, TtsEngine, TtsStreamSink, VoicePipeline,
    VoiceTurnMetrics,
};
pub use stt::WhisperCliSttEngine;
pub use tts::{build_tts_engine, EspeakNgTtsEngine, PiperTtsEngine};
pub use wav::{decode_pcm16_wav, encode_pcm16_wav};
