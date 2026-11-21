//! Optional local voice subsystem (`clara-voice`, Stage 13).

pub mod cadence;
pub mod error;
pub mod pipeline;

pub use cadence::ClauseChunker;
pub use error::{Result, VoiceError};
pub use pipeline::{
    SttEngine, SynthesizedAudio, TranscriptResult, TtsEngine, VoicePipeline, VoiceTurnMetrics,
};
