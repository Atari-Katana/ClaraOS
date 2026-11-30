//! Pure-Rust RIFF/WAVE PCM16 codec for local STT/TTS subprocesses.

use crate::error::{Result, VoiceError};

/// Encode mono or multi-channel signed 16-bit PCM samples into a WAV byte buffer.
#[must_use]
pub fn encode_pcm16_wav(pcm: &[i16], sample_rate_hz: u32, channels: u16) -> Vec<u8> {
    let ch = channels.max(1);
    let data_bytes = u32::try_from(pcm.len().saturating_mul(2)).unwrap_or(u32::MAX);
    let byte_rate = sample_rate_hz
        .saturating_mul(u32::from(ch))
        .saturating_mul(2);
    let block_align = ch.saturating_mul(2);
    let riff_size = 36_u32.saturating_add(data_bytes);

    let mut out = Vec::with_capacity(44 + pcm.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in pcm {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// Decode a RIFF/WAVE PCM16 byte buffer into `(sample_rate_hz, channels, samples)`.
pub fn decode_pcm16_wav(bytes: &[u8]) -> Result<(u32, u16, Vec<i16>)> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(VoiceError::Engine("invalid RIFF/WAVE header".to_string()));
    }

    let mut pos = 12_usize;
    let mut sample_rate_hz = None;
    let mut channels = None;
    let mut samples = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(chunk_len).min(bytes.len());
        let chunk = &bytes[pos..end];

        if chunk_id == b"fmt " && chunk.len() >= 16 {
            let fmt = u16::from_le_bytes([chunk[0], chunk[1]]);
            let ch = u16::from_le_bytes([chunk[2], chunk[3]]);
            let sr = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let bps = u16::from_le_bytes([chunk[14], chunk[15]]);
            if fmt != 1 || bps != 16 {
                return Err(VoiceError::Engine(format!(
                    "unsupported WAV format={fmt} bps={bps} (expected PCM16)"
                )));
            }
            channels = Some(ch);
            sample_rate_hz = Some(sr);
        } else if chunk_id == b"data" {
            let mut pcm = Vec::with_capacity(chunk.len() / 2);
            for pair in chunk.chunks_exact(2) {
                pcm.push(i16::from_le_bytes([pair[0], pair[1]]));
            }
            samples = Some(pcm);
        }

        // RIFF chunks are word-aligned (padded to even byte boundary)
        pos = end + (chunk_len & 1);
    }

    match (sample_rate_hz, channels, samples) {
        (Some(sr), Some(ch), Some(pcm)) => Ok((sr, ch, pcm)),
        _ => Err(VoiceError::Engine(
            "WAV missing required fmt or data chunk".to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_pcm16_wav() {
        let input = vec![0_i16, 1200, -1200, i16::MAX, i16::MIN];
        let encoded = encode_pcm16_wav(&input, 16_000, 1);
        let (sr, ch, decoded) = decode_pcm16_wav(&encoded).expect("decode wav");
        assert_eq!(sr, 16_000);
        assert_eq!(ch, 1);
        assert_eq!(decoded, input);
    }

    #[test]
    fn rejects_invalid_header() {
        assert!(decode_pcm16_wav(b"NOTWAV").is_err());
    }
}
