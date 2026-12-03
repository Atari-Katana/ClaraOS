//! Versioned lossless payload codec using `lz4_flex` frames with integrity
//! verification, strict allocation bounds, and a tagged raw fallback for
//! small or incompressible payloads.

use std::io::{Read, Write};
use std::time::Instant;

use lz4_flex::frame::{FrameDecoder, FrameEncoder, FrameInfo};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::temporal::RecordId;

/// 4-byte magic header identifying `ClaraOS` versioned context envelopes.
pub const ENVELOPE_MAGIC: [u8; 4] = *b"CLZ4";

/// Current binary envelope format version.
pub const ENVELOPE_VERSION: u16 = 1;

/// Fixed byte length of the serialized envelope header.
pub const ENVELOPE_HEADER_LEN: usize = 80;

/// Payloads smaller than this threshold use `CodecKind::Raw` to avoid frame overhead.
pub const RAW_THRESHOLD_BYTES: usize = 128;

/// Hard upper bound on compressed payload bytes accepted by the decoder (32 MiB).
pub const MAX_COMPRESSED_BYTES: usize = 32 * 1024 * 1024;

/// Hard upper bound on decompressed output bytes accepted by the decoder (32 MiB).
pub const MAX_DECOMPRESSED_BYTES: usize = 32 * 1024 * 1024;

/// Compression codec used inside a [`ContextEnvelope`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CodecKind {
    Raw = 0,
    Lz4Frame = 1,
}

impl CodecKind {
    fn from_byte(b: u8) -> Result<Self> {
        match b {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Lz4Frame),
            other => Err(CodecError::UnsupportedCodec(other)),
        }
    }
}

/// Serialization format of the logical payload inside a [`ContextEnvelope`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SerializationKind {
    Utf8 = 0,
    Json = 1,
    Binary = 2,
}

impl SerializationKind {
    fn from_byte(b: u8) -> Result<Self> {
        match b {
            0 => Ok(Self::Utf8),
            1 => Ok(Self::Json),
            2 => Ok(Self::Binary),
            other => Err(CodecError::UnsupportedSerialization(other)),
        }
    }
}

/// Metadata parsed from an encoded envelope header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvelopeHeader {
    pub version: u16,
    pub codec: CodecKind,
    pub serialization: SerializationKind,
    pub record_id: RecordId,
    pub seq: u64,
    pub uncompressed_len: u64,
    pub payload_len: u64,
    pub sha256: [u8; 32],
}

/// Per-operation timing and size measurements for codec telemetry and benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecMetrics {
    pub codec: CodecKind,
    pub uncompressed_bytes: usize,
    pub encoded_bytes: usize,
    pub duration_ns: u64,
}

/// Typed errors returned by the lossless context codec.
#[derive(Debug, Error)]
pub enum CodecError {
    #[error("truncated envelope: expected at least {expected} bytes, got {actual}")]
    TruncatedEnvelope { expected: usize, actual: usize },
    #[error("invalid envelope magic bytes")]
    InvalidMagic,
    #[error("unsupported envelope version: {0}")]
    UnsupportedVersion(u16),
    #[error("unsupported codec id: {0}")]
    UnsupportedCodec(u8),
    #[error("unsupported serialization id: {0}")]
    UnsupportedSerialization(u8),
    #[error("uncompressed length {0} exceeds maximum {MAX_DECOMPRESSED_BYTES} bytes")]
    UncompressedTooLarge(u64),
    #[error("compressed payload length {0} exceeds maximum {MAX_COMPRESSED_BYTES} bytes")]
    CompressedTooLarge(u64),
    #[error("payload length mismatch: header declared {declared} bytes, actual {actual} bytes")]
    PayloadLengthMismatch { declared: usize, actual: usize },
    #[error("record identity mismatch: expected {expected}, got {actual}")]
    RecordIdMismatch {
        expected: RecordId,
        actual: RecordId,
    },
    #[error("sequence number mismatch: expected {expected}, got {actual}")]
    SequenceMismatch { expected: u64, actual: u64 },
    #[error("lz4 frame decode error: {0}")]
    Lz4Frame(String),
    #[error("decompressed length mismatch: expected {expected} bytes, got {actual} bytes")]
    DecompressedLengthMismatch { expected: usize, actual: usize },
    #[error("payload SHA-256 integrity verification failed")]
    ChecksumMismatch,
    #[error("invalid UTF-8 in decoded payload: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),
    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Result alias for codec operations.
pub type Result<T> = std::result::Result<T, CodecError>;

/// Encode raw bytes into a versioned `CLZ4` envelope using `Lz4Frame` when beneficial
/// or `CodecKind::Raw` for small/incompressible payloads.
pub fn encode_bytes(
    bytes: &[u8],
    serialization: SerializationKind,
    record_id: RecordId,
    seq: u64,
) -> Result<(Vec<u8>, CodecMetrics)> {
    encode_bytes_with_policy(bytes, serialization, record_id, seq, false)
}

/// Encode raw bytes into a versioned `CLZ4` envelope, optionally forcing `CodecKind::Raw`
/// (used for baseline comparisons).
pub fn encode_bytes_with_policy(
    bytes: &[u8],
    serialization: SerializationKind,
    record_id: RecordId,
    seq: u64,
    force_raw: bool,
) -> Result<(Vec<u8>, CodecMetrics)> {
    let t0 = Instant::now();
    if bytes.len() > MAX_DECOMPRESSED_BYTES {
        return Err(CodecError::UncompressedTooLarge(bytes.len() as u64));
    }

    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let (codec, payload_bytes) = if force_raw || bytes.len() < RAW_THRESHOLD_BYTES {
        (CodecKind::Raw, bytes.to_vec())
    } else {
        let mut frame_info = FrameInfo::new();
        frame_info.content_checksum = true;
        let mut encoder =
            FrameEncoder::with_frame_info(frame_info, Vec::with_capacity(bytes.len()));
        encoder
            .write_all(bytes)
            .map_err(|e| CodecError::Lz4Frame(e.to_string()))?;
        let compressed = encoder
            .finish()
            .map_err(|e| CodecError::Lz4Frame(e.to_string()))?;
        if compressed.len() >= bytes.len() {
            (CodecKind::Raw, bytes.to_vec())
        } else {
            (CodecKind::Lz4Frame, compressed)
        }
    };

    if payload_bytes.len() > MAX_COMPRESSED_BYTES {
        return Err(CodecError::CompressedTooLarge(payload_bytes.len() as u64));
    }

    let mut out = Vec::with_capacity(ENVELOPE_HEADER_LEN + payload_bytes.len());
    out.extend_from_slice(&ENVELOPE_MAGIC);
    out.extend_from_slice(&ENVELOPE_VERSION.to_le_bytes());
    out.push(codec as u8);
    out.push(serialization as u8);
    out.extend_from_slice(record_id.0.as_bytes());
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&(payload_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&digest);
    debug_assert_eq!(out.len(), ENVELOPE_HEADER_LEN);
    out.extend_from_slice(&payload_bytes);

    let duration_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let metrics = CodecMetrics {
        codec,
        uncompressed_bytes: bytes.len(),
        encoded_bytes: out.len(),
        duration_ns,
    };
    Ok((out, metrics))
}

/// Parse and validate an envelope header without decompressing the body.
pub fn parse_header(encoded: &[u8]) -> Result<EnvelopeHeader> {
    if encoded.len() < ENVELOPE_HEADER_LEN {
        return Err(CodecError::TruncatedEnvelope {
            expected: ENVELOPE_HEADER_LEN,
            actual: encoded.len(),
        });
    }
    if encoded[0..4] != ENVELOPE_MAGIC {
        return Err(CodecError::InvalidMagic);
    }
    let version = u16::from_le_bytes([encoded[4], encoded[5]]);
    if version != ENVELOPE_VERSION {
        return Err(CodecError::UnsupportedVersion(version));
    }
    let codec = CodecKind::from_byte(encoded[6])?;
    let serialization = SerializationKind::from_byte(encoded[7])?;

    let mut uuid_bytes = [0u8; 16];
    uuid_bytes.copy_from_slice(&encoded[8..24]);
    let record_id = RecordId(uuid::Uuid::from_bytes(uuid_bytes));

    let uncompressed_len = u64::from_le_bytes(encoded[24..32].try_into().unwrap_or([0; 8]));
    let payload_len = u64::from_le_bytes(encoded[32..40].try_into().unwrap_or([0; 8]));
    let seq = u64::from_le_bytes(encoded[40..48].try_into().unwrap_or([0; 8]));

    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(&encoded[48..80]);

    if uncompressed_len > MAX_DECOMPRESSED_BYTES as u64 {
        return Err(CodecError::UncompressedTooLarge(uncompressed_len));
    }
    if payload_len > MAX_COMPRESSED_BYTES as u64 {
        return Err(CodecError::CompressedTooLarge(payload_len));
    }

    Ok(EnvelopeHeader {
        version,
        codec,
        serialization,
        record_id,
        seq,
        uncompressed_len,
        payload_len,
        sha256,
    })
}

/// Decode and integrity-verify an encoded envelope, optionally checking `expected_record_id`
/// and `expected_seq`.
pub fn decode_bytes(
    encoded: &[u8],
    expected_record_id: Option<RecordId>,
    expected_seq: Option<u64>,
) -> Result<(Vec<u8>, EnvelopeHeader, CodecMetrics)> {
    let t0 = Instant::now();
    let header = parse_header(encoded)?;

    if let Some(expected_id) = expected_record_id {
        if header.record_id != expected_id {
            return Err(CodecError::RecordIdMismatch {
                expected: expected_id,
                actual: header.record_id,
            });
        }
    }
    if let Some(exp_seq) = expected_seq {
        if header.seq != exp_seq {
            return Err(CodecError::SequenceMismatch {
                expected: exp_seq,
                actual: header.seq,
            });
        }
    }

    let declared_payload = usize::try_from(header.payload_len)
        .map_err(|_| CodecError::CompressedTooLarge(header.payload_len))?;
    let declared_uncompressed = usize::try_from(header.uncompressed_len)
        .map_err(|_| CodecError::UncompressedTooLarge(header.uncompressed_len))?;

    let body = &encoded[ENVELOPE_HEADER_LEN..];
    if body.len() != declared_payload {
        return Err(CodecError::PayloadLengthMismatch {
            declared: declared_payload,
            actual: body.len(),
        });
    }

    let out = match header.codec {
        CodecKind::Raw => {
            if body.len() != declared_uncompressed {
                return Err(CodecError::DecompressedLengthMismatch {
                    expected: declared_uncompressed,
                    actual: body.len(),
                });
            }
            body.to_vec()
        }
        CodecKind::Lz4Frame => {
            let mut decoder = FrameDecoder::new(body);
            let mut output_buf = Vec::with_capacity(declared_uncompressed);
            let mut chunk = [0u8; 8192];
            loop {
                let n = decoder
                    .read(&mut chunk)
                    .map_err(|e| CodecError::Lz4Frame(e.to_string()))?;
                if n == 0 {
                    break;
                }
                let new_len = output_buf.len().saturating_add(n);
                if new_len > declared_uncompressed || new_len > MAX_DECOMPRESSED_BYTES {
                    return Err(CodecError::DecompressedLengthMismatch {
                        expected: declared_uncompressed,
                        actual: new_len,
                    });
                }
                output_buf.extend_from_slice(&chunk[..n]);
            }
            if output_buf.len() != declared_uncompressed {
                return Err(CodecError::DecompressedLengthMismatch {
                    expected: declared_uncompressed,
                    actual: output_buf.len(),
                });
            }
            output_buf
        }
    };

    let actual_digest: [u8; 32] = Sha256::digest(&out).into();
    if actual_digest != header.sha256 {
        return Err(CodecError::ChecksumMismatch);
    }

    let duration_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let metrics = CodecMetrics {
        codec: header.codec,
        uncompressed_bytes: out.len(),
        encoded_bytes: encoded.len(),
        duration_ns,
    };
    Ok((out, header, metrics))
}

/// Encode UTF-8 text into a versioned `CLZ4` envelope.
pub fn encode_utf8(text: &str, record_id: RecordId, seq: u64) -> Result<(Vec<u8>, CodecMetrics)> {
    encode_bytes(text.as_bytes(), SerializationKind::Utf8, record_id, seq)
}

/// Decode UTF-8 text from a versioned `CLZ4` envelope.
pub fn decode_utf8(
    encoded: &[u8],
    expected_record_id: Option<RecordId>,
    expected_seq: Option<u64>,
) -> Result<(String, EnvelopeHeader, CodecMetrics)> {
    let (bytes, header, metrics) = decode_bytes(encoded, expected_record_id, expected_seq)?;
    let text = String::from_utf8(bytes)?;
    Ok((text, header, metrics))
}

/// Serialize `value` as JSON and encode it into a versioned `CLZ4` envelope.
pub fn encode_json<T: Serialize>(
    value: &T,
    record_id: RecordId,
    seq: u64,
) -> Result<(Vec<u8>, CodecMetrics)> {
    let json_bytes = serde_json::to_vec(value)?;
    encode_bytes(&json_bytes, SerializationKind::Json, record_id, seq)
}

/// Decode and deserialize JSON from a versioned `CLZ4` envelope.
pub fn decode_json<T: DeserializeOwned>(
    encoded: &[u8],
    expected_record_id: Option<RecordId>,
    expected_seq: Option<u64>,
) -> Result<(T, EnvelopeHeader, CodecMetrics)> {
    let (bytes, header, metrics) = decode_bytes(encoded, expected_record_id, expected_seq)?;
    let value = serde_json::from_slice(&bytes)?;
    Ok((value, header, metrics))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn roundtrip_empty_unicode_code_and_json() {
        let id = RecordId::new();
        let samples = [
            "",
            "hello",
            "ClaraOS 🚀 Unicode — ñ, ü, 日本語, Ελληνικά\n\t\"quotes\" and\\slashes",
            &"fn main() { println!(\"repeated rust code block\"); }\n".repeat(30),
        ];

        for (idx, sample) in samples.iter().enumerate() {
            let seq = u64::try_from(idx).unwrap_or(0);
            let (enc, enc_m) = encode_utf8(sample, id, seq).unwrap();
            let (dec, hdr, _) = decode_utf8(&enc, Some(id), Some(seq)).unwrap();
            assert_eq!(dec, *sample);
            assert_eq!(hdr.version, ENVELOPE_VERSION);
            assert_eq!(hdr.serialization, SerializationKind::Utf8);
            if sample.len() < RAW_THRESHOLD_BYTES {
                assert_eq!(enc_m.codec, CodecKind::Raw);
            } else {
                assert_eq!(enc_m.codec, CodecKind::Lz4Frame);
                assert!(enc_m.encoded_bytes < enc_m.uncompressed_bytes + ENVELOPE_HEADER_LEN);
            }
        }

        let payload = serde_json::json!({
            "tool": "read_file",
            "args": {"path": "/tmp/a.rs"},
            "evidence": ["line 1", "line 2"],
            "ok": true
        });
        let (enc_j, _) = encode_json(&payload, id, 99).unwrap();
        let (dec_j, hdr_j, _) =
            decode_json::<serde_json::Value>(&enc_j, Some(id), Some(99)).unwrap();
        assert_eq!(dec_j, payload);
        assert_eq!(hdr_j.serialization, SerializationKind::Json);
    }

    #[test]
    fn rejects_malformed_truncated_oversized_and_tampered() {
        let id = RecordId::new();
        let text = "compressible context payload ".repeat(40);
        let (enc, _) = encode_utf8(&text, id, 7).unwrap();

        // Truncated header
        assert!(matches!(
            decode_utf8(&enc[..10], None, None),
            Err(CodecError::TruncatedEnvelope { .. })
        ));

        // Bad magic
        let mut bad_magic = enc.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            decode_utf8(&bad_magic, None, None),
            Err(CodecError::InvalidMagic)
        ));

        // Unsupported version
        let mut bad_ver = enc.clone();
        bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert!(matches!(
            decode_utf8(&bad_ver, None, None),
            Err(CodecError::UnsupportedVersion(99))
        ));

        // Unsupported codec
        let mut bad_codec = enc.clone();
        bad_codec[6] = 42;
        assert!(matches!(
            decode_utf8(&bad_codec, None, None),
            Err(CodecError::UnsupportedCodec(42))
        ));

        // Oversized declared uncompressed length (rejected BEFORE allocation)
        let mut oversized = enc.clone();
        oversized[24..32].copy_from_slice(&(u64::MAX / 2).to_le_bytes());
        assert!(matches!(
            decode_utf8(&oversized, None, None),
            Err(CodecError::UncompressedTooLarge(_))
        ));

        // Truncated LZ4 frame body
        let mut truncated_body = enc[..enc.len() - 4].to_vec();
        let new_len = (truncated_body.len() - ENVELOPE_HEADER_LEN) as u64;
        truncated_body[32..40].copy_from_slice(&new_len.to_le_bytes());
        assert!(decode_utf8(&truncated_body, None, None).is_err());

        // Tampered SHA-256 checksum
        let mut bad_sha = enc.clone();
        bad_sha[48] ^= 0xFF;
        assert!(matches!(
            decode_utf8(&bad_sha, None, None),
            Err(CodecError::ChecksumMismatch)
        ));

        // Record ID / sequence mismatch
        assert!(matches!(
            decode_utf8(&enc, Some(RecordId::new()), Some(7)),
            Err(CodecError::RecordIdMismatch { .. })
        ));
        assert!(matches!(
            decode_utf8(&enc, Some(id), Some(8)),
            Err(CodecError::SequenceMismatch { .. })
        ));
    }

    proptest! {
        #[test]
        fn prop_roundtrip_arbitrary_bytes(data in proptest::collection::vec(any::<u8>(), 0..8192), seq in any::<u64>()) {
            let id = RecordId::new();
            let (enc, _) = encode_bytes(&data, SerializationKind::Binary, id, seq).unwrap();
            let (dec, hdr, _) = decode_bytes(&enc, Some(id), Some(seq)).unwrap();
            prop_assert_eq!(dec, data);
            prop_assert_eq!(hdr.seq, seq);
            prop_assert_eq!(hdr.record_id, id);
        }
    }
}
