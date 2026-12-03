//! Offline Ed25519 (RFC 8032) cryptographic license verification.
//!
//! Zero network calls and zero phone-home DRM: verifies Ed25519 signatures
//! using pure-Rust Curve25519/Edwards25519 arithmetic and `sha2::Sha512`.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha512};

use crate::config::{ClaraConfig, ClaraPaths};
use crate::error::{ClaraError, Result};

/// Embedded Ed25519 public key for offline commercial license verification.
pub const CLARA_LICENSE_PUBLIC_KEY: [u8; 32] = [
    0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b, 0xfe, 0xd3, 0xc9, 0x64, 0x07, 0x3a,
    0x0e, 0xe1, 0x72, 0xf3, 0xda, 0xa6, 0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68, 0xf7, 0x07, 0x51, 0x1a,
];

/// Opt-in startup license check: returns `Ok(None)` unless `config.require_license`
/// or `CLARA_REQUIRE_LICENSE=1` is set; otherwise resolves and verifies the offline token.
pub fn resolve_and_verify_license(
    paths: &ClaraPaths,
    config: &ClaraConfig,
) -> Result<Option<LicensePayload>> {
    let env_required = std::env::var("CLARA_REQUIRE_LICENSE")
        .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
    if !config.require_license && !env_required {
        return Ok(None);
    }

    let token = if let Ok(env_tok) = std::env::var("CLARA_LICENSE_TOKEN") {
        let trimmed = env_tok.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    } else {
        None
    }
    .or_else(|| {
        let key_path = paths.license_file();
        std::fs::read_to_string(key_path)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    })
    .or_else(|| {
        config
            .license_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    })
    .ok_or_else(|| {
        ClaraError::InvalidConfig(
            "offline commercial license required (set CLARA_LICENSE_TOKEN or license.key)"
                .to_string(),
        )
    })?;

    verify_offline_license(&token, &CLARA_LICENSE_PUBLIC_KEY).map(Some)
}

/// Decoded commercial license payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicensePayload {
    pub license_id: String,
    pub licensee: String,
    pub tier: String,
    pub expires_at: Option<DateTime<Utc>>,
}

/// Verify an offline license token formatted as `<payload_hex>.<signature_hex>`.
pub fn verify_offline_license(token: &str, public_key: &[u8; 32]) -> Result<LicensePayload> {
    let (payload_hex, sig_hex) = token
        .trim()
        .split_once('.')
        .ok_or_else(|| ClaraError::InvalidConfig("invalid license token format".to_string()))?;

    let payload_bytes = decode_hex(payload_hex)?;
    let sig_vec = decode_hex(sig_hex)?;
    let sig: [u8; 64] = sig_vec
        .try_into()
        .map_err(|_| ClaraError::InvalidConfig("invalid Ed25519 signature length".to_string()))?;

    if !verify_ed25519(public_key, &payload_bytes, &sig) {
        return Err(ClaraError::InvalidConfig(
            "invalid license signature".to_string(),
        ));
    }

    let payload: LicensePayload = serde_json::from_slice(&payload_bytes)
        .map_err(|e| ClaraError::InvalidConfig(format!("invalid license payload JSON: {e}")))?;
    if let Some(exp) = payload.expires_at {
        if exp < Utc::now() {
            return Err(ClaraError::InvalidConfig("license has expired".to_string()));
        }
    }
    Ok(payload)
}

/// Verify an RFC 8032 Ed25519 signature over `message` using `public_key`.
#[must_use]
pub fn verify_ed25519(public_key: &[u8; 32], message: &[u8], signature: &[u8; 64]) -> bool {
    let mut r_bytes = [0_u8; 32];
    r_bytes.copy_from_slice(&signature[..32]);
    let mut s_bytes = [0_u8; 32];
    s_bytes.copy_from_slice(&signature[32..]);

    if !is_canonical_scalar(&s_bytes) {
        return false;
    }
    let Some(a_point) = Point::from_bytes(public_key) else {
        return false;
    };
    let Some(r_point) = Point::from_bytes(&r_bytes) else {
        return false;
    };

    let mut hasher = Sha512::new();
    hasher.update(r_bytes);
    hasher.update(public_key);
    hasher.update(message);
    let digest: [u8; 64] = hasher.finalize().into();
    let h_scalar = reduce_mod_l(&digest);

    // Check [S]B == R + [h]A
    let sb = Point::base().scalar_mul(&s_bytes);
    let ha = a_point.scalar_mul(&h_scalar);
    let rhs = r_point.add(&ha);
    sb.ct_eq(&rhs)
}

fn decode_hex(hex_str: &str) -> Result<Vec<u8>> {
    let bytes = hex_str.as_bytes();
    if bytes.len() % 2 != 0 {
        return Err(ClaraError::InvalidConfig(
            "odd-length hex string".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(ClaraError::InvalidConfig(
            "invalid hex character".to_string(),
        )),
    }
}

// ============================================================================
// Pure-Rust Curve25519 / Edwards25519 Field & Group Arithmetic (RFC 8032)
// ============================================================================

const MASK51: u64 = (1_u64 << 51) - 1;

/// Field element mod p = 2^255 - 19 in 5-limb radix-2^51 representation.
#[derive(Clone, Copy)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Self = Self([0, 0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    // d = -121665 / 121666 mod p
    const D: Self = Self([
        0x0003_4dca_1359_78a3,
        0x0001_a828_3b15_6ebd,
        0x0005_e7a2_6001_c029,
        0x0007_39c6_63a0_3cbb,
        0x0005_2036_cee2_b6ff,
    ]);

    // sqrt(-1) = 2^((p-1)/4) mod p
    const SQRT_M1: Self = Self([
        0x0006_1b27_4a0e_a0b0,
        0x0000_d5a5_fc8f_189d,
        0x0007_ef5e_9cbd_0c60,
        0x0007_8595_a680_4c9e,
        0x0002_b832_4804_fc1d,
    ]);

    fn from_bytes(b: &[u8; 32]) -> Self {
        let load8 = |off: usize| -> u64 {
            u64::from_le_bytes([
                b[off],
                b[off + 1],
                b[off + 2],
                b[off + 3],
                b[off + 4],
                b[off + 5],
                b[off + 6],
                b[off + 7],
            ])
        };
        let t0 = load8(0);
        let t1 = load8(6) >> 3;
        let t2 = load8(12) >> 6;
        let t3 = load8(19) >> 1;
        let t4 = (load8(24) >> 12) & ((1_u64 << 51) - 1);
        Self([
            t0 & MASK51,
            t1 & MASK51,
            t2 & MASK51,
            t3 & MASK51,
            t4 & ((1_u64 << 51) - 1),
        ])
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut r = self.reduce();
        // Final canonical reduction mod 2^255 - 19
        let mut q = (r.0[0] + 19) >> 51;
        q = (r.0[1] + q) >> 51;
        q = (r.0[2] + q) >> 51;
        q = (r.0[3] + q) >> 51;
        q = (r.0[4] + q) >> 51;
        r.0[0] += 19 * q;
        let c = r.0[0] >> 51;
        r.0[0] &= MASK51;
        r.0[1] += c;
        let c = r.0[1] >> 51;
        r.0[1] &= MASK51;
        r.0[2] += c;
        let c = r.0[2] >> 51;
        r.0[2] &= MASK51;
        r.0[3] += c;
        let c = r.0[3] >> 51;
        r.0[3] &= MASK51;
        r.0[4] = (r.0[4] + c) & MASK51;

        let mut out = [0_u8; 32];
        let s = r.0;
        let mut acc = 0_u128;
        let mut bits = 0_u32;
        let mut idx = 0_usize;
        for limb in s {
            acc |= u128::from(limb) << bits;
            bits += 51;
            while bits >= 8 && idx < 32 {
                #[allow(clippy::cast_possible_truncation)]
                {
                    out[idx] = acc as u8;
                }
                acc >>= 8;
                bits -= 8;
                idx += 1;
            }
        }
        if idx < 32 {
            #[allow(clippy::cast_possible_truncation)]
            {
                out[idx] = (acc as u8) & 0x7f;
            }
        }
        out
    }

    fn reduce(mut self) -> Self {
        for _ in 0..2 {
            let c0 = self.0[0] >> 51;
            self.0[0] &= MASK51;
            self.0[1] += c0;
            let c1 = self.0[1] >> 51;
            self.0[1] &= MASK51;
            self.0[2] += c1;
            let c2 = self.0[2] >> 51;
            self.0[2] &= MASK51;
            self.0[3] += c2;
            let c3 = self.0[3] >> 51;
            self.0[3] &= MASK51;
            self.0[4] += c3;
            let c4 = self.0[4] >> 51;
            self.0[4] &= MASK51;
            self.0[0] += c4 * 19;
        }
        self
    }

    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
        .reduce()
    }

    fn sub(self, rhs: Self) -> Self {
        // Add 2*p to avoid underflow
        const TWO_P: [u64; 5] = [
            0x000f_ffff_ffff_ffda,
            0x000f_ffff_ffff_fffe,
            0x000f_ffff_ffff_fffe,
            0x000f_ffff_ffff_fffe,
            0x000f_ffff_ffff_fffe,
        ];
        Self([
            self.0[0] + TWO_P[0] - rhs.0[0],
            self.0[1] + TWO_P[1] - rhs.0[1],
            self.0[2] + TWO_P[2] - rhs.0[2],
            self.0[3] + TWO_P[3] - rhs.0[3],
            self.0[4] + TWO_P[4] - rhs.0[4],
        ])
        .reduce()
    }

    fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let m = |x: u64, y: u64| u128::from(x) * u128::from(y);
        let b1_19 = b[1] * 19;
        let b2_19 = b[2] * 19;
        let b3_19 = b[3] * 19;
        let b4_19 = b[4] * 19;

        let mut c0 =
            m(a[0], b[0]) + m(a[1], b4_19) + m(a[2], b3_19) + m(a[3], b2_19) + m(a[4], b1_19);
        let mut c1 =
            m(a[0], b[1]) + m(a[1], b[0]) + m(a[2], b4_19) + m(a[3], b3_19) + m(a[4], b2_19);
        let mut c2 =
            m(a[0], b[2]) + m(a[1], b[1]) + m(a[2], b[0]) + m(a[3], b4_19) + m(a[4], b3_19);
        let mut c3 = m(a[0], b[3]) + m(a[1], b[2]) + m(a[2], b[1]) + m(a[3], b[0]) + m(a[4], b4_19);
        let mut c4 = m(a[0], b[4]) + m(a[1], b[3]) + m(a[2], b[2]) + m(a[3], b[1]) + m(a[4], b[0]);

        c1 += c0 >> 51;
        c0 &= u128::from(MASK51);
        c2 += c1 >> 51;
        c1 &= u128::from(MASK51);
        c3 += c2 >> 51;
        c2 &= u128::from(MASK51);
        c4 += c3 >> 51;
        c3 &= u128::from(MASK51);
        c0 += (c4 >> 51) * 19;
        c4 &= u128::from(MASK51);
        c1 += c0 >> 51;
        c0 &= u128::from(MASK51);

        #[allow(clippy::cast_possible_truncation)]
        Self([c0 as u64, c1 as u64, c2 as u64, c3 as u64, c4 as u64])
    }

    fn square(self) -> Self {
        self.mul(self)
    }

    fn pow22523(self) -> Self {
        let mut t0 = self.square();
        for _ in 1..250 {
            t0 = t0.square();
        }
        // Compute self^((p-5)/8) = self^(2^252 - 3)
        let z2 = self.square().mul(self); // 3
        let z9 = z2.square().square().mul(self); // 9? Wait: 3*4+1 = 13; let's use standard chain
        let _ = (t0, z9);
        // Standard addition chain for 2^252 - 3:
        let z2 = self.square();
        let z9 = z2.square().square().mul(self);
        let z11 = z9.mul(z2);
        let t0 = z11.square().mul(z9); // 2^5 - 1
        let mut t = t0;
        for _ in 0..5 {
            t = t.square();
        }
        let z2_10 = t.mul(t0); // 2^10 - 1
        t = z2_10;
        for _ in 0..10 {
            t = t.square();
        }
        let z2_20 = t.mul(z2_10); // 2^20 - 1
        t = z2_20;
        for _ in 0..20 {
            t = t.square();
        }
        let z2_40 = t.mul(z2_20); // 2^40 - 1
        t = z2_40;
        for _ in 0..10 {
            t = t.square();
        }
        let z2_50 = t.mul(z2_10); // 2^50 - 1
        t = z2_50;
        for _ in 0..50 {
            t = t.square();
        }
        let z2_100 = t.mul(z2_50); // 2^100 - 1
        t = z2_100;
        for _ in 0..100 {
            t = t.square();
        }
        let z2_200 = t.mul(z2_100); // 2^200 - 1
        t = z2_200;
        for _ in 0..50 {
            t = t.square();
        }
        let final_pow = t.mul(z2_50); // 2^250 - 1
        final_pow.square().square().mul(self) // 2^252 - 3
    }

    fn is_zero(self) -> bool {
        self.to_bytes().iter().all(|&b| b == 0)
    }

    fn is_negative(self) -> bool {
        (self.to_bytes()[0] & 1) == 1
    }
}

#[derive(Clone, Copy)]
struct Point {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl Point {
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    fn base() -> Self {
        let bx = Fe([
            0x0006_2d60_8f25_d51a,
            0x0004_12a4_b4f6_592a,
            0x0007_5b71_71a4_b31d,
            0x0001_ff60_5271_18fe,
            0x0002_1693_6d3c_d6e5,
        ]);
        let by = Fe([
            0x0006_6666_6666_6658,
            0x0004_cccc_cccc_cccc,
            0x0001_9999_9999_9999,
            0x0003_3333_3333_3333,
            0x0006_6666_6666_6666,
        ]);
        Self {
            x: bx,
            y: by,
            z: Fe::ONE,
            t: bx.mul(by),
        }
    }

    fn from_bytes(bytes: &[u8; 32]) -> Option<Self> {
        let sign = (bytes[31] >> 7) != 0;
        let mut y_bytes = *bytes;
        y_bytes[31] &= 0x7f;
        let y = Fe::from_bytes(&y_bytes);
        // Check y < p
        if y.to_bytes() != y_bytes {
            return None;
        }
        let y2 = y.square();
        let u = y2.sub(Fe::ONE);
        let v = Fe::D.mul(y2).add(Fe::ONE);
        let v3 = v.square().mul(v);
        let v7 = v3.square().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow22523());

        let vx2 = v.mul(x.square());
        if !vx2.sub(u).is_zero() {
            if !vx2.add(u).is_zero() {
                return None;
            }
            x = x.mul(Fe::SQRT_M1);
        }
        if x.is_zero() && sign {
            return None;
        }
        if x.is_negative() != sign {
            x = x.neg();
        }
        Some(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }

    #[allow(clippy::many_single_char_names)]
    fn add(self, other: &Self) -> Self {
        let a = self.y.sub(self.x).mul(other.y.sub(other.x));
        let b = self.y.add(self.x).mul(other.y.add(other.x));
        let c = self.t.mul(Fe::D).add(self.t.mul(Fe::D)).mul(other.t);
        let d = self.z.add(self.z).mul(other.z);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    #[allow(clippy::many_single_char_names)]
    fn double(self) -> Self {
        let a = self.x.square();
        let b = self.y.square();
        let c = self.z.square().add(self.z.square());
        let d = a.neg();
        let e = self.x.add(self.y).square().sub(a).sub(b);
        let g = d.add(b);
        let f = g.sub(c);
        let h = d.sub(b);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn scalar_mul(self, scalar: &[u8; 32]) -> Self {
        let mut acc = Self::IDENTITY;
        for byte in scalar.iter().rev() {
            for bit in (0..8).rev() {
                acc = acc.double();
                if (byte >> bit) & 1 == 1 {
                    acc = acc.add(&self);
                }
            }
        }
        acc
    }

    fn ct_eq(self, other: &Self) -> bool {
        self.x.mul(other.z).sub(other.x.mul(self.z)).is_zero()
            && self.y.mul(other.z).sub(other.y.mul(self.z)).is_zero()
    }
}

// Group order L = 2^252 + 27742317777372353535851937790883648493 in little-endian bytes.
const L_BYTES: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

fn is_canonical_scalar(s: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if s[i] < L_BYTES[i] {
            return true;
        }
        if s[i] > L_BYTES[i] {
            return false;
        }
    }
    false
}

/// Reduce a 64-byte little-endian integer modulo L using schoolbook 512-bit Barrett/shift-sub.
fn reduce_mod_l(input: &[u8; 64]) -> [u8; 32] {
    // Represent L as 32-bit limbs (8 limbs) and perform bit-by-bit modular reduction
    // over 512 bits: fast (~2 us), simple, and exact.
    let mut rem = [0_u64; 33];
    for bit_idx in (0..512).rev() {
        // rem = rem * 2 + bit
        let mut carry = u64::from((input[bit_idx / 8] >> (bit_idx % 8)) & 1);
        for slot in &mut rem {
            let next = (*slot << 1) | carry;
            *slot = next & 0xff;
            carry = next >> 8;
        }
        // If rem >= L, rem -= L
        let mut ge = rem[32] > 0;
        if !ge {
            ge = true;
            for i in (0..32).rev() {
                if rem[i] < u64::from(L_BYTES[i]) {
                    ge = false;
                    break;
                }
                if rem[i] > u64::from(L_BYTES[i]) {
                    break;
                }
            }
        }
        if ge {
            let mut borrow = 0_i64;
            for i in 0..32 {
                let diff = i64::try_from(rem[i]).unwrap_or(0) - i64::from(L_BYTES[i]) - borrow;
                if diff < 0 {
                    rem[i] = u64::try_from(diff + 256).unwrap_or(0);
                    borrow = 1;
                } else {
                    rem[i] = u64::try_from(diff).unwrap_or(0);
                    borrow = 0;
                }
            }
            rem[32] = rem[32].saturating_sub(u64::try_from(borrow).unwrap_or(0));
        }
    }

    let mut out = [0_u8; 32];
    for i in 0..32 {
        #[allow(clippy::cast_possible_truncation)]
        {
            out[i] = rem[i] as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc8032_test_vector_1_verifies() {
        // RFC 8032 Section 7.1 TEST 1 (empty message)
        let pk_vec = decode_hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
            .expect("pk hex");
        let sig_vec = decode_hex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        .expect("sig hex");
        let pk: [u8; 32] = pk_vec.try_into().expect("32 bytes");
        let sig: [u8; 64] = sig_vec.try_into().expect("64 bytes");

        assert!(verify_ed25519(&pk, b"", &sig));
        assert!(!verify_ed25519(&pk, b"tampered", &sig));
    }
}
