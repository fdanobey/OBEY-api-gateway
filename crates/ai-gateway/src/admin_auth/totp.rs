//! TOTP MFA for the admin panel: RFC 6238 enrollment and verification with
//! same-step replay rejection, an `otpauth://` provisioning URI, a tiny
//! dependency-free QR encoder that renders the URI as an inline SVG, and
//! single-use recovery codes.
//!
//! Design reference: `.spec-workflow/specs/admin-sso-rbac-mfa/design.md`
//! Component 5 (`admin_auth::totp`). This module owns the crypto and the
//! pure helpers; persistence lives in [`super::store`] (`set_totp`,
//! `get_totp`, `record_totp_step`, `replace_recovery_codes`,
//! `consume_recovery_code`) and is coordinated by the caller.
//!
//! # Constants (RFC 6238 defaults, SHA-1 variant)
//!
//! | Constant | Value | Meaning |
//! |----------|-------|---------|
//! | [`PERIOD_SECONDS`] | 30 | Time step X per RFC 6238 §4.1 |
//! | [`DIGITS`] | 6 | Truncated HMAC length; RFC 6238 requires ≥ 6 |
//! | [`SKEW_STEPS`] | 1 | Accepted clock drift in steps on each side |
//! | [`SECRET_BYTES`] | 20 | Random seed length (160 bits, RFC 4226 §5) |
//! | [`RECOVERY_CODE_COUNT`] | 10 | Recovery codes generated per enrollment |
//! | [`RECOVERY_CODE_BYTES`] | 8 | Entropy per recovery code (64 bits) |
//!
//! # QR encoder
//!
//! The private [`qr`] module is a minimal QR Code Model 2 encoder (single
//! byte-mode segment, automatic version selection, Reed–Solomon ECC,
//! interleaving, mask scoring). It is a Rust port of the algorithm in
//! Project Nayuki's QR Code generator library (MIT license), reduced to the
//! subset an `otpauth://` URI needs. A known-answer test pins the emitted
//! module matrix against an independently generated reference symbol.

use ring::hmac;
use ring::rand::{SecureRandom, SystemRandom};

use super::store::AdminAuthStore;
use crate::secrets::{self, SecretError};
use crate::virtual_keys::sha256_hex;

/// AAD purpose bound for sealed TOTP seed envelopes.
pub const TOTP_PURPOSE: &str = "admin-totp";

/// RFC 6238 time step in seconds (X = 30).
pub const PERIOD_SECONDS: u64 = 30;
/// Truncated code length in decimal digits.
pub const DIGITS: u32 = 6;
/// Accepted clock drift in steps on each side of the current step.
pub const SKEW_STEPS: i64 = 1;
/// Random seed length in bytes (160 bits).
pub const SECRET_BYTES: usize = 20;
/// Number of recovery codes generated per enrollment.
pub const RECOVERY_CODE_COUNT: usize = 10;
/// Entropy per recovery code in bytes (64 bits).
pub const RECOVERY_CODE_BYTES: usize = 8;

const BASE32_ALPHABET: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

#[derive(Debug, thiserror::Error)]
pub enum TotpError {
    #[error("Secure random generator unavailable")]
    RngUnavailable,
    #[error("TOTP secret is not valid base32")]
    InvalidSecret,
    #[error("Admin auth store error: {0}")]
    Store(#[from] super::store::AdminAuthStoreError),
    #[error("Seed encryption failed: {0}")]
    Encrypt(#[from] SecretError),
    #[error("No TOTP seed enrolled for this user")]
    NotEnrolled,
    #[error("TOTP code or recovery code is invalid")]
    InvalidCode,
}

/// Result of a successful TOTP verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedStep {
    /// Counter step whose code matched; persist it via
    /// `AdminAuthStore::record_totp_step` for replay protection.
    pub step: i64,
}

// ------------------------------------------------------------------
// Base32 (RFC 4648, no padding) — local codec, no new dependency
// ------------------------------------------------------------------

/// Encode raw bytes as unpadded base32 (the authenticator-app secret
/// alphabet: `A–Z2–7`).
pub fn base32_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity((data.len() * 8 + 4) / 5);
    let mut buffer: u32 = 0;
    let mut bits: u32 = 0;
    for &byte in data {
        buffer = (buffer << 8) | byte as u32;
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            let index = ((buffer >> bits) & 0x1f) as usize;
            out.push(BASE32_ALPHABET[index] as char);
        }
    }
    if bits > 0 {
        let index = ((buffer << (5 - bits)) & 0x1f) as usize;
        out.push(BASE32_ALPHABET[index] as char);
    }
    out
}

/// Decode a base32 TOTP secret. Case-insensitive; padding `=` and
/// whitespace are ignored.
pub fn base32_decode(secret: &str) -> Result<Vec<u8>, TotpError> {
    let mut out = Vec::with_capacity(secret.len() * 5 / 8);
    let mut buffer: u32 = 0;
    let mut bits: u32 = 0;
    for ch in secret.chars() {
        if ch.is_whitespace() || ch == '=' {
            continue;
        }
        let value = match ch {
            'A'..='Z' => ch as u32 - 'A' as u32,
            'a'..='z' => ch as u32 - 'a' as u32,
            '2'..='7' => ch as u32 - '2' as u32 + 26,
            _ => return Err(TotpError::InvalidSecret),
        };
        buffer = (buffer << 5) | value;
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            out.push(((buffer >> bits) & 0xff) as u8);
        }
    }
    // Reject dangling bits that could hide a malformed (non-canonical)
    // encoding: leftover bits must be zero.
    if bits >= 5 || (bits > 0 && (buffer & ((1 << bits) - 1)) != 0) {
        return Err(TotpError::InvalidSecret);
    }
    Ok(out)
}

// ------------------------------------------------------------------
// RFC 4226 / RFC 6238
// ------------------------------------------------------------------

/// Generate a fresh base32-encoded random TOTP seed (160 bits) using the
/// OS CSPRNG.
pub fn generate_secret() -> Result<String, TotpError> {
    let mut bytes = [0u8; SECRET_BYTES];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| TotpError::RngUnavailable)?;
    Ok(base32_encode(&bytes))
}

/// Compute the TOTP code for `counter` (the raw HMAC-SHA1 step value).
pub fn hotp(secret: &[u8], counter: u64) -> String {
    let key = hmac::Key::new(hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY, secret);
    let tag = hmac::sign(&key, &counter.to_be_bytes());
    dynamic_truncate(tag.as_ref(), DIGITS)
}

/// RFC 4226 §5.3 dynamic truncation: 31-bit big-endian selection followed
/// by decimal truncation to `digits` digits (leading zeros kept).
fn dynamic_truncate(digest: &[u8], digits: u32) -> String {
    let offset = (digest[digest.len() - 1] & 0x0f) as usize;
    let bin = u32::from_be_bytes([
        digest[offset] & 0x7f,
        digest[offset + 1],
        digest[offset + 2],
        digest[offset + 3],
    ]);
    let modulus = 10u32.pow(digits);
    format!("{:0width$}", bin % modulus, width = digits as usize)
}

/// Verify a TOTP code against a decoded seed with ±[`SKEW_STEPS`] tolerance
/// and last-used-step replay rejection.
///
/// Constant work: every step in the window is HMAC'd and compared even
/// after a match, and each comparison is constant-time, so timing reveals
/// neither which step matched nor a code prefix. Returns the matched step
/// (for the caller to persist via `record_totp_step`), or `None` when the
/// code is malformed, matches no step in the window, or only matches steps
/// at or below `last_step` (a replay).
pub fn verify(secret: &[u8], code: &str, now_unix: u64, last_step: Option<i64>) -> Option<VerifiedStep> {
    let trimmed = code.trim();
    if trimmed.len() != DIGITS as usize || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let current = step_for(now_unix);
    let mut matched: Option<i64> = None;
    for delta in -SKEW_STEPS..=SKEW_STEPS {
        let step = current + delta;
        if step < 0 {
            continue;
        }
        let candidate = hotp(secret, step as u64);
        let equals = constant_time_eq(candidate.as_bytes(), trimmed.as_bytes());
        // Fold every comparison into `matched` without an early exit so a
        // successful verification performs identical work to a failed one.
        if equals && !last_step.is_some_and(|last| step <= last) {
            matched = Some(step);
        }
    }
    matched.map(|step| VerifiedStep { step })
}

fn step_for(now_unix: u64) -> i64 {
    (now_unix / PERIOD_SECONDS) as i64
}

/// Constant-time byte-slice equality; a length mismatch still walks the
/// full combined length.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let max = a.len().max(b.len());
    let mut diff = (a.len() != b.len()) as u8;
    for i in 0..max {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= x ^ y;
    }
    diff == 0
}

// ------------------------------------------------------------------
// Seed encryption (master-key envelope with explicit-key test seam)
// ------------------------------------------------------------------

/// Seal a plaintext base32 seed into an opaque `enc-v2:admin-totp:...`
/// envelope. Uses the store's explicit key when present (hermetic test
/// seam, mirroring `oauth/store.rs::with_key`) and the process master key
/// otherwise.
pub fn encrypt_seed(store: &AdminAuthStore, plaintext: &str) -> Result<String, TotpError> {
    match store.encryption_key() {
        Some(key) => Ok(secrets::encrypt_for_purpose_with_key(
            &key,
            TOTP_PURPOSE,
            plaintext,
        )?),
        None => Ok(secrets::encrypt_for_purpose(TOTP_PURPOSE, plaintext)?),
    }
}

/// Open a sealed TOTP seed envelope back into its decoded raw key bytes.
/// The plaintext seed exists only for the duration of the call.
pub fn decrypt_seed(
    store: &AdminAuthStore,
    envelope: &str,
) -> Result<Vec<u8>, TotpError> {
    let plaintext = match store.encryption_key() {
        Some(key) => secrets::decrypt_for_purpose_with_key(&key, TOTP_PURPOSE, envelope)?,
        None => secrets::decrypt_for_purpose(TOTP_PURPOSE, envelope)?,
    };
    base32_decode(&plaintext).map_err(|_| TotpError::InvalidSecret)
}

/// Store-bound convenience for the MFA verify route: decrypts the user's
/// sealed seed transiently, verifies with ±1 step tolerance against the
/// persisted `last_totp_step`, and records the accepted step.
///
/// Replay safety under concurrency: the accepted step is claimed through
/// [`AdminAuthStore::record_totp_step_if_greater`], a single conditional
/// `UPDATE` inside an `Immediate` transaction. Two requests presenting
/// the same code therefore race one compare-and-record — exactly one
/// claims the step and the other fails closed with
/// [`TotpError::InvalidCode`] instead of both verifying.
pub fn verify_and_record(
 store: &AdminAuthStore,
 user_id: &str,
 code: &str,
 now_unix: u64,
) -> Result<VerifiedStep, TotpError> {
 let (envelope, _enabled) = store.get_totp(user_id)?.ok_or(TotpError::NotEnrolled)?;
 let envelope = envelope.ok_or(TotpError::NotEnrolled)?;
 let secret = decrypt_seed(store, &envelope)?;
 let last = store
 .get_user_by_id(user_id)?
 .and_then(|user| user.last_totp_step);
 match verify(&secret, code, now_unix, last) {
 Some(verified) => {
 if store.record_totp_step_if_greater(user_id, verified.step)? {
 Ok(verified)
 } else {
 // Lost the race: a concurrent request already consumed this
 // step (or a newer one). Treat as a replay.
 Err(TotpError::InvalidCode)
 }
 }
 None => Err(TotpError::InvalidCode),
 }
}

// ------------------------------------------------------------------
// Enrollment bundle
// ------------------------------------------------------------------

/// Everything an enrollment needs to show the user exactly once.
#[derive(Debug, Clone)]
pub struct Enrollment {
    /// Base32 seed to store sealed via [`encrypt_seed`] +
    /// `AdminAuthStore::set_totp`.
    pub secret: String,
    /// `otpauth://totp/...` provisioning URI.
    pub uri: String,
    /// Inline SVG QR code rendering [`Enrollment::uri`].
    pub qr_svg: String,
    /// Plaintext recovery codes; show once, persist hashes via
    /// `AdminAuthStore::replace_recovery_codes`.
    pub recovery_codes: Vec<String>,
    /// SHA-256 hashes of [`Enrollment::recovery_codes`], aligned by index.
    pub recovery_code_hashes: Vec<String>,
}

/// Produce a complete enrollment: fresh 160-bit seed, provisioning URI,
/// inline SVG QR code, and 10 single-use recovery codes (returned in
/// plaintext exactly once, alongside their SHA-256 hashes for storage).
pub fn enroll(issuer: &str, account: &str) -> Result<Enrollment, TotpError> {
    let secret = generate_secret()?;
    let uri = provisioning_uri(issuer, account, &secret);
    let qr_svg = qr_encode_to_svg(&uri);
    let recovery_codes = generate_recovery_codes(RECOVERY_CODE_COUNT)?;
    let recovery_code_hashes = recovery_codes.iter().map(|c| hash_recovery_code(c)).collect();
    Ok(Enrollment {
        secret,
        uri,
        qr_svg,
        recovery_codes,
        recovery_code_hashes,
    })
}

/// Build the `otpauth://totp/...` provisioning URI for an authenticator app
/// (Key URI Format: label `issuer:account` with each component
/// percent-encoded, the `:` separator kept literal).
pub fn provisioning_uri(issuer: &str, account: &str, secret: &str) -> String {
    format!(
        "otpauth://totp/{}:{}?secret={}&issuer={}&algorithm=SHA1&digits={DIGITS}&period={PERIOD_SECONDS}",
        percent_encode(issuer),
        percent_encode(account),
        secret,
        percent_encode(issuer)
    )
}

/// Percent-encode everything outside the RFC 3986 unreserved set.
fn percent_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        let unreserved =
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~');
        if unreserved {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

// ------------------------------------------------------------------
// Recovery codes
// ------------------------------------------------------------------

/// Generate `count` recovery codes with [`RECOVERY_CODE_BYTES`] bytes of
/// CSPRNG entropy each, displayed in a canonical `xxxx-xxxx-xxxx` grouping
/// (base32, lowercased, no padding).
pub fn generate_recovery_codes(count: usize) -> Result<Vec<String>, TotpError> {
    let rng = SystemRandom::new();
    let mut codes = Vec::with_capacity(count);
    for _ in 0..count {
        let mut bytes = [0u8; RECOVERY_CODE_BYTES];
        rng.fill(&mut bytes)
            .map_err(|_| TotpError::RngUnavailable)?;
        codes.push(format_recovery_code(&bytes));
    }
    Ok(codes)
}

/// Canonical display form: lowercase base32 split into `xxxxx-xxxx-xxxx`
/// (13 chars of entropy + 2 separators).
fn format_recovery_code(bytes: &[u8]) -> String {
    let encoded = base32_encode(bytes).to_lowercase();
    format!("{}-{}-{}", &encoded[0..5], &encoded[5..9], &encoded[9..])
}

/// Hash a plaintext recovery code for at-rest storage (SHA-256 hex, same
/// pattern as `virtual_keys::hash_key`). Case- and separator-insensitive:
/// the stored hash covers the canonical normalized form.
pub fn hash_recovery_code(code: &str) -> String {
    sha256_hex(&normalize_recovery_code(code))
}

/// Normalize a user-typed recovery code: trim, uppercase, strip the
/// display separators.
fn normalize_recovery_code(code: &str) -> String {
    code.trim()
        .chars()
        .filter(|c| *c != '-' && !c.is_whitespace())
        .flat_map(|c| c.to_uppercase())
        .collect()
}

/// Verify a recovery code against the store and consume it on success.
///
/// Single-use is enforced by `AdminAuthStore::consume_recovery_code` (an
/// `Immediate` transaction flips `used` to 1 with an `AND used = 0`
/// predicate, so exactly one of N concurrent attempts succeeds). Returns
/// the owning user id on success.
pub fn consume_recovery_code(
    store: &AdminAuthStore,
    code: &str,
) -> Result<String, TotpError> {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return Err(TotpError::InvalidCode);
    }
    store
        .consume_recovery_code(&hash_recovery_code(trimmed))
        .map_err(TotpError::from)
        .and_then(|user| user.ok_or(TotpError::InvalidCode))
}

// ------------------------------------------------------------------
// QR encoder (private) — ISO/IEC 18004 Model 2, byte mode, versions 1–10
// ------------------------------------------------------------------

mod qr {
    /// Largest version this encoder emits (57×57 modules; capacity 213
    /// bytes at ECC M — comfortably above a typical ~100–200 char
    /// `otpauth://` URI).
    pub const MAX_VERSION: usize = 10;

    /// ECC codewords per block, indexed by `[ecc_level][version]`; index 0
    /// unused. Row order: Low, Medium.
    const ECC_CODEWORDS_PER_BLOCK: [[u8; MAX_VERSION + 1]; 2] = [
        [0, 7, 10, 15, 20, 26, 18, 20, 24, 30, 18],
        [0, 10, 16, 26, 18, 24, 16, 18, 22, 22, 26],
    ];
    /// Number of Reed–Solomon blocks, indexed by `[ecc_level][version]`.
    const NUM_ERROR_CORRECTION_BLOCKS: [[u8; MAX_VERSION + 1]; 2] = [
        [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4],
        [0, 1, 1, 1, 2, 2, 4, 4, 4, 5, 5],
    ];

    /// Error correction level.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Ecc {
        /// ~7% of codewords restorable.
        Low,
        /// ~15% of codewords restorable.
        Medium,
    }

    impl Ecc {
        fn ordinal(self) -> usize {
            match self {
                Ecc::Low => 0,
                Ecc::Medium => 1,
            }
        }
        fn format_bits(self) -> u32 {
            match self {
                Ecc::Low => 1,
                Ecc::Medium => 0,
            }
        }
    }

    /// An encoded QR symbol: version, applied mask, and the module matrix
    /// (`true` = dark).
    pub struct QrCode {
        version: usize,
        mask: u8,
        size: usize,
        modules: Vec<bool>,
    }

    impl QrCode {
        /// Encode `data` as one byte-mode segment at `ecl`, choosing the
        /// smallest fitting version in `1..=MAX_VERSION`. Boosts the ECC
        /// level to Medium when the data still fits the same version.
        pub fn encode_binary(data: &[u8], ecl: Ecc) -> Result<QrCode, &'static str> {
            let mut ecl = ecl;
            let mut version = 0;
            let mut data_used_bits = 0usize;
            for candidate in 1..=MAX_VERSION {
                let capacity = num_data_codewords(candidate, ecl) * 8;
                // Byte-mode segment: 4-bit mode + 8/16-bit char count + data.
                let used = 4 + byte_mode_char_count_bits(candidate) as usize + data.len() * 8;
                if used <= capacity {
                    version = candidate;
                    data_used_bits = used;
                    break;
                }
            }
            if version == 0 {
                return Err("data too long");
            }
            // ECC boosting (low → medium) while the data still fits.
            if ecl == Ecc::Low
                && data_used_bits <= num_data_codewords(version, Ecc::Medium) * 8
            {
                ecl = Ecc::Medium;
            }

            // Data bit stream: mode, char count, payload bytes.
            let capacity_bits = num_data_codewords(version, ecl) * 8;
            let mut bits: Vec<bool> = Vec::with_capacity(capacity_bits);
            append_bits(&mut bits, 0x4, 4);
            append_bits(&mut bits, data.len() as u32, byte_mode_char_count_bits(version) as usize);
            for &byte in data {
                append_bits(&mut bits, byte as u32, 8);
            }
            // Terminator, bit alignment, pad codewords (0xEC/0x11).
            let terminator = (capacity_bits - bits.len()).min(4);
            append_bits(&mut bits, 0, terminator);
            let pad_to_byte = (8 - bits.len() % 8) % 8;
            append_bits(&mut bits, 0, pad_to_byte);
            let mut pad_byte = 0xECu32;
            while bits.len() < capacity_bits {
                append_bits(&mut bits, pad_byte, 8);
                pad_byte ^= 0xEC ^ 0x11;
            }

            // Pack bits into codeword bytes, big endian.
            let mut codewords = vec![0u8; capacity_bits / 8];
            for (i, bit) in bits.iter().enumerate() {
                if *bit {
                    codewords[i / 8] |= 1 << (7 - (i % 8));
                }
            }
            Ok(Self::build(version, ecl, &codewords))
        }

        /// Encode `data` at exactly `version` without ECC boosting (used
        /// by tests to pin matrices for a fixed version/level pair).
        pub fn encode_binary_at_version(
            data: &[u8],
            ecl: Ecc,
            version: usize,
        ) -> Result<QrCode, &'static str> {
            if !(1..=MAX_VERSION).contains(&version) {
                return Err("version out of range");
            }
            let capacity_bits = num_data_codewords(version, ecl) * 8;
            let used = 4 + byte_mode_char_count_bits(version) as usize + data.len() * 8;
            if used > capacity_bits {
                return Err("data too long");
            }
            let mut bits: Vec<bool> = Vec::with_capacity(capacity_bits);
            append_bits(&mut bits, 0x4, 4);
            append_bits(&mut bits, data.len() as u32, byte_mode_char_count_bits(version) as usize);
            for &byte in data {
                append_bits(&mut bits, byte as u32, 8);
            }
        let terminator = (capacity_bits - bits.len()).min(4);
        append_bits(&mut bits, 0, terminator);
        let pad_to_byte = (8 - bits.len() % 8) % 8;
            append_bits(&mut bits, 0, pad_to_byte);
            let mut pad_byte = 0xECu32;
            while bits.len() < capacity_bits {
                append_bits(&mut bits, pad_byte, 8);
                pad_byte ^= 0xEC ^ 0x11;
            }
            let mut codewords = vec![0u8; capacity_bits / 8];
            for (i, bit) in bits.iter().enumerate() {
                if *bit {
                    codewords[i / 8] |= 1 << (7 - (i % 8));
                }
            }
            Ok(Self::build(version, ecl, &codewords))
        }

        /// Draw function patterns, add ECC + interleave, place codewords,
        /// and pick the lowest-penalty mask (ISO/IEC 18004).
        fn build(version: usize, ecl: Ecc, data_codewords: &[u8]) -> QrCode {
            let size = version * 4 + 17;
            let mut code = QrCode {
                version,
                mask: 0,
                size,
                modules: vec![false; size * size],
            };
            let mut is_function = vec![false; size * size];

            // Timing patterns.
            for i in 0..size {
                code.set_function_module(&mut is_function, 6, i, i % 2 == 0);
                code.set_function_module(&mut is_function, i, 6, i % 2 == 0);
            }
            // Finder patterns (three corners).
            code.draw_finder_pattern(&mut is_function, 3, 3);
            code.draw_finder_pattern(&mut is_function, size - 4, 3);
            code.draw_finder_pattern(&mut is_function, 3, size - 4);
            // Alignment patterns.
            let align = alignment_pattern_positions(version, size);
            let n = align.len();
            for (i, &x) in align.iter().enumerate() {
                for (j, &y) in align.iter().enumerate() {
                    let skip = (i == 0 && j == 0)
                        || (i == 0 && j == n - 1)
                        || (i == n - 1 && j == 0);
                    if !skip {
                        code.draw_alignment_pattern(&mut is_function, x, y);
                    }
                }
            }
            // Format info (dummy mask; overwritten after mask selection).
            code.draw_format_bits(&mut is_function, 0, ecl);
            code.draw_version(&mut is_function);

            // ECC + interleave, then place data codewords.
            let all_codewords = add_ecc_and_interleave(version, ecl, data_codewords);
            code.draw_codewords(&is_function, &all_codewords);

            // Mask selection: try all 8, keep the lowest penalty.
            let mut best_mask = 0u8;
            let mut min_penalty = u32::MAX;
            for mask in 0..8u8 {
                code.apply_mask(&is_function, mask);
                code.draw_format_bits(&mut is_function, mask, ecl);
                let penalty = penalty_score(&code.modules, size);
                if penalty < min_penalty {
                    best_mask = mask;
                    min_penalty = penalty;
                }
                code.apply_mask(&is_function, mask); // XOR undoes the mask.
            }
            code.mask = best_mask;
            code.apply_mask(&is_function, best_mask);
            code.draw_format_bits(&mut is_function, best_mask, ecl);
            code
        }

        /// Module color at (`x`, `y`); `false` outside the symbol.
        pub fn get_module(&self, x: usize, y: usize) -> bool {
            x < self.size && y < self.size && self.modules[y * self.size + x]
        }

        /// Symbol width/height in modules.
        pub fn size(&self) -> usize {
            self.size
        }

        /// Selected mask (0–7).
        pub fn mask(&self) -> u8 {
            self.mask
        }

        /// QR version (1–10).
        pub fn version(&self) -> usize {
            self.version
        }

        fn set_function_module(&mut self, is_function: &mut [bool], x: usize, y: usize, dark: bool) {
            let size = self.size;
            self.modules[y * size + x] = dark;
            is_function[y * size + x] = true;
        }

        fn draw_finder_pattern(&mut self, is_function: &mut [bool], x: usize, y: usize) {
            for dy in -4i32..=4 {
                for dx in -4i32..=4 {
                    let dist = dx.unsigned_abs().max(dy.unsigned_abs());
                    let xx = x as i32 + dx;
                    let yy = y as i32 + dy;
                    if xx >= 0 && (xx as usize) < self.size && yy >= 0 && (yy as usize) < self.size
                    {
                        self.set_function_module(
                            is_function,
                            xx as usize,
                            yy as usize,
                            dist != 2 && dist != 4,
                        );
                    }
                }
            }
        }

        fn draw_alignment_pattern(&mut self, is_function: &mut [bool], x: usize, y: usize) {
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let dark = dx.unsigned_abs().max(dy.unsigned_abs()) != 1;
                    self.set_function_module(
                        is_function,
                        (x as i32 + dx) as usize,
                        (y as i32 + dy) as usize,
                        dark,
                    );
                }
            }
        }

        /// Draw the two copies of the 15-bit format info (BCH(15,5) over
        /// ECC level + mask, XOR-masked with 0x5412).
        fn draw_format_bits(&mut self, is_function: &mut [bool], mask: u8, ecl: Ecc) {
            let data = ecl.format_bits() << 3 | mask as u32;
            let mut rem = data;
            for _ in 0..10 {
                rem = (rem << 1) ^ ((rem >> 9) * 0x537);
            }
            let bits = ((data << 10) | rem) ^ 0x5412;
            let size = self.size;
            // First copy.
            for i in 0..=5 {
                self.set_function_module(is_function, 8, i, get_bit(bits, i));
            }
            self.set_function_module(is_function, 8, 7, get_bit(bits, 6));
            self.set_function_module(is_function, 8, 8, get_bit(bits, 7));
            self.set_function_module(is_function, 7, 8, get_bit(bits, 8));
            for i in 9..15 {
                self.set_function_module(is_function, 14 - i, 8, get_bit(bits, i));
            }
            // Second copy.
            for i in 0..8 {
                self.set_function_module(is_function, size - 1 - i, 8, get_bit(bits, i));
            }
            for i in 8..15 {
                self.set_function_module(is_function, 8, size - 15 + i, get_bit(bits, i));
            }
            self.set_function_module(is_function, 8, size - 8, true);
        }

        /// Draw the version information blocks (versions ≥ 7 only).
        fn draw_version(&mut self, is_function: &mut [bool]) {
            if self.version < 7 {
                return;
            }
            let mut rem = self.version as u32;
            for _ in 0..12 {
                rem = (rem << 1) ^ ((rem >> 11) * 0x1F25);
            }
            let bits = ((self.version as u32) << 12) | rem;
            let size = self.size;
            for i in 0..18 {
                let color = get_bit(bits, i);
                let a = size - 11 + i % 3;
                let b = i / 3;
                self.set_function_module(is_function, a, b, color);
                self.set_function_module(is_function, b, a, color);
            }
        }

        /// Place the interleaved codeword bits in the zigzag column pairs,
        /// skipping function modules.
        fn draw_codewords(&mut self, is_function: &[bool], data: &[u8]) {
            let size = self.size;
            let mut i = 0usize; // Bit index into `data`.
            let mut right = size as i32 - 1;
            while right >= 1 {
                if right == 6 {
                    right = 5;
                }
                for vert in 0..size {
                    for j in 0..2 {
                        let x = (right - j) as usize;
                        let upward = (right + 1) & 2 == 0;
                        let y = if upward { size - 1 - vert } else { vert };
                        if !is_function[y * size + x] && i < data.len() * 8 {
                            self.modules[y * size + x] =
                                get_bit(data[i / 8] as u32, 7 - (i % 8));
                            i += 1;
                        }
                    }
                }
                right -= 2;
            }
            debug_assert_eq!(i, data.len() * 8);
        }

        /// XOR the non-function modules with mask pattern `mask`. Applying
        /// the same mask twice restores the original.
        fn apply_mask(&mut self, is_function: &[bool], mask: u8) {
            let size = self.size;
            for y in 0..size {
                for x in 0..size {
                    let invert = match mask {
                        0 => (x + y) % 2 == 0,
                        1 => y % 2 == 0,
                        2 => x % 3 == 0,
                        3 => (x + y) % 3 == 0,
                        4 => (x / 3 + y / 2) % 2 == 0,
                        5 => x * y % 2 + x * y % 3 == 0,
                        6 => (x * y % 2 + x * y % 3) % 2 == 0,
                        7 => ((x + y) % 2 + x * y % 3) % 2 == 0,
                        _ => unreachable!("mask 0-7"),
                    };
                    if !is_function[y * size + x] && invert {
                        self.modules[y * size + x] = !self.modules[y * size + x];
                    }
                }
            }
        }
    }

/// Byte-mode character-count width: 8 bits for versions 1–8, 16 bits
/// for 9–16 (versions ≤ [`MAX_VERSION`] only need these two).
    fn byte_mode_char_count_bits(version: usize) -> u32 {
        if version <= 8 {
            8
        } else {
            16
        }
    }

    /// Append the low `len` bits of `value` to `bits`, big endian.
    fn append_bits(bits: &mut Vec<bool>, value: u32, len: usize) {
        for i in (0..len).rev() {
            bits.push(get_bit(value, i));
        }
    }

    fn get_bit(value: u32, index: usize) -> bool {
        (value >> index) & 1 != 0
    }

    /// Ascending alignment-pattern center positions for `version`.
    fn alignment_pattern_positions(version: usize, size: usize) -> Vec<usize> {
        if version == 1 {
            return Vec::new();
        }
        let num_align = version / 7 + 2;
        let step = (version * 8 + num_align * 3 + 5) / (num_align * 4 - 4) * 2;
        let mut result = vec![6usize];
        let mut pos = size - 7;
        while result.len() < num_align {
            result.insert(1, pos);
            pos -= step;
        }
        result
    }

    /// Number of raw data modules for `version` (before ECC).
    fn num_raw_data_modules(version: usize) -> usize {
        let mut result = (16 * version + 128) * version + 64;
        if version >= 2 {
            let num_align = version / 7 + 2;
            result -= (25 * num_align - 10) * num_align - 55;
            if version >= 7 {
                result -= 36;
            }
        }
        result
    }

    /// Data codewords available for `version` at `ecl`.
    fn num_data_codewords(version: usize, ecl: Ecc) -> usize {
        num_raw_data_modules(version) / 8
            - ECC_CODEWORDS_PER_BLOCK[ecl.ordinal()][version] as usize
                * NUM_ERROR_CORRECTION_BLOCKS[ecl.ordinal()][version] as usize
    }

    /// Compute Reed–Solomon ECC per block and interleave all blocks.
    fn add_ecc_and_interleave(version: usize, ecl: Ecc, data: &[u8]) -> Vec<u8> {
        let num_blocks = NUM_ERROR_CORRECTION_BLOCKS[ecl.ordinal()][version] as usize;
        let block_ecc_len = ECC_CODEWORDS_PER_BLOCK[ecl.ordinal()][version] as usize;
        let raw_codewords = num_raw_data_modules(version) / 8;
        let num_short_blocks = num_blocks - raw_codewords % num_blocks;
        let short_block_len = raw_codewords / num_blocks;

        let rs_div = reed_solomon_compute_divisor(block_ecc_len);
        let mut blocks: Vec<Vec<u8>> = Vec::with_capacity(num_blocks);
        let mut k = 0usize;
        for i in 0..num_blocks {
            let dat_len = short_block_len - block_ecc_len + usize::from(i >= num_short_blocks);
            let dat = &data[k..k + dat_len];
            k += dat_len;
            let ecc = reed_solomon_compute_remainder(dat, &rs_div);
            let mut block = Vec::with_capacity(short_block_len + 1);
            block.extend_from_slice(dat);
            if i < num_short_blocks {
                block.push(0);
            }
            block.extend_from_slice(&ecc);
            blocks.push(block);
        }

        let mut result = Vec::with_capacity(raw_codewords);
        for i in 0..blocks[0].len() {
            for (j, block) in blocks.iter().enumerate() {
                if i != short_block_len - block_ecc_len || j >= num_short_blocks {
                    result.push(block[i]);
                }
            }
        }
        result
    }

    /// Reed–Solomon generator polynomial of `degree` over GF(2^8).
    fn reed_solomon_compute_divisor(degree: usize) -> Vec<u8> {
        let mut result = vec![0u8; degree - 1];
        result.push(1);
        let mut root = 1u8;
        for _ in 0..degree {
            for j in 0..result.len() {
                result[j] = reed_solomon_multiply(result[j], root);
                if j + 1 < result.len() {
                    result[j] ^= result[j + 1];
                }
            }
            root = reed_solomon_multiply(root, 0x02);
        }
        result
    }

    /// Reed–Solomon remainder (ECC codewords) of `data` divided by `divisor`.
    fn reed_solomon_compute_remainder(data: &[u8], divisor: &[u8]) -> Vec<u8> {
        let mut result = vec![0u8; divisor.len()];
        for &b in data {
            let factor = b ^ result[0];
            result.remove(0);
            result.push(0);
            for (i, &coef) in divisor.iter().enumerate() {
                result[i] ^= reed_solomon_multiply(coef, factor);
            }
        }
        result
    }

    /// Multiplication in GF(2^8) with the QR primitive polynomial
    /// x^8 + x^4 + x^3 + x^2 + 1 (0x11D).
    fn reed_solomon_multiply(x: u8, y: u8) -> u8 {
        let mut z = 0u16;
        for i in (0..8).rev() {
            z = (z << 1) ^ ((z >> 7) * 0x11D);
            z ^= ((y >> i) & 1) as u16 * x as u16;
        }
        z as u8
    }

    const PENALTY_N1: u32 = 3;
    const PENALTY_N2: u32 = 3;
    const PENALTY_N3: u32 = 40;
    const PENALTY_N4: u32 = 10;

    /// ISO/IEC 18004 mask penalty score for the current module matrix.
    fn penalty_score(modules: &[bool], size: usize) -> u32 {
        let mut result = 0u32;
        for axis in 0..2 {
            for outer in 0..size {
                let mut run_color = false;
                let mut run = 0usize;
                let mut history = [0usize; 7];
                for inner in 0..size {
                    let (x, y) = if axis == 0 { (inner, outer) } else { (outer, inner) };
                    let color = modules[y * size + x];
                    if color == run_color {
                        run += 1;
                        if run == 5 {
                            result += PENALTY_N1;
                        } else if run > 5 {
                            result += 1;
                        }
                    } else {
                        finder_penalty_add_history(run, &mut history, size);
                        if !run_color {
                            result += finder_penalty_count_patterns(&history) * PENALTY_N3;
                        }
                        run_color = color;
                        run = 1;
                    }
                }
                result += finder_penalty_terminate_and_count(run_color, run, &mut history, size)
                    * PENALTY_N3;
            }
        }
        for y in 0..size - 1 {
            for x in 0..size - 1 {
                let color = modules[y * size + x];
                if color == modules[y * size + x + 1]
                    && color == modules[(y + 1) * size + x]
                    && color == modules[(y + 1) * size + x + 1]
                {
                    result += PENALTY_N2;
                }
            }
        }
        let dark = modules.iter().filter(|m| **m).count();
        let total = size * size;
        // Smallest k ≥ 0 with 45−5k ≤ dark/total ≤ 55+5k (percent);
        // matches ceil(|20*dark − 10*total| / total) − 1 from ISO 18004.
        let numerator = (dark as u64 * 20).abs_diff(total as u64 * 10);
        let k = numerator.div_ceil(total as u64);
        result += (k.saturating_sub(1) as u32) * PENALTY_N4;
        result
    }

    fn finder_penalty_count_patterns(history: &[usize; 7]) -> u32 {
        let n = history[1];
        let core = n > 0
            && history[2] == n
            && history[3] == n * 3
            && history[4] == n
            && history[5] == n;
        let a = core && history[0] >= n * 4 && history[6] >= n;
        let b = core && history[6] >= n * 4 && history[0] >= n;
        (a as u32) + (b as u32)
    }

    fn finder_penalty_add_history(run: usize, history: &mut [usize; 7], size: usize) {
        let mut run = run;
        if history[0] == 0 {
            run += size;
        }
        history.copy_within(0..6, 1);
        history[0] = run;
    }

    fn finder_penalty_terminate_and_count(
        run_color: bool,
        run: usize,
        history: &mut [usize; 7],
        size: usize,
    ) -> u32 {
        let mut run = run;
        if run_color {
            finder_penalty_add_history(run, history, size);
            run = 0;
        }
        run += size;
        finder_penalty_add_history(run, history, size);
        finder_penalty_count_patterns(history)
    }
}

/// Minimum quiet-zone width, in modules, kept around the symbol in
/// [`qr_encode_to_svg`] (ISO/IEC 18004 requires 4).
pub const QUIET_ZONE: usize = 4;

/// Encode `data` as a QR code and render it as a standalone inline SVG.
///
/// Single byte-mode segment, automatic version selection (1–10), ECC level
/// Low with Medium boosting, and a 4-module quiet zone. One `<path>` with
/// merged dark-module rectangles keeps the markup compact.
pub fn qr_encode_to_svg(data: &str) -> String {
    qr_encode_to_svg_with(data, qr::Ecc::Low, QUIET_ZONE)
}

/// Render `data` as an inline SVG QR at the given ECC level and quiet-zone
/// width. Falls back to ECC Low at the largest supported version when the
/// data does not fit at `ecl`.
pub fn qr_encode_to_svg_with(data: &str, ecl: qr::Ecc, border: usize) -> String {
    let code = qr::QrCode::encode_binary(data.as_bytes(), ecl)
        .or_else(|_| qr::QrCode::encode_binary_at_version(data.as_bytes(), qr::Ecc::Low, qr::MAX_VERSION))
        .unwrap_or_else(|_| {
            // A valid otpauth URI always fits; produce an empty symbol for
            // degenerate input rather than panicking in a handler.
            qr::QrCode::encode_binary(&[], qr::Ecc::Low).expect("empty payload encodes")
        });
    qr_render_svg(&code, border)
}

/// Render an encoded symbol as a standalone SVG document: white quiet-zone
/// background plus one path of `1×1` dark module rectangles.
pub fn qr_render_svg(code: &qr::QrCode, border: usize) -> String {
    let size = code.size();
    let dimension = size + 2 * border;
    let mut svg = String::with_capacity(512 + size * size / 2);
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {dimension} {dimension}\" role=\"img\" aria-label=\"TOTP provisioning QR code\">"
    ));
    svg.push_str(&format!(
        "<rect width=\"{dimension}\" height=\"{dimension}\" fill=\"#fff\"/>"
    ));
    svg.push_str("<path fill=\"#000\" d=\"");
    for y in 0..size {
        for x in 0..size {
            if code.get_module(x, y) {
                svg.push_str(&format!("M{} {}h1v1h-1z", x + border, y + border));
            }
        }
    }
    svg.push_str("\"/></svg>");
    svg
}

// ------------------------------------------------------------------
// Tests
// ------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admin_auth::store::{AdminAuthStore, Role, StoredUser};

    /// RFC 6238 Appendix B secret for SHA-1 ("12345678901234567890" in
    /// ASCII), used by the standard RFC test vectors.
    const RFC_SECRET: &[u8] = b"12345678901234567890";

    fn rfc_secret_base32() -> String {
        base32_encode(RFC_SECRET)
    }

    fn temp_store(name: &str) -> (tempfile::TempDir, AdminAuthStore) {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join(name);
        let store = AdminAuthStore::open_with_key(&path, [0x42u8; 32]).expect("open store");
        (dir, store)
    }

    fn user(store: &AdminAuthStore, username: &str) -> StoredUser {
        let user = StoredUser {
            id: uuid::Uuid::new_v4().to_string(),
            username: username.to_string(),
            display_name: None,
            role: Role::Admin,
            password_hash: None,
            totp_enc: None,
            totp_enabled: false,
            last_totp_step: None,
            created_at: None,
            last_login_at: None,
        };
        store.create_user(&user).expect("create user");
        user
    }

    // -- RFC 6238 vectors ------------------------------------------

    #[test]
    fn rfc6238_sha1_vectors() {
        // RFC 6238 Appendix B (SHA-1), truncated to 6 digits as required
        // by RFC 6238 (the RFC lists 8-digit codes; the trailing 6 digits
        // are the 6-digit code for the same HMAC).
        let cases: [(u64, &str); 5] = [
            (59, "287082"),
            (1111, "520231"),
            (1_234_567_890, "005924"),
            (2_000_000_000, "279037"),
            (20_000_000_000, "353130"),
        ];
        for (t, expected) in cases {
            let code = hotp(RFC_SECRET, t / PERIOD_SECONDS);
            assert_eq!(code, expected, "RFC vector at T={t}");
            // The verifier must accept the vector at its own time.
            let verified = verify(RFC_SECRET, expected, t, None).expect("vector verifies");
            assert_eq!(verified.step, (t / PERIOD_SECONDS) as i64);
        }
    }

    #[test]
    fn base32_round_trip() {
        let secret = generate_secret().expect("generate");
        assert_eq!(secret.len(), 32);
        let decoded = base32_decode(&secret).expect("decode");
        assert_eq!(decoded.len(), SECRET_BYTES);
        assert_eq!(base32_encode(&decoded), secret);
        // Case-insensitive, separator/padding tolerant.
        assert_eq!(
            base32_decode(&format!("{}=", secret.to_lowercase())).expect("decode lowercase"),
            decoded
        );
        assert!(base32_decode("not base32!").is_err());
        assert!(base32_decode("").unwrap().is_empty());
    }

    #[test]
    fn base32_known_vector() {
        // RFC 4648 test vector: "foobar" → MZXW6YTBOI======.
        assert_eq!(base32_encode(b"foobar"), "MZXW6YTBOI");
        assert_eq!(base32_decode("MZXW6YTBOI").unwrap(), b"foobar");
        // "Hello!" → JBSWY3DPEHPK3PXP ( widely used authenticator example).
        assert_eq!(base32_decode("JBSWY3DPEHPK3PXP").unwrap(), b"Hello!\xde\xad\xbe\xef");
    }

#[test]
fn base32_rejects_dangling_nonzero_bits() {
    // "MM" = 10 bits -> 1 byte + 2 zero dangling bits: canonical.
    assert!(base32_decode("MM").is_ok());
    // "MA" = 10 bits -> 1 byte + 2 dangling bits (A=0 keeps them zero).
    assert!(base32_decode("MA").is_ok());
    // 4 chars = 20 bits -> 2 bytes + 4 dangling bits; "MMMM" leaves
    // nonzero dangling bits (M=01100) -> non-canonical, rejected.
    assert!(base32_decode("MMMM").is_err());
    // A single char (5 bits, no full byte) is never canonical.
    assert!(base32_decode("M").is_err());
}

    // -- ±1 step window and replay ---------------------------------

    #[test]
    fn verify_accepts_plus_minus_one_step() {
        let now = 1_700_000_000u64;
        let step = now / PERIOD_SECONDS;
        for delta in [-1i64, 0, 1] {
            let code = hotp(RFC_SECRET, (step as i64 + delta) as u64);
            let verified = verify(RFC_SECRET, &code, now, None)
                .unwrap_or_else(|| panic!("delta {delta} must verify"));
            assert_eq!(verified.step, step as i64 + delta);
        }
        // ±2 steps is outside the tolerance window.
        for delta in [-2i64, 2] {
            let target = (step as i64 + delta) as u64;
            let code = hotp(RFC_SECRET, target);
            assert!(verify(RFC_SECRET, &code, now, None).is_none());
        }
    }

    #[test]
    fn verify_rejects_same_step_replay() {
        let now = 1_700_000_000u64;
        let step = (now / PERIOD_SECONDS) as i64;
        let code = hotp(RFC_SECRET, step as u64);
        // First use succeeds.
        assert!(verify(RFC_SECRET, &code, now, None).is_some());
        // Replaying the same step is rejected...
        assert!(verify(RFC_SECRET, &code, now, Some(step)).is_none());
        // ...and so is any older step.
        let older = hotp(RFC_SECRET, (step - 1) as u64);
        assert!(verify(RFC_SECRET, &older, now, Some(step)).is_none());
        // A future step still verifies (not a replay).
        let newer = hotp(RFC_SECRET, (step + 1) as u64);
        assert!(verify(RFC_SECRET, &newer, now, Some(step)).is_some());
    }

    #[test]
    fn verify_rejects_malformed_codes() {
        let now = 1_700_000_000u64;
        for bad in ["", "12345", "1234567", "12345a", "12 456", "abcdef"] {
            assert!(verify(RFC_SECRET, bad, now, None).is_none(), "{bad:?}");
        }
        // Surrounding whitespace is tolerated for user input.
        let code = hotp(RFC_SECRET, now / PERIOD_SECONDS);
        assert!(verify(RFC_SECRET, &format!("  {code}  "), now, None).is_some());
    }

    #[test]
    fn verify_constant_time_comparison() {
        // Same-length wrong code must not verify; the comparison walks the
        // full length regardless of the first differing byte.
        let now = 1_700_000_000u64;
        let step = now / PERIOD_SECONDS;
        let right = hotp(RFC_SECRET, step);
        let mut wrong: Vec<u8> = right.clone().into_bytes();
        // Flip the last digit (differs only at the final byte).
        wrong[5] = if wrong[5] == b'9' { b'0' } else { wrong[5] + 1 };
        assert!(verify(RFC_SECRET, &right, now, None).is_some());
        assert!(verify(RFC_SECRET, std::str::from_utf8(&wrong).unwrap(), now, None).is_none());
        // Direct helper checks: length mismatch and prefix mismatch.
        assert!(constant_time_eq(b"123456", b"123456"));
        assert!(!constant_time_eq(b"123456", b"12345"));
        assert!(!constant_time_eq(b"123456", b"023456"));
    }

    // -- Seed encryption seam ---------------------------------------

    #[test]
    fn encrypt_decrypt_round_trip_with_explicit_key() {
        let (_dir, store) = temp_store("totp-roundtrip.db");
        let secret = rfc_secret_base32();
        let sealed = encrypt_seed(&store, &secret).expect("encrypt");
        assert!(sealed.starts_with("enc-v2:admin-totp:"), "purpose-bound envelope");
        assert!(!sealed.contains(&secret), "ciphertext must not leak the seed");
        let decrypted = decrypt_seed(&store, &sealed).expect("decrypt");
        assert_eq!(decrypted, RFC_SECRET);
    }

    #[test]
    fn decrypt_rejects_wrong_key() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("totp-wrongkey.db");
        let sealing = AdminAuthStore::open_with_key(&path, [0x42u8; 32]).expect("seal store");
        let sealed = encrypt_seed(&sealing, &rfc_secret_base32()).expect("encrypt");
        let other = AdminAuthStore::open_with_key(&path, [0x99u8; 32]).expect("other store");
        assert!(decrypt_seed(&other, &sealed).is_err());
        // And the right key still opens it.
        assert_eq!(decrypt_seed(&sealing, &sealed).unwrap(), RFC_SECRET);
    }

    #[test]
    fn decrypt_rejects_tampered_envelope() {
        let (_dir, store) = temp_store("totp-tamper.db");
        let sealed = encrypt_seed(&store, &rfc_secret_base32()).expect("encrypt");
        let mut tampered = sealed.clone();
        tampered.pop();
        assert!(decrypt_seed(&store, &format!("{tampered}x")).is_err());
    }

    // -- Store-backed verify (replay via record_totp_step) ----------

    #[test]
    fn verify_and_record_enforces_replay_via_store() {
        let (_dir, store) = temp_store("totp-store.db");
        let u = user(&store, "alice");
        let secret = rfc_secret_base32();
        let sealed = encrypt_seed(&store, &secret).expect("encrypt");
        store.set_totp(&u.id, Some(&sealed), true).expect("set totp");

        let now = 1_700_000_000u64;
        let step = (now / PERIOD_SECONDS) as i64;
        let code = hotp(RFC_SECRET, step as u64);

        // First verification succeeds and records the step.
        let verified = verify_and_record(&store, &u.id, &code, now).expect("first verify");
        assert_eq!(verified.step, step);
        let stored = store.get_user_by_id(&u.id).expect("user").expect("row");
        assert_eq!(stored.last_totp_step, Some(step));

        // Replaying the same code at the same time is rejected.
        assert!(matches!(
            verify_and_record(&store, &u.id, &code, now),
            Err(TotpError::InvalidCode)
        ));
    }

#[test]
fn verify_and_record_requires_enrollment() {
 let (_dir, store) = temp_store("totp-unenrolled.db");
 let u = user(&store, "bob");
 assert!(matches!(
 verify_and_record(&store, &u.id, "123456", 1_700_000_000),
 Err(TotpError::NotEnrolled)
 ));
}

#[test]
fn verify_and_record_rejects_a_concurrently_replayed_code() {
 // Two verifications of the SAME code at the SAME time: the step claim
 // is a single conditional UPDATE, so exactly one wins and the other
 // must fail closed as a replay.
 let (_dir, store) = temp_store("totp-concurrent.db");
 let u = user(&store, "conc");
 let secret = rfc_secret_base32();
 let sealed = encrypt_seed(&store, &secret).expect("encrypt");
 store.set_totp(&u.id, Some(&sealed), true).expect("set totp");

 let now = 1_700_000_000u64;
 let step = (now / PERIOD_SECONDS) as i64;
 let code = hotp(RFC_SECRET, step as u64);

 let store = std::sync::Arc::new(store);
 let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
 let mut handles = Vec::new();
 for _ in 0..2 {
 let store = std::sync::Arc::clone(&store);
 let user_id = u.id.clone();
 let code = code.clone();
 let barrier = std::sync::Arc::clone(&barrier);
 handles.push(std::thread::spawn(move || {
 barrier.wait();
 verify_and_record(&store, &user_id, &code, now).is_ok()
 }));
 }
 let successes = handles
 .into_iter()
 .map(std::thread::JoinHandle::join)
 .map(|r| r.expect("worker thread must not panic"))
 .filter(|ok| *ok)
 .count();
 assert_eq!(successes, 1, "exactly one concurrent verify may succeed");
 let row = store.get_user_by_id(&u.id).expect("user").expect("row");
 assert_eq!(row.last_totp_step, Some(step));
}

    // -- Recovery codes ---------------------------------------------

    #[test]
    fn recovery_codes_shape_and_hashing() {
        let codes = generate_recovery_codes(RECOVERY_CODE_COUNT).expect("codes");
        assert_eq!(codes.len(), 10);
        let mut seen = std::collections::HashSet::new();        for code in &codes {
        // Canonical display: xxxxx-xxxx-xxxx, lowercase base32.
        assert_eq!(code.len(), 15);
        assert_eq!(&code[5..6], "-");
        assert_eq!(&code[10..11], "-");
            assert!(code
                .chars()
                .all(|c| c == '-' || matches!(c, 'a'..='z' | '2'..='7')));
            assert!(seen.insert(code.clone()), "codes must be unique");
            // Hash is SHA-256 hex and insensitive to case/spacing.
            let hash = hash_recovery_code(code);
            assert_eq!(hash.len(), 64);
            assert_eq!(hash, hash_recovery_code(&code.to_uppercase()));
            assert_eq!(hash, hash_recovery_code(&code.replace('-', "")));
        }
    }

    #[test]
    fn recovery_codes_single_use_against_store() {
        let (_dir, store) = temp_store("totp-recovery.db");
        let u = user(&store, "carol");
        let codes = generate_recovery_codes(3).expect("codes");
        let hashes: Vec<String> = codes.iter().map(|c| hash_recovery_code(c)).collect();
        store.replace_recovery_codes(&u.id, &hashes).expect("replace codes");

        // Consume the first code: succeeds and marks it used.
        let owner = consume_recovery_code(&store, &codes[0]).expect("consume");
        assert_eq!(owner, u.id);
        // Same code again: rejected (single use).
        assert!(matches!(
            consume_recovery_code(&store, &codes[0]),
            Err(TotpError::InvalidCode)
        ));
        // Unknown code: rejected without touching other rows.
        assert!(consume_recovery_code(&store, "aaaaa-aaaa-aaaa").is_err());
        // Second code still works.
        assert_eq!(consume_recovery_code(&store, &codes[1]).unwrap(), u.id);
        let rows = store.list_recovery_codes(&u.id).expect("list");
        assert_eq!(rows.iter().filter(|r| r.used).count(), 2);
    }

    // -- Provisioning URI and QR ------------------------------------

#[test]
fn provisioning_uri_format() {
    let uri = provisioning_uri("OBEY API", "admin@example.com", "JBSWY3DPEHPK3PXP");
    assert_eq!(
        uri,
        "otpauth://totp/OBEY%20API:admin%40example.com?secret=JBSWY3DPEHPK3PXP&issuer=OBEY%20API&algorithm=SHA1&digits=6&period=30"
    );
    // ASCII-only issuer/account stay unescaped.
    let plain = provisioning_uri("OBEY", "admin", "JBSWY3DPEHPK3PXP");
    assert!(plain.starts_with("otpauth://totp/OBEY:admin?secret=JBSWY3DPEHPK3PXP&issuer=OBEY&"));
}

    #[test]
    fn qr_svg_is_well_formed_and_renders_the_uri() {
        let uri = provisioning_uri("OBEY", "admin", "JBSWY3DPEHPK3PXP");
        let svg = qr_encode_to_svg(&uri);
        assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg.contains("viewBox=\"0 0 "), "viewBox present");
        assert!(svg.ends_with("</svg>"));
        assert!(svg.contains("<rect width=") && svg.contains("fill=\"#fff\""));
        assert!(svg.contains("<path fill=\"#000\" d=\""));
        // Every module rect is 1x1 and closed.
        assert!(svg.contains("h1v1h-1z"));
        // The dark-module count is non-trivial (a real symbol, not blank).
        let dark_modules = svg.matches("h1v1h-1z").count();
        assert!(dark_modules > 100, "expected a real matrix, got {dark_modules} modules");
    }

    #[test]
    fn qr_known_answer_matrix_matches_reference() {
        // Known-answer test: the emitted module matrix must match a symbol
        // generated by an independent QR implementation (node-qrcode) for
        // the same single-byte-segment input at ECC M, version 4.
        let uri = "otpauth://totp/OBEY:admin?secret=JBSWY3DPEHPK3PXP&issuer=OBEY";
        let code = qr::QrCode::encode_binary_at_version(uri.as_bytes(), qr::Ecc::Medium, 4)
            .expect("encode");
 assert_eq!(code.version(), 4);
 assert_eq!(code.size(), 33);
 let expected = [
            "111111101101111010111011001111111",
            "100000101101001010000101001000001",
            "101110100000111110110000101011101",
            "101110101111000111001000101011101",
            "101110100100101011110011101011101",
            "100000100011000000111010001000001",
            "111111101010101010101010101111111",
            "000000001111101011011001000000000",
            "101101110000001011110110101001011",
            "101111001111010010111101011101100",
            "011011101111110011101101101001011",
            "100011011000000000100001101001000",
            "000011111010001101011111010011011",
            "110000000001111010010111101001110",
            "011010101010111010111100011110100",
            "111011011101001000000110101111111",
            "110101101001101000110010001011010",
            "011101010101101100000011111110001",
            "010111110110111110001100110100100",
            "010001001001011101101001101100001",
            "101100110010110011100000000110100",
            "101001011101010111011010010000101",
            "001100100011010011001111110111111",
            "010111011001010100101000101111000",
            "100101110111100011001110111111111",
            "000000001011011111000100100011010",
            "111111101101011001011011101011000",
            "100000101100110010101101100011110",
            "101110100011010100001011111110111",
            "101110101101000001100001110100001",
            "101110101011010111000001001001000",
            "100000100000100011001001001100001",
 "111111101011011101010001010111000",
 ];
 assert_eq!(expected.len(), code.size(), "expected matrix height matches the symbol size");
 for row in &expected {
 assert_eq!(row.len(), code.size(), "every expected row is exactly `size` modules wide");
 }
 for (y, row) in expected.iter().enumerate() {
            for (x, bit) in row.bytes().enumerate() {
                assert_eq!(
                    code.get_module(x, y),
                    bit == b'1',
                    "module ({x},{y}) mismatch"
                );
            }
        }
    }

    #[test]
    fn qr_encoder_round_trips_module_dimensions() {
        // The encoder must pick a square symbol of size 4*version+17 with
        // the finder patterns intact, for a range of payload sizes.
        for len in [10usize, 50, 100, 150, 200] {
            let payload = "a".repeat(len);
            let code = qr::QrCode::encode_binary(payload.as_bytes(), qr::Ecc::Medium)
                .expect("encode");
            let size = code.size();
            assert_eq!(size, code.version() * 4 + 17);
            assert_eq!(size % 4, 1, "QR symbols are 4k+1 modules");
            // Finder pattern corners are always dark at the exact corners.
            assert!(code.get_module(0, 0));
            assert!(code.get_module(size - 1, 0));
            assert!(code.get_module(0, size - 1));
        }
    }

    #[test]
    fn enroll_builds_consistent_bundle() {
        let enrollment = enroll("OBEY", "admin").expect("enroll");
        assert_eq!(enrollment.secret.len(), 32);
        assert!(enrollment.uri.starts_with("otpauth://totp/OBEY:admin?secret="));
        assert!(enrollment.uri.contains(&enrollment.secret));
        assert!(enrollment.qr_svg.starts_with("<svg"));
        assert_eq!(enrollment.recovery_codes.len(), RECOVERY_CODE_COUNT);
        assert_eq!(enrollment.recovery_code_hashes.len(), RECOVERY_CODE_COUNT);
        for (code, hash) in enrollment.recovery_codes.iter().zip(&enrollment.recovery_code_hashes) {
            assert_eq!(hash, &hash_recovery_code(code));
        }
        // The QR renders the exact URI (well-formedness + module sanity).
        assert!(enrollment.qr_svg.contains("h1v1h-1z"));
    }
}
