use bitcoin::secp256k1::{PublicKey, Scalar, Secp256k1, SecretKey};
use bitcoin::{Address, CompressedPublicKey, Network, PrivateKey};
use bytemuck::{Pod, Zeroable};
use rand::RngCore;

/// Stride between adjacent GPU threads' starting private keys: 2^64.
/// This guarantees threads never overlap across trillions of batches.
pub const THREAD_STRIDE: u128 = 1u128 << 64;

/// Number of precomputed G multiples (1*G ..= M*G) per batch inversion.
/// Each batch evaluates:
///   - center point P (±k): 2 keys (02||x, 03||x)
///   - P ± j*G for j = 1..=BATCH_M: 4 * BATCH_M keys
/// Total keys per thread per batch = 4 * BATCH_M + 2.
/// P advances by (2 * BATCH_M + 1) * G each batch.
pub const BATCH_M: usize = 64;
pub const KEYS_PER_BATCH_PER_THREAD: u64 = (4 * BATCH_M + 2) as u64; // 258
pub const STEP_SCALAR: u64 = (2 * BATCH_M + 1) as u64; // 129

/// Number of power-of-2 stride multiples precomputed for GPU init_points shader.
/// Supports up to 2^24 = 16,777,216 GPU threads.
pub const STRIDE_BITS: usize = 24;

/// 256-bit secp256k1 field element in little-endian 32-bit limbs (matches WGSL `Fe`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Fe {
    pub v: [u32; 8],
}

impl Fe {
    pub fn from_be_bytes(bytes: &[u8; 32]) -> Self {
        let mut v = [0u32; 8];
        for i in 0..8 {
            let off = (7 - i) * 4;
            v[i] = u32::from_be_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]);
        }
        Self { v }
    }

    pub fn to_be_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..8 {
            let off = (7 - i) * 4;
            let b = self.v[i].to_be_bytes();
            out[off..off + 4].copy_from_slice(&b);
        }
        out
    }
}

/// Affine point (x, y) on secp256k1 (matches WGSL `AffinePoint`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct AffinePoint {
    pub x: Fe,
    pub y: Fe,
}

impl AffinePoint {
    pub fn from_pubkey(pk: &PublicKey) -> Self {
        let uncompressed = pk.serialize_uncompressed();
        debug_assert_eq!(uncompressed[0], 0x04);
        let mut xb = [0u8; 32];
        let mut yb = [0u8; 32];
        xb.copy_from_slice(&uncompressed[1..33]);
        yb.copy_from_slice(&uncompressed[33..65]);
        Self {
            x: Fe::from_be_bytes(&xb),
            y: Fe::from_be_bytes(&yb),
        }
    }
}

/// Generate a cryptographically secure random secp256k1 private key using OS CSPRNG.
pub fn random_secret_key() -> SecretKey {
    let mut rng = rand::rngs::OsRng;
    loop {
        let mut bytes = [0u8; 32];
        rng.fill_bytes(&mut bytes);
        if let Ok(sk) = SecretKey::from_slice(&bytes) {
            return sk;
        }
    }
}

/// Parse a 32-byte hex seed into a secp256k1 SecretKey (for reproducible tests/benchmarks).
pub fn secret_key_from_hex(hex_str: &str) -> Result<SecretKey, String> {
    let s = hex_str.trim().strip_prefix("0x").unwrap_or(hex_str.trim());
    let padded = if s.len() < 64 {
        format!("{:0>64}", s)
    } else {
        s.to_string()
    };
    let bytes = hex::decode(&padded).map_err(|e| format!("Invalid hex seed: {e}"))?;
    if bytes.len() != 32 {
        return Err(format!("Seed must be at most 32 bytes (64 hex chars), got {} bytes", bytes.len()));
    }
    SecretKey::from_slice(&bytes).map_err(|e| format!("Invalid secp256k1 scalar seed: {e}"))
}

/// Convert a non-negative `u128` to a 32-byte big-endian `Scalar`.
pub fn scalar_from_u128(val: u128) -> Scalar {
    let mut bytes = [0u8; 32];
    bytes[16..32].copy_from_slice(&val.to_be_bytes());
    Scalar::from_be_bytes(bytes).expect("u128 is always < secp256k1 curve order n")
}

/// Add a signed offset `delta` to `sk` modulo secp256k1 order `n`.
/// Returns `None` if the resulting scalar is 0 (point at infinity).
pub fn secret_key_add_i128(sk: &SecretKey, delta: i128) -> Option<SecretKey> {
    if delta == 0 {
        return Some(*sk);
    }
    if delta > 0 {
        let tweak = scalar_from_u128(delta as u128);
        sk.add_tweak(&tweak).ok()
    } else {
        // sk - |delta| = -((-sk) + |delta|)
        let abs_val = delta.unsigned_abs();
        let tweak = scalar_from_u128(abs_val);
        let neg_sk = sk.negate();
        neg_sk.add_tweak(&tweak).ok().map(|r| r.negate())
    }
}

/// Precompute `g_table` of length `BATCH_M + 1`:
/// - `g_table[0..BATCH_M]` = `1*G, 2*G, ..., BATCH_M*G`
/// - `g_table[BATCH_M]` = `(2*BATCH_M + 1)*G` (step increment)
pub fn build_g_table() -> Vec<AffinePoint> {
    let secp = Secp256k1::new();
    let mut table = Vec::with_capacity(BATCH_M + 1);
    for j in 1..=(BATCH_M as u128) {
        let sk = SecretKey::from_slice(&scalar_from_u128(j).to_be_bytes()).unwrap();
        let pk = PublicKey::from_secret_key(&secp, &sk);
        table.push(AffinePoint::from_pubkey(&pk));
    }
    let step_sk = SecretKey::from_slice(&scalar_from_u128(STEP_SCALAR as u128).to_be_bytes()).unwrap();
    let step_pk = PublicKey::from_secret_key(&secp, &step_sk);
    table.push(AffinePoint::from_pubkey(&step_pk));
    table
}

/// Precompute `P_0 = base_key * G` and `stride_table[b] = (2^b * THREAD_STRIDE) * G`
/// for `b = 0..STRIDE_BITS` so the GPU `init_points` shader can initialize every
/// thread's starting point `P_tid = P_0 + tid * (THREAD_STRIDE * G)` in < 1 ms.
pub fn build_init_tables(base_key: &SecretKey) -> (AffinePoint, Vec<AffinePoint>) {
    let secp = Secp256k1::new();
    let p0 = AffinePoint::from_pubkey(&PublicKey::from_secret_key(&secp, base_key));

    let mut stride_table = Vec::with_capacity(STRIDE_BITS);
    let mut cur_sk =
        SecretKey::from_slice(&scalar_from_u128(THREAD_STRIDE).to_be_bytes()).unwrap();
    for b in 0..STRIDE_BITS {
        let pk = PublicKey::from_secret_key(&secp, &cur_sk);
        stride_table.push(AffinePoint::from_pubkey(&pk));
        if b + 1 < STRIDE_BITS {
            // Double the scalar: cur_sk = cur_sk + cur_sk
            let scalar = Scalar::from(cur_sk);
            cur_sk = cur_sk.add_tweak(&scalar).unwrap();
        }
    }
    (p0, stride_table)
}

/// Verified vanity match reconstructed and double-checked on CPU using `bitcoin`.
#[derive(Clone, Debug)]
pub struct VerifiedMatch {
    pub address: String,
    pub wif: String,
    pub privkey_hex: String,
    pub pubkey_hex: String,
    pub pattern_idx: usize,
    pub tid: u32,
    pub batch_step: u64,
    pub j_offset: i32,
    pub parity: u8,
}

/// Reconstruct and independently verify a candidate hit reported by the GPU.
pub fn reconstruct_and_verify(
    base_key: &SecretKey,
    network: Network,
    tid: u32,
    batch_step: u64,
    j_offset: i32,
    parity: u8,
    pattern_idx: usize,
) -> Result<VerifiedMatch, String> {
    if parity != 2 && parity != 3 {
        return Err(format!("Invalid parity byte from GPU: {parity}"));
    }
    let secp = Secp256k1::new();

    // k_center = base_key + tid * THREAD_STRIDE + batch_step * STEP_SCALAR (mod n)
    let tid_offset = (tid as u128) * THREAD_STRIDE;
    let sk_after_tid = if tid_offset == 0 {
        *base_key
    } else {
        base_key
            .add_tweak(&scalar_from_u128(tid_offset))
            .map_err(|e| format!("tid scalar tweak failed: {e}"))?
    };

    let batch_offset = (batch_step as u128) * (STEP_SCALAR as u128);
    let sk_center = if batch_offset == 0 {
        sk_after_tid
    } else {
        sk_after_tid
            .add_tweak(&scalar_from_u128(batch_offset))
            .map_err(|e| format!("batch scalar tweak failed: {e}"))?
    };

    let sk_cand = secret_key_add_i128(&sk_center, j_offset as i128)
        .ok_or_else(|| "Candidate scalar landed on zero".to_string())?;

    let pk_cand = PublicKey::from_secret_key(&secp, &sk_cand);
    let comp = pk_cand.serialize();

    // If parity doesn't match, negate private key (n - k gives same X, opposite Y parity!)
    let final_sk = if comp[0] == parity {
        sk_cand
    } else {
        let neg = sk_cand.negate();
        let neg_pk = PublicKey::from_secret_key(&secp, &neg);
        let neg_comp = neg_pk.serialize();
        if neg_comp[0] != parity {
            return Err("Parity mismatch even after scalar negation".to_string());
        }
        neg
    };

    let priv_key = PrivateKey::new(final_sk, network);
    let compressed_pk = CompressedPublicKey::from_private_key(&secp, &priv_key)
        .map_err(|e| format!("CompressedPublicKey error: {e}"))?;
    let address = Address::p2wpkh(&compressed_pk, network);

    Ok(VerifiedMatch {
        address: address.to_string(),
        wif: priv_key.to_wif(),
        privkey_hex: hex::encode(final_sk.secret_bytes()),
        pubkey_hex: hex::encode(compressed_pk.to_bytes()),
        pattern_idx,
        tid,
        batch_step,
        j_offset,
        parity,
    })
}

/// BIP-173 Bech32 polymod single step.
pub fn bech32_polymod_step(chk: u32, val: u8) -> u32 {
    const GEN: [u32; 5] = [
        0x3b6a_57b2,
        0x2650_8e6d,
        0x1ea1_19fa,
        0x3d42_33dd,
        0x2a14_62b3,
    ];
    let b = chk >> 25;
    let mut c = ((chk & 0x01ff_ffff) << 5) ^ (val as u32);
    for (i, &g) in GEN.iter().enumerate() {
        if (b >> i) & 1 != 0 {
            c ^= g;
        }
    }
    c
}

/// Compute the Bech32 polymod state right after processing `hrp_expand(hrp)`
/// and witness version `0` (for P2WPKH SegWit v0).
pub fn bech32_init_state(hrp: &str) -> u32 {
    let mut chk = 1u32;
    for b in hrp.bytes() {
        chk = bech32_polymod_step(chk, b >> 5);
    }
    chk = bech32_polymod_step(chk, 0);
    for b in hrp.bytes() {
        chk = bech32_polymod_step(chk, b & 31);
    }
    // Witness version 0 ('q' = symbol 0)
    chk = bech32_polymod_step(chk, 0);
    chk
}

/// Human-readable part for a Bitcoin network.
pub fn network_hrp(network: Network) -> &'static str {
    match network {
        Network::Bitcoin => "bc",
        Network::Testnet | Network::Testnet4 | Network::Signet => "tb",
        Network::Regtest => "bcrt",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fe_roundtrip() {
        let mut bytes = [0u8; 32];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(17).wrapping_add(3);
        }
        let fe = Fe::from_be_bytes(&bytes);
        assert_eq!(fe.to_be_bytes(), bytes);
    }

    #[test]
    fn test_bech32_init_matches_known_address() {
        // Verify our polymod + init state produces the exact checksum of a real bitcoin::Address::p2wpkh
        let secp = Secp256k1::new();
        let sk = secret_key_from_hex("1").unwrap();
        let pk = PrivateKey::new(sk, Network::Bitcoin);
        let cpk = CompressedPublicKey::from_private_key(&secp, &pk).unwrap();
        let addr = Address::p2wpkh(&cpk, Network::Bitcoin).to_string();
        assert!(addr.starts_with("bc1q"));
        assert_eq!(addr.len(), 42);

        const CHARSET: &[u8] = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";
        let mut chk = bech32_init_state("bc");
        // Feed the 32 data chars (indices 4..36)
        for ch in addr.as_bytes()[4..36].iter() {
            let sym = CHARSET.iter().position(|c| c == ch).unwrap() as u8;
            chk = bech32_polymod_step(chk, sym);
        }
        for _ in 0..6 {
            chk = bech32_polymod_step(chk, 0);
        }
        let polymod = chk ^ 1;
        let mut cs = String::new();
        for j in 0..6 {
            let sym = ((polymod >> (5 * (5 - j))) & 31) as usize;
            cs.push(CHARSET[sym] as char);
        }
        assert_eq!(&addr[36..42], cs);
    }

    #[test]
    fn test_reconstruct_parity_negation() {
        let sk = secret_key_from_hex("1234567890abcdef").unwrap();
        let m2 = reconstruct_and_verify(&sk, Network::Bitcoin, 0, 0, 0, 2, 0).unwrap();
        let m3 = reconstruct_and_verify(&sk, Network::Bitcoin, 0, 0, 0, 3, 0).unwrap();
        // Same X coordinate, opposite parity bytes, different P2WPKH addresses!
        assert_eq!(&m2.pubkey_hex[2..], &m3.pubkey_hex[2..]);
        assert!(m2.pubkey_hex.starts_with("02"));
        assert!(m3.pubkey_hex.starts_with("03"));
        assert_ne!(m2.address, m3.address);
    }
}
