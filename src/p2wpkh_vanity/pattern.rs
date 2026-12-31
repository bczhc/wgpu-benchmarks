use bytemuck::{Pod, Zeroable};

pub const BECH32_CHARSET: &str = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";
pub const MAX_GPU_PATTERNS: usize = 32;

/// Matching position mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MatchMode {
    /// Match anywhere in the full Bech32 address (default).
    Substring,
    /// Match right after `<hrp>1q` (or from index 0 if pattern starts with `<hrp>1`).
    Prefix,
    /// Match at the end of the Bech32 address (checksum suffix).
    Suffix,
}

/// GPU pattern descriptor (matches WGSL `PatternSpec`, 32 bytes).
///
/// The GPU streams 39 5-bit Bech32 symbols `sym[0..39]`:
///   - `sym[0] = 0` (`'q'`, witness version 0)
///   - `sym[1..33]` = 32 data symbols (20-byte HASH160)
///   - `sym[33..39]` = 6 checksum symbols
///
/// Rolling 60-bit window:
///   - `win_lo` (30 bits): most recent 6 symbols (newest in bits 0..5)
///   - `win_hi` (30 bits): preceding 6 symbols (older)
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuPatternSpec {
    pub pat_lo: u32,
    pub pat_hi: u32,
    pub mask_lo: u32,
    pub mask_hi: u32,
    pub min_end_sym: u32,
    pub max_end_sym: u32,
    pub orig_pattern_idx: u32,
    pub _pad: u32,
}

/// Compiled user pattern with both GPU specs and exact CPU matcher.
#[derive(Clone, Debug)]
pub struct CompiledPattern {
    pub raw: String,
    pub normalized: String,
    pub mode: MatchMode,
    pub hrp: String,
    pub valid_starts: Vec<usize>,
    pub gpu_specs: Vec<GpuPatternSpec>,
    /// Expected number of random keys per match (approximate).
    pub expected_keys: f64,
}

pub fn bech32_char_to_sym(ch: char) -> Option<u8> {
    BECH32_CHARSET.find(ch).map(|idx| idx as u8)
}

impl CompiledPattern {
    pub fn compile(raw: &str, mode: MatchMode, hrp: &str, orig_pattern_idx: u32) -> Result<Self, String> {
        let normalized = raw.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return Err("Pattern cannot be empty".to_string());
        }

        let fixed_prefix = format!("{hrp}1");
        let p_len = fixed_prefix.len(); // 3 for "bc1"/"tb1", 5 for "bcrt1"
        let total_len = p_len + 39; // 42 for mainnet/testnet, 44 for regtest

        let pat_chars: Vec<char> = normalized.chars().collect();
        if pat_chars.len() > total_len {
            return Err(format!(
                "Pattern '{raw}' length ({}) exceeds P2WPKH address length ({total_len})",
                pat_chars.len()
            ));
        }

        // Quick character sanity check for clear user diagnostics
        for &ch in &pat_chars {
            if ch != '?' && bech32_char_to_sym(ch).is_none() && !fixed_prefix.contains(ch) {
                return Err(format!(
                    "Invalid character '{ch}' in pattern '{raw}'. Valid Bech32 data characters are: {BECH32_CHARSET} (plus '?' wildcard; '{fixed_prefix}' only allowed at the start)."
                ));
            }
        }

        // Determine candidate start indices based on mode
        let candidate_starts: Vec<usize> = match mode {
            MatchMode::Substring => (0..=(total_len - pat_chars.len())).collect(),
            MatchMode::Prefix => {
                if normalized.starts_with(&fixed_prefix) {
                    vec![0]
                } else {
                    let start = p_len + 1; // right after "<hrp>1q"
                    if start + pat_chars.len() > total_len {
                        return Err(format!(
                            "Prefix pattern '{raw}' is too long after '{fixed_prefix}q' (max {} chars)",
                            total_len - start
                        ));
                    }
                    vec![start]
                }
            }
            MatchMode::Suffix => vec![total_len - pat_chars.len()],
        };

        let fixed_bytes = fixed_prefix.as_bytes();
        let mut valid_starts = Vec::new();
        for &start in &candidate_starts {
            if Self::is_start_possible(&pat_chars, start, fixed_bytes, p_len) {
                valid_starts.push(start);
            }
        }

        if valid_starts.is_empty() {
            return Err(format!(
                "Pattern '{raw}' cannot match any {fixed_prefix}q... P2WPKH address in {mode:?} mode. Note: '1', 'b', 'i', 'o' are not in the Bech32 data charset ({BECH32_CHARSET})."
            ));
        }

        // Calculate expected keys (difficulty)
        let mut prob_sum = 0.0f64;
        for &start in &valid_starts {
            let mut free_chars = 0i32;
            for (k, &ch) in pat_chars.iter().enumerate() {
                let addr_pos = start + k;
                if addr_pos > p_len && ch != '?' {
                    free_chars += 1;
                }
            }
            prob_sum += 32.0f64.powi(-free_chars);
        }
        let expected_keys = if prob_sum >= 1.0 { 1.0 } else { 1.0 / prob_sum };

        // Build GPU PatternSpec(s):
        // 1. Any valid start < p_len gets its own spec (after stripping the fixed_prefix overlap).
        // 2. All valid starts >= p_len form a single contiguous range [min_s, max_s] (because
        //    for start >= p_len, every char is checked against sym[0..39]; note start == p_len
        //    requires pat[0] in {'q', '?'}, which is already adjacent to p_len + 1!).
        let mut gpu_specs = Vec::new();
        let mut prefix_starts = Vec::new();
        let mut sym_starts = Vec::new();
        for &s in &valid_starts {
            if s < p_len {
                prefix_starts.push(s);
            } else {
                sym_starts.push(s);
            }
        }

        for &s in &prefix_starts {
            let skip = p_len - s; // chars covered by fixed_prefix
            let rem = &pat_chars[skip..];
            gpu_specs.push(Self::encode_sym_spec(rem, 0, 0, orig_pattern_idx));
        }

        if !sym_starts.is_empty() {
            // Group into contiguous runs (normally just 1 run!)
            let mut run_start = sym_starts[0];
            let mut run_prev = sym_starts[0];
            for &s in &sym_starts[1..] {
                if s == run_prev + 1 {
                    run_prev = s;
                } else {
                    gpu_specs.push(Self::encode_sym_spec(
                        &pat_chars,
                        run_start - p_len,
                        run_prev - p_len,
                        orig_pattern_idx,
                    ));
                    run_start = s;
                    run_prev = s;
                }
            }
            gpu_specs.push(Self::encode_sym_spec(
                &pat_chars,
                run_start - p_len,
                run_prev - p_len,
                orig_pattern_idx,
            ));
        }

        Ok(Self {
            raw: raw.to_string(),
            normalized,
            mode,
            hrp: hrp.to_string(),
            valid_starts,
            gpu_specs,
            expected_keys,
        })
    }

    fn is_start_possible(pat: &[char], start: usize, fixed_bytes: &[u8], p_len: usize) -> bool {
        for (k, &ch) in pat.iter().enumerate() {
            if ch == '?' {
                continue;
            }
            let pos = start + k;
            if pos < p_len {
                if ch as u8 != fixed_bytes[pos] {
                    return false;
                }
            } else if pos == p_len {
                if ch != 'q' {
                    return false;
                }
            } else if bech32_char_to_sym(ch).is_none() {
                return false;
            }
        }
        true
    }

    /// Encode a symbol-space pattern `rem` (characters in `sym[0..39]`) starting at
    /// symbol positions `min_start_sym..=max_start_sym` into a 60-bit rolling-window `GpuPatternSpec`.
    fn encode_sym_spec(
        rem: &[char],
        min_start_sym: usize,
        max_start_sym: usize,
        orig_pattern_idx: u32,
    ) -> GpuPatternSpec {
        if rem.is_empty() {
            // Pattern was entirely inside fixed_prefix (e.g. "bc1"): matches every address at sym 0!
            return GpuPatternSpec {
                pat_lo: 0,
                pat_hi: 0,
                mask_lo: 0,
                mask_hi: 0,
                min_end_sym: 0,
                max_end_sym: 0,
                orig_pattern_idx,
                _pad: 0,
            };
        }

        // If rem.len() <= 12, encode all chars exactly.
        // If rem.len() > 12, pick the 12-char slice with the maximum number of non-wildcard chars
        // as an exact GPU pre-filter (CPU always checks the full pattern!).
        let (slice_off, slice) = if rem.len() <= 12 {
            (0usize, rem)
        } else {
            let mut best_off = 0usize;
            let mut best_score = 0usize;
            for off in 0..=(rem.len() - 12) {
                let score = rem[off..off + 12].iter().filter(|&&c| c != '?').count();
                if score > best_score {
                    best_score = score;
                    best_off = off;
                }
            }
            (best_off, &rem[best_off..best_off + 12])
        };

        let mut pat_lo = 0u32;
        let mut pat_hi = 0u32;
        let mut mask_lo = 0u32;
        let mut mask_hi = 0u32;

        // Rolling window convention:
        //   Newest char (last char of `slice`) is at bits 0..5 of `win_lo`.
        //   `slice[len - 1 - i]` for i in 0..6 -> `win_lo` bits `(5*i)..(5*i+5)`.
        //   `slice[len - 1 - i]` for i in 6..12 -> `win_hi` bits `(5*(i-6))..(5*(i-6)+5)`.
        let len = slice.len();
        for (idx, &ch) in slice.iter().enumerate() {
            let rev = len - 1 - idx; // 0 = newest
            if ch == '?' {
                continue;
            }
            let sym = bech32_char_to_sym(ch).expect("validated bech32 char") as u32;
            if rev < 6 {
                let shift = rev * 5;
                pat_lo |= sym << shift;
                mask_lo |= 0x1Fu32 << shift;
            } else {
                let shift = (rev - 6) * 5;
                pat_hi |= sym << shift;
                mask_hi |= 0x1Fu32 << shift;
            }
        }

        let min_end_sym = (min_start_sym + slice_off + len - 1) as u32;
        let max_end_sym = (max_start_sym + slice_off + len - 1) as u32;

        GpuPatternSpec {
            pat_lo,
            pat_hi,
            mask_lo,
            mask_hi,
            min_end_sym,
            max_end_sym,
            orig_pattern_idx,
            _pad: 0,
        }
    }

    /// Exact CPU match check against a full lowercase Bech32 address.
    pub fn matches_address(&self, addr: &str) -> bool {
        let addr_chars: Vec<char> = addr.chars().collect();
        let pat_chars: Vec<char> = self.normalized.chars().collect();
        for &start in &self.valid_starts {
            if start + pat_chars.len() > addr_chars.len() {
                continue;
            }
            let ok = pat_chars
                .iter()
                .enumerate()
                .all(|(k, &pc)| pc == '?' || addr_chars[start + k] == pc);
            if ok {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_substring_example_from_user() {
        let addr = "bc1q9m040000000txdgzc6v77wxnl7vm4gelyg94hn";
        let pat = CompiledPattern::compile("0000000", MatchMode::Substring, "bc", 0).unwrap();
        assert!(pat.matches_address(addr));
        assert_eq!(pat.gpu_specs.len(), 1);
        let spec = pat.gpu_specs[0];
        // start in 4..=35 -> start_sym in 1..=32 -> end_sym in 7..=38
        assert_eq!(spec.min_end_sym, 7);
        assert_eq!(spec.max_end_sym, 38);
    }

    #[test]
    fn test_prefix_and_suffix_and_wildcards() {
        let addr = "bc1q9m040000000txdgzc6v77wxnl7vm4gelyg94hn";
        let p1 = CompiledPattern::compile("9m04", MatchMode::Prefix, "bc", 0).unwrap();
        assert!(p1.matches_address(addr));
        let p2 = CompiledPattern::compile("bc1q9m04", MatchMode::Prefix, "bc", 0).unwrap();
        assert!(p2.matches_address(addr));
        let p3 = CompiledPattern::compile("g94hn", MatchMode::Suffix, "bc", 0).unwrap();
        assert!(p3.matches_address(addr));
        let p4 = CompiledPattern::compile("9m?40000", MatchMode::Substring, "bc", 0).unwrap();
        assert!(p4.matches_address(addr));
        let p5 = CompiledPattern::compile("q9m04", MatchMode::Substring, "bc", 0).unwrap();
        assert!(p5.matches_address(addr));
        // Long pattern > 12 chars
        let p6 = CompiledPattern::compile("9m040000000txdgzc6v77", MatchMode::Substring, "bc", 0).unwrap();
        assert!(p6.matches_address(addr));
    }

    #[test]
    fn test_invalid_chars_rejected() {
        assert!(CompiledPattern::compile("satoshi", MatchMode::Substring, "bc", 0).is_err());
        assert!(CompiledPattern::compile("1000", MatchMode::Substring, "bc", 0).is_err());
        assert!(CompiledPattern::compile("b000", MatchMode::Substring, "bc", 0).is_err());
    }

    #[test]
    fn test_rolling_window_simulation() {
        // Simulate exact GPU rolling window on user's example address
        let addr = "bc1q9m040000000txdgzc6v77wxnl7vm4gelyg94hn";
        let syms: Vec<u32> = addr[3..]
            .chars()
            .map(|c| bech32_char_to_sym(c).unwrap() as u32)
            .collect();
        assert_eq!(syms.len(), 39);

        for (pat_str, mode, expected) in [
            ("0000000", MatchMode::Substring, true),
            ("bc1q9m04", MatchMode::Substring, true),
            ("q9m04", MatchMode::Substring, true),
            ("g94hn", MatchMode::Suffix, true),
            ("9m04", MatchMode::Prefix, true),
            ("txd?zc6v", MatchMode::Substring, true),
            ("00000000", MatchMode::Substring, false),
            ("9m040000000txdgz", MatchMode::Substring, true),
        ] {
            let compiled = CompiledPattern::compile(pat_str, mode, "bc", 0).unwrap();
            let mut gpu_hit = false;
            let mut win_lo = 0u32;
            let mut win_hi = 0u32;
            for (pos, &s) in syms.iter().enumerate() {
                win_hi = ((win_hi << 5) | (win_lo >> 25)) & 0x3FFF_FFFF;
                win_lo = ((win_lo << 5) | s) & 0x3FFF_FFFF;
                for spec in &compiled.gpu_specs {
                    if (pos as u32) >= spec.min_end_sym && (pos as u32) <= spec.max_end_sym {
                        if ((win_lo ^ spec.pat_lo) & spec.mask_lo) == 0
                            && ((win_hi ^ spec.pat_hi) & spec.mask_hi) == 0
                        {
                            gpu_hit = true;
                        }
                    }
                }
            }
            assert_eq!(gpu_hit, expected, "Failed GPU simulation for {pat_str} ({mode:?})");
        }
    }
}
