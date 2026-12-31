// Main P2WPKH vanity search compute shader.
// Concatenated after secp256k1(_u64).wgsl and hash_bech32.wgsl.
//
// Uses Montgomery's batch modular inversion over BATCH_M + 1 = 65 denominators
// stored in a coalesced SoA global storage buffer (zero per-thread local array spills!):
// - Center point P: tests 02||x and 03||x (2 keys)
// - P + j*G and P - j*G for j = 1..=64: share dx = x_j - x_p, tests 02/03 for both (4 * 64 = 256 keys)
// - Total: 258 keys per thread per batch inversion!
// - Advances P <- P + 129*G using the 65th denominator in the same batch inversion.

const BATCH_M: u32 = 64u;
const MAX_HITS: u32 = 256u;
const MAX_PATTERNS: u32 = 32u;

struct PatternSpec {
    pat_lo: u32,
    pat_hi: u32,
    mask_lo: u32,
    mask_hi: u32,
    min_end_sym: u32,
    max_end_sym: u32,
    orig_pattern_idx: u32,
    _pad: u32,
}

struct SearchParams {
    batch_start_lo: u32,
    batch_start_hi: u32,
    num_threads: u32,
    steps_per_dispatch: u32,
    bech32_init: u32,
    num_patterns: u32,
    need_checksum: u32,
    _pad1: u32,
    patterns: array<PatternSpec, 32>,
}

struct Hit {
    tid: u32,
    batch_step_lo: u32,
    batch_step_hi: u32,
    j_offset: i32,
    parity: u32,
    pattern_idx: u32,
    end_sym: u32,
    _pad: u32,
}

struct ResultBuffer {
    count: atomic<u32>,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    hits: array<Hit, 256>,
}

@group(0) @binding(0) var<uniform> params: SearchParams;
@group(0) @binding(1) var<storage, read> g_table: array<AffinePoint>;
@group(0) @binding(2) var<storage, read_write> points: array<AffinePoint>;
@group(0) @binding(3) var<storage, read_write> results: ResultBuffer;
@group(0) @binding(4) var<storage, read_write> scratch_prods: array<Fe>;

fn record_hit(
    tid: u32,
    step_lo: u32,
    step_hi: u32,
    j_offset: i32,
    parity: u32,
    pattern_idx: u32,
    end_sym: u32,
) {
    let idx = atomicAdd(&results.count, 1u);
    if (idx < MAX_HITS) {
        results.hits[idx] = Hit(tid, step_lo, step_hi, j_offset, parity, pattern_idx, end_sym, 0u);
    }
}

fn check_single_sym(
    pos: u32,
    win_lo: u32,
    win_hi: u32,
    pat_lo: u32,
    pat_hi: u32,
    mask_lo: u32,
    mask_hi: u32,
    min_pos: u32,
    max_pos: u32,
    orig_idx: u32,
    tid: u32,
    step_lo: u32,
    step_hi: u32,
    j_offset: i32,
    parity: u32,
) {
    if (((win_lo ^ pat_lo) & mask_lo) == 0u) {
        if (((win_hi ^ pat_hi) & mask_hi) == 0u && pos >= min_pos && pos <= max_pos) {
            record_hit(tid, step_lo, step_hi, j_offset, parity, orig_idx, pos);
        }
    }
}

fn check_multi_sym(
    pos: u32,
    win_lo: u32,
    win_hi: u32,
    tid: u32,
    step_lo: u32,
    step_hi: u32,
    j_offset: i32,
    parity: u32,
) {
    let np = params.num_patterns;
    for (var pi = 0u; pi < np; pi++) {
        let pat = params.patterns[pi];
        if (((win_lo ^ pat.pat_lo) & pat.mask_lo) == 0u) {
            if (((win_hi ^ pat.pat_hi) & pat.mask_hi) == 0u &&
                pos >= pat.min_end_sym && pos <= pat.max_end_sym) {
                record_hit(tid, step_lo, step_hi, j_offset, parity, pat.orig_pattern_idx, pos);
            }
        }
    }
}

fn check_x_both_parities(
    x: Fe,
    tid: u32,
    step_lo: u32,
    step_hi: u32,
    j_offset: i32,
) {
    let single = params.num_patterns == 1u;
    let need_cs = params.need_checksum != 0u;
    let p0 = params.patterns[0];
    let pat_lo = p0.pat_lo;
    let pat_hi = p0.pat_hi;
    let mask_lo = p0.mask_lo;
    let mask_hi = p0.mask_hi;
    let min_pos = p0.min_end_sym;
    let max_pos = p0.max_end_sym;
    let orig_idx = p0.orig_pattern_idx;

    for (var parity = 2u; parity <= 3u; parity++) {
        let h160 = pubkey_to_hash160_be(x, parity);
        let b0 = h160.h[0];
        let b1 = h160.h[1];
        let b2 = h160.h[2];
        let b3 = h160.h[3];
        let b4 = h160.h[4];

        let d0  = (b0 >> 27u) & 31u;
        let d1  = (b0 >> 22u) & 31u;
        let d2  = (b0 >> 17u) & 31u;
        let d3  = (b0 >> 12u) & 31u;
        let d4  = (b0 >>  7u) & 31u;
        let d5  = (b0 >>  2u) & 31u;
        let d6  = ((b0 & 3u) << 3u) | (b1 >> 29u);
        let d7  = (b1 >> 24u) & 31u;
        let d8  = (b1 >> 19u) & 31u;
        let d9  = (b1 >> 14u) & 31u;
        let d10 = (b1 >>  9u) & 31u;
        let d11 = (b1 >>  4u) & 31u;
        let d12 = ((b1 & 15u) << 1u) | (b2 >> 31u);
        let d13 = (b2 >> 26u) & 31u;
        let d14 = (b2 >> 21u) & 31u;
        let d15 = (b2 >> 16u) & 31u;
        let d16 = (b2 >> 11u) & 31u;
        let d17 = (b2 >>  6u) & 31u;
        let d18 = (b2 >>  1u) & 31u;
        let d19 = ((b2 & 1u) << 4u) | (b3 >> 28u);
        let d20 = (b3 >> 23u) & 31u;
        let d21 = (b3 >> 18u) & 31u;
        let d22 = (b3 >> 13u) & 31u;
        let d23 = (b3 >>  8u) & 31u;
        let d24 = (b3 >>  3u) & 31u;
        let d25 = ((b3 & 7u) << 2u) | (b4 >> 30u);
        let d26 = (b4 >> 25u) & 31u;
        let d27 = (b4 >> 20u) & 31u;
        let d28 = (b4 >> 15u) & 31u;
        let d29 = (b4 >> 10u) & 31u;
        let d30 = (b4 >>  5u) & 31u;
        let d31 = b4 & 31u;

        var win_lo: u32 = 0u;
        var win_hi: u32 = 0u;

        if (single) {
            check_single_sym(0u,  win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d0;  check_single_sym(1u,  win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d1;  check_single_sym(2u,  win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d2;  check_single_sym(3u,  win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d3;  check_single_sym(4u,  win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d4;  check_single_sym(5u,  win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d5;  check_single_sym(6u,  win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d6;  check_single_sym(7u,  win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d7;  check_single_sym(8u,  win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d8;  check_single_sym(9u,  win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d9;  check_single_sym(10u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d10; check_single_sym(11u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d11; check_single_sym(12u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d12; check_single_sym(13u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d13; check_single_sym(14u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d14; check_single_sym(15u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d15; check_single_sym(16u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d16; check_single_sym(17u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d17; check_single_sym(18u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d18; check_single_sym(19u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d19; check_single_sym(20u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d20; check_single_sym(21u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d21; check_single_sym(22u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d22; check_single_sym(23u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d23; check_single_sym(24u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d24; check_single_sym(25u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d25; check_single_sym(26u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d26; check_single_sym(27u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d27; check_single_sym(28u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d28; check_single_sym(29u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d29; check_single_sym(30u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d30; check_single_sym(31u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d31; check_single_sym(32u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);

            if (need_cs) {
                var chk = params.bech32_init;
                chk = polymod_step(chk, d0);  chk = polymod_step(chk, d1);
                chk = polymod_step(chk, d2);  chk = polymod_step(chk, d3);
                chk = polymod_step(chk, d4);  chk = polymod_step(chk, d5);
                chk = polymod_step(chk, d6);  chk = polymod_step(chk, d7);
                chk = polymod_step(chk, d8);  chk = polymod_step(chk, d9);
                chk = polymod_step(chk, d10); chk = polymod_step(chk, d11);
                chk = polymod_step(chk, d12); chk = polymod_step(chk, d13);
                chk = polymod_step(chk, d14); chk = polymod_step(chk, d15);
                chk = polymod_step(chk, d16); chk = polymod_step(chk, d17);
                chk = polymod_step(chk, d18); chk = polymod_step(chk, d19);
                chk = polymod_step(chk, d20); chk = polymod_step(chk, d21);
                chk = polymod_step(chk, d22); chk = polymod_step(chk, d23);
                chk = polymod_step(chk, d24); chk = polymod_step(chk, d25);
                chk = polymod_step(chk, d26); chk = polymod_step(chk, d27);
                chk = polymod_step(chk, d28); chk = polymod_step(chk, d29);
                chk = polymod_step(chk, d30); chk = polymod_step(chk, d31);
                chk = polymod_step(chk, 0u);  chk = polymod_step(chk, 0u);
                chk = polymod_step(chk, 0u);  chk = polymod_step(chk, 0u);
                chk = polymod_step(chk, 0u);  chk = polymod_step(chk, 0u);
                let polymod = chk ^ 1u;

                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | ((polymod >> 25u) & 31u); check_single_sym(33u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | ((polymod >> 20u) & 31u); check_single_sym(34u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | ((polymod >> 15u) & 31u); check_single_sym(35u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | ((polymod >> 10u) & 31u); check_single_sym(36u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | ((polymod >>  5u) & 31u); check_single_sym(37u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | (polymod & 31u);          check_single_sym(38u, win_lo, win_hi, pat_lo, pat_hi, mask_lo, mask_hi, min_pos, max_pos, orig_idx, tid, step_lo, step_hi, j_offset, parity);
            }
        } else {
            check_multi_sym(0u,  win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d0;  check_multi_sym(1u,  win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d1;  check_multi_sym(2u,  win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d2;  check_multi_sym(3u,  win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d3;  check_multi_sym(4u,  win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d4;  check_multi_sym(5u,  win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d5;  check_multi_sym(6u,  win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d6;  check_multi_sym(7u,  win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d7;  check_multi_sym(8u,  win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d8;  check_multi_sym(9u,  win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d9;  check_multi_sym(10u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d10; check_multi_sym(11u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d11; check_multi_sym(12u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d12; check_multi_sym(13u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d13; check_multi_sym(14u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d14; check_multi_sym(15u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d15; check_multi_sym(16u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d16; check_multi_sym(17u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d17; check_multi_sym(18u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d18; check_multi_sym(19u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d19; check_multi_sym(20u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d20; check_multi_sym(21u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d21; check_multi_sym(22u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d22; check_multi_sym(23u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d23; check_multi_sym(24u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d24; check_multi_sym(25u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d25; check_multi_sym(26u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d26; check_multi_sym(27u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d27; check_multi_sym(28u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d28; check_multi_sym(29u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d29; check_multi_sym(30u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d30; check_multi_sym(31u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | d31; check_multi_sym(32u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);

            if (need_cs) {
                var chk = params.bech32_init;
                chk = polymod_step(chk, d0);  chk = polymod_step(chk, d1);
                chk = polymod_step(chk, d2);  chk = polymod_step(chk, d3);
                chk = polymod_step(chk, d4);  chk = polymod_step(chk, d5);
                chk = polymod_step(chk, d6);  chk = polymod_step(chk, d7);
                chk = polymod_step(chk, d8);  chk = polymod_step(chk, d9);
                chk = polymod_step(chk, d10); chk = polymod_step(chk, d11);
                chk = polymod_step(chk, d12); chk = polymod_step(chk, d13);
                chk = polymod_step(chk, d14); chk = polymod_step(chk, d15);
                chk = polymod_step(chk, d16); chk = polymod_step(chk, d17);
                chk = polymod_step(chk, d18); chk = polymod_step(chk, d19);
                chk = polymod_step(chk, d20); chk = polymod_step(chk, d21);
                chk = polymod_step(chk, d22); chk = polymod_step(chk, d23);
                chk = polymod_step(chk, d24); chk = polymod_step(chk, d25);
                chk = polymod_step(chk, d26); chk = polymod_step(chk, d27);
                chk = polymod_step(chk, d28); chk = polymod_step(chk, d29);
                chk = polymod_step(chk, d30); chk = polymod_step(chk, d31);
                chk = polymod_step(chk, 0u);  chk = polymod_step(chk, 0u);
                chk = polymod_step(chk, 0u);  chk = polymod_step(chk, 0u);
                chk = polymod_step(chk, 0u);  chk = polymod_step(chk, 0u);
                let polymod = chk ^ 1u;

                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | ((polymod >> 25u) & 31u); check_multi_sym(33u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | ((polymod >> 20u) & 31u); check_multi_sym(34u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | ((polymod >> 15u) & 31u); check_multi_sym(35u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | ((polymod >> 10u) & 31u); check_multi_sym(36u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | ((polymod >>  5u) & 31u); check_multi_sym(37u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
                win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u); win_lo = (win_lo << 5u) | (polymod & 31u);          check_multi_sym(38u, win_lo, win_hi, tid, step_lo, step_hi, j_offset, parity);
            }
        }
    }
}

fn affine_double(p: AffinePoint) -> AffinePoint {
    let xx = fe_sqr(p.x);
    let num = fe_add(fe_add(xx, xx), xx);
    let den = fe_add(p.y, p.y);
    let lam = fe_mul(num, fe_inv(den));
    let x3 = fe_sub(fe_sub(fe_sqr(lam), p.x), p.x);
    let y3 = fe_sub(fe_mul(lam, fe_sub(p.x, x3)), p.y);
    return AffinePoint(x3, y3);
}

@compute @workgroup_size(128)
fn search_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let nthreads = params.num_threads;
    if (tid >= nthreads) {
        return;
    }

    var p = points[tid];

    for (var s = 0u; s < params.steps_per_dispatch; s++) {
        let step_lo = params.batch_start_lo + s;
        let step_hi = params.batch_start_hi + select(0u, 1u, step_lo < params.batch_start_lo);

        // 1. Check center point P itself (±k)
        check_x_both_parities(p.x, tid, step_lo, step_hi, 0);

        // 2. Montgomery batch inversion forward pass (i = 0..=64) in coalesced SoA scratch buffer
        var zero_mask_lo: u32 = 0u;
        var zero_mask_hi: u32 = 0u;
        var step_dx_zero: bool = false;
        var acc = fe_one();

        for (var i = 0u; i <= BATCH_M; i++) {
            let dx = fe_sub(g_table[i].x, p.x);
            var safe_dx = dx;
            if (fe_is_zero(dx)) {
                safe_dx = fe_one();
                if (i < 32u) {
                    zero_mask_lo |= (1u << i);
                } else if (i < 64u) {
                    zero_mask_hi |= (1u << (i - 32u));
                } else {
                    step_dx_zero = true;
                }
            }
            if (i == 0u) {
                acc = safe_dx;
            } else {
                acc = fe_mul(acc, safe_dx);
            }
            scratch_prods[i * nthreads + tid] = acc;
        }

        // 3. Single modular inversion for all 65 denominators!
        var inv = fe_inv(acc);

        // 4. Advance P <- P + (2*M + 1)*G using i = BATCH_M
        var next_p: AffinePoint;
        {
            let step_g = g_table[BATCH_M];
            let prev_prod = scratch_prods[(BATCH_M - 1u) * nthreads + tid];
            let inv_dx = fe_mul(inv, prev_prod);
            let dx_step = fe_sub(step_g.x, p.x);
            var safe_dx_step = dx_step;
            if (step_dx_zero) {
                safe_dx_step = fe_one();
            }
            inv = fe_mul(inv, safe_dx_step);

            if (!step_dx_zero) {
                let lam = fe_mul(fe_sub(step_g.y, p.y), inv_dx);
                let nx = fe_sub(fe_sub(fe_sqr(lam), p.x), step_g.x);
                let ny = fe_sub(fe_mul(lam, fe_sub(p.x, nx)), p.y);
                next_p = AffinePoint(nx, ny);
            } else if (fe_eq(p.y, step_g.y)) {
                next_p = affine_double(p);
            } else {
                next_p = AffinePoint(fe_zero(), fe_zero());
            }
        }

        // 5. Backward pass for i = BATCH_M - 1 down to 0 (j = i + 1 in 1..=64)
        for (var rev = 0u; rev < BATCH_M; rev++) {
            let i = (BATCH_M - 1u) - rev;
            let g = g_table[i];
            var is_zero: bool;
            if (i < 32u) {
                is_zero = ((zero_mask_lo >> i) & 1u) != 0u;
            } else {
                is_zero = ((zero_mask_hi >> (i - 32u)) & 1u) != 0u;
            }

            var inv_dx: Fe;
            if (i == 0u) {
                inv_dx = inv;
            } else {
                let prev_prod = scratch_prods[(i - 1u) * nthreads + tid];
                inv_dx = fe_mul(inv, prev_prod);
                let dx = fe_sub(g.x, p.x);
                var safe_dx = dx;
                if (is_zero) {
                    safe_dx = fe_one();
                }
                inv = fe_mul(inv, safe_dx);
            }

            if (!is_zero) {
                let j_i32 = i32(i + 1u);
                for (var side = 0u; side < 2u; side++) {
                    var dy: Fe;
                    var j_off: i32;
                    if (side == 0u) {
                        dy = fe_sub(g.y, p.y);
                        j_off = j_i32;
                    } else {
                        dy = fe_add(g.y, p.y);
                        j_off = -j_i32;
                    }
                    let lam = fe_mul(dy, inv_dx);
                    let x3 = fe_sub(fe_sub(fe_sqr(lam), p.x), g.x);
                    check_x_both_parities(x3, tid, step_lo, step_hi, j_off);
                }
            }
        }

        p = next_p;
    }

    points[tid] = p;
}
