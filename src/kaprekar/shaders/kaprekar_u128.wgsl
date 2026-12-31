// Kaprekar number search WGSL compute shader (full 128-bit path for x <= u64::MAX, SHADER_INT64)

struct BatchParams {
    k_base_lo: u32,
    k_base_hi: u32,
    k_end_lo: u32,
    k_end_hi: u32,
    iters_per_thread: u32,
    i_min: u32,
    i_max: u32,
    _pad: u32,
}

struct DivEntry {
    inv64_lo: u32,
    inv64_hi: u32,
    bound64_lo: u32,
    bound64_hi: u32,
    ddq64_lo: u32,
    ddq64_hi: u32,
    _pad0: u32,
    _pad1: u32,
    inv128_0: u32,
    inv128_1: u32,
    inv128_2: u32,
    inv128_3: u32,
    bound128_0: u32,
    bound128_1: u32,
    bound128_2: u32,
    bound128_3: u32,
    ddq128_0: u32,
    ddq128_1: u32,
    ddq128_2: u32,
    ddq128_3: u32,
}

struct HitRaw {
    x_lo: u32,
    x_hi: u32,
}

const MAX_GPU_HITS: u32 = 4096u;

struct HitBuffer {
    count: atomic<u32>,
    _pad: u32,
    hits: array<HitRaw, 4096>,
}

struct U128 {
    lo: u64,
    hi: u64,
}

@group(0) @binding(0) var<uniform> params: BatchParams;
@group(0) @binding(1) var<storage, read> div_table: array<DivEntry>;
@group(0) @binding(2) var<storage, read_write> hit_buf: HitBuffer;

fn pack_u64(lo: u32, hi: u32) -> u64 {
    return u64(lo) | (u64(hi) << 32u);
}

fn u128_add(a: U128, b: U128) -> U128 {
    let lo = a.lo + b.lo;
    let carry = select(0lu, 1lu, lo < a.lo);
    return U128(lo, a.hi + b.hi + carry);
}

fn u128_le(a: U128, b: U128) -> bool {
    return (a.hi < b.hi) || ((a.hi == b.hi) && (a.lo <= b.lo));
}

fn mul_u64_wide(a: u64, b: u64) -> U128 {
    let a0 = a & 0xFFFFFFFFlu;
    let a1 = a >> 32u;
    let b0 = b & 0xFFFFFFFFlu;
    let b1 = b >> 32u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFlu) + (p10 & 0xFFFFFFFFlu);
    let lo = (p00 & 0xFFFFFFFFlu) | (mid << 32u);
    let hi = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
    return U128(lo, hi);
}

fn u128_mul_lo(a: U128, b: U128) -> U128 {
    let p = mul_u64_wide(a.lo, b.lo);
    let hi = p.hi + a.lo * b.hi + a.hi * b.lo;
    return U128(p.lo, hi);
}

fn record_hit(x: u64) {
    let idx = atomicAdd(&hit_buf.count, 1u);
    if (idx < MAX_GPU_HITS) {
        hit_buf.hits[idx] = HitRaw(u32(x & 0xFFFFFFFFlu), u32(x >> 32u));
    }
}

@compute @workgroup_size(256)
fn search_u128(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k_base = pack_u64(params.k_base_lo, params.k_base_hi);
    let k_end = pack_u64(params.k_end_lo, params.k_end_hi);
    let iters = params.iters_per_thread;

    let k_start = k_base + u64(gid.x) * u64(iters);
    if (k_start > k_end) {
        return;
    }
    let rem = k_end - k_start + 1lu;
    let my_iters = select(iters, u32(rem), rem < u64(iters));

    let x0 = k_start * 9lu;
    let n0 = mul_u64_wide(x0, x0 - 1lu);
    let two_x0 = U128(x0 << 1u, x0 >> 63u);
    let n1 = u128_add(n0, two_x0);
    let d0 = u128_add(mul_u64_wide(k_start, 162lu), U128(72lu, 0lu));
    let d1 = u128_add(d0, U128(18lu, 0lu));

    let i_min = params.i_min;
    let i_max = params.i_max;

    for (var i: u32 = i_min; i <= i_max; i = i + 1u) {
        let e = div_table[i];
        let inv = U128(pack_u64(e.inv128_0, e.inv128_1), pack_u64(e.inv128_2, e.inv128_3));
        let bound = U128(pack_u64(e.bound128_0, e.bound128_1), pack_u64(e.bound128_2, e.bound128_3));
        let ddq = U128(pack_u64(e.ddq128_0, e.ddq128_1), pack_u64(e.ddq128_2, e.ddq128_3));

        var q0 = u128_mul_lo(n0, inv);
        var dq0 = u128_mul_lo(d0, inv);
        var q1 = u128_mul_lo(n1, inv);
        var dq1 = u128_mul_lo(d1, inv);

        for (var s: u32 = 0u; s < my_iters; s = s + 1u) {
            let min_hi = select(q1.hi, q0.hi, q0.hi < q1.hi);
            if (min_hi <= bound.hi) {
                let cur_x0 = x0 + u64(s) * 9lu;
                if (u128_le(q0, bound)) {
                    record_hit(cur_x0);
                }
                if (u128_le(q1, bound)) {
                    record_hit(cur_x0 + 1lu);
                }
            }
            q0 = u128_add(q0, dq0);
            dq0 = u128_add(dq0, ddq);
            q1 = u128_add(q1, dq1);
            dq1 = u128_add(dq1, ddq);
        }
    }
}
