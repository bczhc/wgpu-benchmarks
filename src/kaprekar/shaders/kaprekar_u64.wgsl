// Kaprekar number search WGSL compute shader (64-bit fast path for x < 2^32, SHADER_INT64)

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

@group(0) @binding(0) var<uniform> params: BatchParams;
@group(0) @binding(1) var<storage, read> div_table: array<DivEntry>;
@group(0) @binding(2) var<storage, read_write> hit_buf: HitBuffer;

fn pack_u64(lo: u32, hi: u32) -> u64 {
    return u64(lo) | (u64(hi) << 32u);
}

fn record_hit(x: u64) {
    let idx = atomicAdd(&hit_buf.count, 1u);
    if (idx < MAX_GPU_HITS) {
        hit_buf.hits[idx] = HitRaw(u32(x & 0xFFFFFFFFlu), u32(x >> 32u));
    }
}

@compute @workgroup_size(256)
fn search_u64(@builtin(global_invocation_id) gid: vec3<u32>) {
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
    let n0 = x0 * (x0 - 1lu);
    let n1 = n0 + (x0 << 1u);
    let d0 = k_start * 162lu + 72lu;
    let d1 = d0 + 18lu;

    let i_min = params.i_min;
    let i_max = params.i_max;

    for (var i: u32 = i_min; i <= i_max; i = i + 1u) {
        let e = div_table[i];
        let inv = pack_u64(e.inv64_lo, e.inv64_hi);
        let bound = pack_u64(e.bound64_lo, e.bound64_hi);
        let ddq = pack_u64(e.ddq64_lo, e.ddq64_hi);

        var q0 = n0 * inv;
        var dq0 = d0 * inv;
        var q1 = n1 * inv;
        var dq1 = d1 * inv;

        for (var s: u32 = 0u; s < my_iters; s = s + 1u) {
            let m = select(q1, q0, q0 < q1);
            if (m <= bound) {
                let cur_x0 = x0 + u64(s) * 9lu;
                if (q0 <= bound) {
                    record_hit(cur_x0);
                }
                if (q1 <= bound) {
                    record_hit(cur_x0 + 1lu);
                }
            }
            q0 = q0 + dq0;
            dq0 = dq0 + ddq;
            q1 = q1 + dq1;
            dq1 = dq1 + ddq;
        }
    }
}
