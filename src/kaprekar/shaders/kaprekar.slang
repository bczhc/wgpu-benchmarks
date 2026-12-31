// Kaprekar number search GPU shaders in Slang (Vulkan SPIR-V passthrough)
//
// Mathematical basis:
//   For n = x^2 split at 10^i into part1 = floor(n / 10^i), part2 = n % 10^i:
//   part1 + part2 == x  <=>  x^2 - x = part1 * (10^i - 1)  with  x <= 10^i  and  10^i - 1 <= x(x-1).
//
// Optimizations:
//   1. Mod-9 pre-filter: x^2 == x (mod 9) => x == 0 or 1 (mod 9).
//      We iterate over k >= 1 and test pairs x0 = 9k, x1 = 9k + 1 (4.5x fewer candidates).
//   2. Granlund-Montgomery exact divisibility by odd M_i = 10^i - 1:
//      M_i | N  <=>  (N * M_i^{-1} mod 2^W) <= floor((2^W - 1) / M_i).
//   3. Quadratic finite-difference recurrence in the modular-inverse ring Z / 2^W Z:
//      N0(k) = 81k^2 - 9k  =>  dN0(k) = 162k + 72,  ddN = 162
//      N1(k) = 81k^2 + 9k  =>  dN1(k) = 162k + 90,  ddN = 162
//      Multiplying the recurrence by inv_i mod 2^W eliminates ALL multiplications and divisions
//      from the inner loop.
//   4. Slang inline SPIR-V `OpIAddCarry` (64-bit) for hardware carry-chain 128-bit addition.
//   5. 4x unrolled inner loop with 32-bit top-word `min` reduction (1 branch per 36 integers)
//      and cold-path recomputation (zero extra live registers in the hot loop).
//
// Compile with:
//   -DENTRY_U64  -> search_u64  (exact for x < 2^32, i <= 19; pure 64-bit inner loop)
//   -DENTRY_U128 -> search_u128 (exact for all x <= u64::MAX, i <= 38; 128-bit inner loop)

struct BatchParams {
    uint k_base_lo;
    uint k_base_hi;
    uint k_end_lo;
    uint k_end_hi;
    uint iters_per_thread;
    uint i_min;
    uint i_max;
    uint _pad;
};

struct DivEntry {
    uint inv64_lo;
    uint inv64_hi;
    uint bound64_lo;
    uint bound64_hi;
    uint ddq64_lo;
    uint ddq64_hi;
    uint _pad0;
    uint _pad1;
    uint inv128_0;
    uint inv128_1;
    uint inv128_2;
    uint inv128_3;
    uint bound128_0;
    uint bound128_1;
    uint bound128_2;
    uint bound128_3;
    uint ddq128_0;
    uint ddq128_1;
    uint ddq128_2;
    uint ddq128_3;
};

static const uint MAX_GPU_HITS = 4096;

[[vk::binding(0, 0)]] ConstantBuffer<BatchParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<DivEntry> div_table;
[[vk::binding(2, 0)]] RWByteAddressBuffer hit_buf;

uint64_t pack_u64(uint lo, uint hi) {
    return uint64_t(lo) | (uint64_t(hi) << 32);
}

void record_hit(uint64_t x) {
    uint idx;
    hit_buf.InterlockedAdd(0, 1u, idx);
    if (idx < MAX_GPU_HITS) {
        uint byte_offset = 8u + idx * 8u;
        hit_buf.Store2(byte_offset, uint2(uint(x & 0xFFFFFFFFULL), uint(x >> 32)));
    }
}

#ifdef ENTRY_U64

[shader("compute")]
[numthreads(256, 1, 1)]
void search_u64(uint3 gid : SV_DispatchThreadID) {
    uint64_t k_base = pack_u64(params.k_base_lo, params.k_base_hi);
    uint64_t k_end = pack_u64(params.k_end_lo, params.k_end_hi);
    uint iters = params.iters_per_thread;

    uint64_t k_start = k_base + uint64_t(gid.x) * uint64_t(iters);
    if (k_start > k_end) {
        return;
    }
    uint64_t rem = k_end - k_start + 1ULL;
    uint my_iters = (rem < uint64_t(iters)) ? uint(rem) : iters;

    uint64_t x0 = k_start * 9ULL;
    uint64_t n0 = x0 * (x0 - 1ULL);
    uint64_t n1 = n0 + (x0 << 1);
    uint64_t d0 = k_start * 162ULL + 72ULL;
    uint64_t d1 = d0 + 18ULL;

    uint i_min = params.i_min;
    uint i_max = params.i_max;
    uint unrolled_end = my_iters & ~3u;

    [loop]
    for (uint i = i_min; i <= i_max; i++) {
        DivEntry e = div_table[i];
        uint64_t inv = pack_u64(e.inv64_lo, e.inv64_hi);
        uint64_t bound = pack_u64(e.bound64_lo, e.bound64_hi);
        uint bound_hi32 = e.bound64_hi;
        uint64_t ddq = pack_u64(e.ddq64_lo, e.ddq64_hi);

        uint64_t q0 = n0 * inv;
        uint64_t dq0 = d0 * inv;
        uint64_t q1 = n1 * inv;
        uint64_t dq1 = d1 * inv;

        [loop]
        for (uint s = 0; s < unrolled_end; s += 4u) {
            uint m = min(uint(q0 >> 32), uint(q1 >> 32));
            q0 += dq0; dq0 += ddq;
            q1 += dq1; dq1 += ddq;

            m = min(m, min(uint(q0 >> 32), uint(q1 >> 32)));
            q0 += dq0; dq0 += ddq;
            q1 += dq1; dq1 += ddq;

            m = min(m, min(uint(q0 >> 32), uint(q1 >> 32)));
            q0 += dq0; dq0 += ddq;
            q1 += dq1; dq1 += ddq;

            m = min(m, min(uint(q0 >> 32), uint(q1 >> 32)));
            q0 += dq0; dq0 += ddq;
            q1 += dq1; dq1 += ddq;

            if (m <= bound_hi32) {
                [loop]
                for (uint t = 0; t < 4u; t++) {
                    uint64_t cx = x0 + uint64_t(s + t) * 9ULL;
                    if ((cx * (cx - 1ULL)) * inv <= bound) {
                        record_hit(cx);
                    }
                    if (((cx + 1ULL) * cx) * inv <= bound) {
                        record_hit(cx + 1ULL);
                    }
                }
            }
        }

        [loop]
        for (uint s = unrolled_end; s < my_iters; s++) {
            if (min(uint(q0 >> 32), uint(q1 >> 32)) <= bound_hi32) {
                uint64_t cx = x0 + uint64_t(s) * 9ULL;
                if (q0 <= bound) {
                    record_hit(cx);
                }
                if (q1 <= bound) {
                    record_hit(cx + 1ULL);
                }
            }
            q0 += dq0; dq0 += ddq;
            q1 += dq1; dq1 += ddq;
        }
    }
}

#else // ENTRY_U128

struct U128 {
    uint64_t lo;
    uint64_t hi;
};

struct CarryPair64 {
    uint64_t sum;
    uint64_t carry;
};

CarryPair64 iadd_carry64(uint64_t a, uint64_t b) {
    return spirv_asm {
        result:$$CarryPair64 = OpIAddCarry $a $b
    };
}

U128 u128_add(U128 a, U128 b) {
    CarryPair64 p = iadd_carry64(a.lo, b.lo);
    return { p.sum, a.hi + b.hi + p.carry };
}

bool u128_le(U128 a, U128 b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo <= b.lo);
}

U128 mul_u64_wide(uint64_t a, uint64_t b) {
    uint64_t a0 = a & 0xFFFFFFFFULL;
    uint64_t a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFULL;
    uint64_t b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return { lo, hi };
}

U128 u128_mul_lo(U128 a, U128 b) {
    U128 p = mul_u64_wide(a.lo, b.lo);
    uint64_t hi = p.hi + a.lo * b.hi + a.hi * b.lo;
    return { p.lo, hi };
}

[shader("compute")]
[numthreads(256, 1, 1)]
void search_u128(uint3 gid : SV_DispatchThreadID) {
    uint64_t k_base = pack_u64(params.k_base_lo, params.k_base_hi);
    uint64_t k_end = pack_u64(params.k_end_lo, params.k_end_hi);
    uint iters = params.iters_per_thread;

    uint64_t k_start = k_base + uint64_t(gid.x) * uint64_t(iters);
    if (k_start > k_end) {
        return;
    }
    uint64_t rem = k_end - k_start + 1ULL;
    uint my_iters = (rem < uint64_t(iters)) ? uint(rem) : iters;

    uint64_t x0 = k_start * 9ULL;
    U128 n0 = mul_u64_wide(x0, x0 - 1ULL);
    U128 two_x0 = { x0 << 1, x0 >> 63 };
    U128 n1 = u128_add(n0, two_x0);
    U128 d0 = u128_add(mul_u64_wide(k_start, 162ULL), { 72ULL, 0ULL });
    U128 d1 = u128_add(d0, { 18ULL, 0ULL });

    uint i_min = params.i_min;
    uint i_max = params.i_max;
    uint unrolled_end = my_iters & ~3u;

    [loop]
    for (uint i = i_min; i <= i_max; i++) {
        DivEntry e = div_table[i];
        U128 inv = { pack_u64(e.inv128_0, e.inv128_1), pack_u64(e.inv128_2, e.inv128_3) };
        U128 bound = { pack_u64(e.bound128_0, e.bound128_1), pack_u64(e.bound128_2, e.bound128_3) };
        uint bound_top32 = e.bound128_3;
        U128 ddq = { pack_u64(e.ddq128_0, e.ddq128_1), pack_u64(e.ddq128_2, e.ddq128_3) };

        U128 q0 = u128_mul_lo(n0, inv);
        U128 dq0 = u128_mul_lo(d0, inv);
        U128 q1 = u128_mul_lo(n1, inv);
        U128 dq1 = u128_mul_lo(d1, inv);

        [loop]
        for (uint s = 0; s < unrolled_end; s += 4u) {
            uint m_top = min(uint(q0.hi >> 32), uint(q1.hi >> 32));
            q0 = u128_add(q0, dq0); dq0 = u128_add(dq0, ddq);
            q1 = u128_add(q1, dq1); dq1 = u128_add(dq1, ddq);

            m_top = min(m_top, min(uint(q0.hi >> 32), uint(q1.hi >> 32)));
            q0 = u128_add(q0, dq0); dq0 = u128_add(dq0, ddq);
            q1 = u128_add(q1, dq1); dq1 = u128_add(dq1, ddq);

            m_top = min(m_top, min(uint(q0.hi >> 32), uint(q1.hi >> 32)));
            q0 = u128_add(q0, dq0); dq0 = u128_add(dq0, ddq);
            q1 = u128_add(q1, dq1); dq1 = u128_add(dq1, ddq);

            m_top = min(m_top, min(uint(q0.hi >> 32), uint(q1.hi >> 32)));
            q0 = u128_add(q0, dq0); dq0 = u128_add(dq0, ddq);
            q1 = u128_add(q1, dq1); dq1 = u128_add(dq1, ddq);

            if (m_top <= bound_top32) {
                [loop]
                for (uint t = 0; t < 4u; t++) {
                    uint64_t cx = x0 + uint64_t(s + t) * 9ULL;
                    U128 cn0 = mul_u64_wide(cx, cx - 1ULL);
                    if (u128_le(u128_mul_lo(cn0, inv), bound)) {
                        record_hit(cx);
                    }
                    U128 cn1 = u128_add(cn0, { cx << 1, cx >> 63 });
                    if (u128_le(u128_mul_lo(cn1, inv), bound)) {
                        record_hit(cx + 1ULL);
                    }
                }
            }
        }

        [loop]
        for (uint s = unrolled_end; s < my_iters; s++) {
            if (min(uint(q0.hi >> 32), uint(q1.hi >> 32)) <= bound_top32) {
                uint64_t cx = x0 + uint64_t(s) * 9ULL;
                if (u128_le(q0, bound)) {
                    record_hit(cx);
                }
                if (u128_le(q1, bound)) {
                    record_hit(cx + 1ULL);
                }
            }
            q0 = u128_add(q0, dq0); dq0 = u128_add(dq0, ddq);
            q1 = u128_add(q1, dq1); dq1 = u128_add(dq1, ddq);
        }
    }
}

#endif
