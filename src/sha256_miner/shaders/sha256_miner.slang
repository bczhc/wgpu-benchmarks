// Ultra-Optimized GPU SHA-256 Miner in Slang (Vulkan SPIR-V passthrough)
//
// Exploits the fixed 32-byte input structure by sweeping the last 32-bit big-endian word `w7`
// while keeping the first 28 bytes (`w0..w6`) fixed for each dispatch (up to 2^32 hashes per prefix):
//   - Rounds 0..6 are 100% precomputed on CPU into midstate (a7..g7, r7_c1, r7_c2).
//   - Round 7 collapses to 3 additions (`t1 = r7_c1 + w7; e = d7 + t1; a = t1 + r7_c2`).
//   - Rounds 8..15 fold fixed 32-byte SHA-256 padding (0x80000000, 0..0, 256) into K constants.
//   - Message schedule words W16..W21 and K[16..21]+W[16..21] are 100% precomputed on CPU.
//   - Partial sums for W22..W24, W31, and W32..W36 (eliminating 5 more sig0 calls!) are precomputed on CPU.
//   - Zero byte-swapping and zero 256-bit carry propagation inside the GPU hot loop.
//   - Single precompiled .spv supports any difficulty 0..=256 via 256-bit masks.

struct MidstateParams {
    uint a7, b7, c7, d7;
    uint e7, f7, g7, r7_c1;
    uint r7_c2, kw16, kw17, kw18;
    uint kw19, kw20, kw21, w18;
    uint w19, w20, w21, p22;
    uint p23, p24, p31, p32;
    uint p33, p34, p35, p36;
    uint w7_base, iterations, max_nonces, difficulty_gt32;
    uint mask0, mask1, mask2, mask3;
    uint mask4, mask5, mask6, mask7;
};

[[vk::binding(0, 0)]]
ConstantBuffer<MidstateParams> mp;

// 2 x u32 = 8 bytes: [0] = found w7 (big-endian word), [1] = found flag (atomic)
[[vk::binding(1, 0)]]
RWStructuredBuffer<uint> result_buf;

uint rotr(uint x, uint n) { return (x >> n) | (x << (32u - n)); }
uint ch(uint x, uint y, uint z) { return (x & y) ^ (~x & z); }
uint maj(uint x, uint y, uint z) { return (x & y) ^ (x & z) ^ (y & z); }
uint ep0(uint x) { return rotr(x, 2u) ^ rotr(x, 13u) ^ rotr(x, 22u); }
uint ep1(uint x) { return rotr(x, 6u) ^ rotr(x, 11u) ^ rotr(x, 25u); }
uint sig0(uint x) { return rotr(x, 7u) ^ rotr(x, 18u) ^ (x >> 3u); }
uint sig1(uint x) { return rotr(x, 17u) ^ rotr(x, 19u) ^ (x >> 10u); }

#define RND(a, b, c, d, e, f, g, h, k, w) do { \
    uint t1 = (h) + ep1(e) + ch(e, f, g) + (k) + (w); \
    uint t2 = ep0(a) + maj(a, b, c); \
    (d) += t1; \
    (h) = t1 + t2; \
} while (false)

#define RND_KW(a, b, c, d, e, f, g, h, kw) do { \
    uint t1 = (h) + ep1(e) + ch(e, f, g) + (kw); \
    uint t2 = ep0(a) + maj(a, b, c); \
    (d) += t1; \
    (h) = t1 + t2; \
} while (false)

#define SCHED(w0, w1, w9, w14) \
    ((w0) = sig1(w14) + (w9) + sig0(w1) + (w0))

void try_report(
    uint a, uint b, uint c, uint d, uint e, uint f, uint g, uint h,
    uint found_w7
) {
    bool ok = true;
    if (mp.difficulty_gt32 != 0u) {
        ok = (((0xbb67ae85u + b) & mp.mask1) == 0u)
          && (((0x3c6ef372u + c) & mp.mask2) == 0u)
          && (((0xa54ff53au + d) & mp.mask3) == 0u)
          && (((0x510e527fu + e) & mp.mask4) == 0u)
          && (((0x9b05688cu + f) & mp.mask5) == 0u)
          && (((0x1f83d9abu + g) & mp.mask6) == 0u)
          && (((0x5be0cd19u + h) & mp.mask7) == 0u);
    }
    if (ok) {
        uint prev;
        InterlockedExchange(result_buf[1], 1u, prev);
        if (prev == 0u) {
            result_buf[0] = found_w7;
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint iters = mp.iterations;
    uint max_n = mp.max_nonces;
    uint tid = gid.x;

    // Guard against exceeding the remaining nonces in the current w7 epoch (prevents wraparound)
    uint max_tids = (max_n + iters - 1u) / iters;
    if (tid >= max_tids) {
        return;
    }
    uint start_off = tid * iters;
    uint rem = max_n - start_off;
    uint my_iters = (rem < iters) ? rem : iters;

    uint w7_start = mp.w7_base + start_off;

    [loop]
    for (uint iter = 0u; iter < my_iters; iter++) {
        uint w7 = w7_start + iter;

        // Round 7 (collapsed to 3 additions from CPU midstate; read mp.* directly from GPU constant cache
        // to avoid pinning ~28 live registers across the 56-round loop!)
        uint t1_r7 = mp.r7_c1 + w7;
        uint a = t1_r7 + mp.r7_c2;
        uint b = mp.a7;
        uint c = mp.b7;
        uint d = mp.c7;
        uint e = mp.d7 + t1_r7;
        uint f = mp.e7;
        uint g = mp.f7;
        uint h = mp.g7;

        // Rounds 8..15 (fixed 32-byte padding folded into K constants)
        RND_KW(a, b, c, d, e, f, g, h, 0xd807aa98u + 0x80000000u);
        RND_KW(h, a, b, c, d, e, f, g, 0x12835b01u);
        RND_KW(g, h, a, b, c, d, e, f, 0x243185beu);
        RND_KW(f, g, h, a, b, c, d, e, 0x550c7dc3u);
        RND_KW(e, f, g, h, a, b, c, d, 0x72be5d74u);
        RND_KW(d, e, f, g, h, a, b, c, 0x80deb1feu);
        RND_KW(c, d, e, f, g, h, a, b, 0x9bdc06a7u);
        RND_KW(b, c, d, e, f, g, h, a, 0xc19bf174u + 256u);

        // Rounds 16..21 (W16..W21 and K+W completely precomputed on CPU!)
        RND_KW(a, b, c, d, e, f, g, h, mp.kw16);
        RND_KW(h, a, b, c, d, e, f, g, mp.kw17);
        RND_KW(g, h, a, b, c, d, e, f, mp.kw18);
        RND_KW(f, g, h, a, b, c, d, e, mp.kw19);
        RND_KW(e, f, g, h, a, b, c, d, mp.kw20);
        RND_KW(d, e, f, g, h, a, b, c, mp.kw21);

        // Rounds 22..31 (simplified message schedule using constant-cache operands)
        uint w6  = mp.p22 + sig0(w7);             RND(c, d, e, f, g, h, a, b, 0x5cb0a9dcu, w6);
        uint w7m = mp.p23 + w7;                   RND(b, c, d, e, f, g, h, a, 0x76f988dau, w7m);
        uint w8  = sig1(w6) + mp.p24;             RND(a, b, c, d, e, f, g, h, 0x983e5152u, w8);
        uint w9  = sig1(w7m) + mp.w18;            RND(h, a, b, c, d, e, f, g, 0xa831c66du, w9);
        uint w10 = sig1(w8) + mp.w19;             RND(g, h, a, b, c, d, e, f, 0xb00327c8u, w10);
        uint w11 = sig1(w9) + mp.w20;             RND(f, g, h, a, b, c, d, e, 0xbf597fc7u, w11);
        uint w12 = sig1(w10) + mp.w21;            RND(e, f, g, h, a, b, c, d, 0xc6e00bf3u, w12);
        uint w13 = sig1(w11) + w6;                RND(d, e, f, g, h, a, b, c, 0xd5a79147u, w13);
        uint w14 = sig1(w12) + w7m + sig0(256u);  RND(c, d, e, f, g, h, a, b, 0x06ca6351u, w14);
        uint w15 = sig1(w13) + w8 + mp.p31;       RND(b, c, d, e, f, g, h, a, 0x14292967u, w15);

        // Rounds 32..36 (sig0(W17..W21) + W16..W20 precomputed on CPU!)
        uint w0 = sig1(w14) + w9  + mp.p32;       RND(a, b, c, d, e, f, g, h, 0x27b70a85u, w0);
        uint w1 = sig1(w15) + w10 + mp.p33;       RND(h, a, b, c, d, e, f, g, 0x2e1b2138u, w1);
        uint w2 = sig1(w0)  + w11 + mp.p34;       RND(g, h, a, b, c, d, e, f, 0x4d2c6dfcu, w2);
        uint w3 = sig1(w1)  + w12 + mp.p35;       RND(f, g, h, a, b, c, d, e, 0x53380d13u, w3);
        uint w4 = sig1(w2)  + w13 + mp.p36;       RND(e, f, g, h, a, b, c, d, 0x650a7354u, w4);

        // Round 37..47
        uint w5 = sig1(w3) + w14 + sig0(w6) + mp.w21; RND(d, e, f, g, h, a, b, c, 0x766a0abbu, w5);
        SCHED(w6,  w7m, w15, w4);  RND(c, d, e, f, g, h, a, b, 0x81c2c92eu, w6);
        SCHED(w7m, w8,  w0,  w5);  RND(b, c, d, e, f, g, h, a, 0x92722c85u, w7m);
        SCHED(w8,  w9,  w1,  w6);  RND(a, b, c, d, e, f, g, h, 0xa2bfe8a1u, w8);
        SCHED(w9,  w10, w2,  w7m); RND(h, a, b, c, d, e, f, g, 0xa81a664bu, w9);
        SCHED(w10, w11, w3,  w8);  RND(g, h, a, b, c, d, e, f, 0xc24b8b70u, w10);
        SCHED(w11, w12, w4,  w9);  RND(f, g, h, a, b, c, d, e, 0xc76c51a3u, w11);
        SCHED(w12, w13, w5,  w10); RND(e, f, g, h, a, b, c, d, 0xd192e819u, w12);
        SCHED(w13, w14, w6,  w11); RND(d, e, f, g, h, a, b, c, 0xd6990624u, w13);
        SCHED(w14, w15, w7m, w12); RND(c, d, e, f, g, h, a, b, 0xf40e3585u, w14);
        SCHED(w15, w0,  w8,  w13); RND(b, c, d, e, f, g, h, a, 0x106aa070u, w15);

        // Rounds 48..63
        SCHED(w0,  w1,  w9,  w14); RND(a, b, c, d, e, f, g, h, 0x19a4c116u, w0);
        SCHED(w1,  w2,  w10, w15); RND(h, a, b, c, d, e, f, g, 0x1e376c08u, w1);
        SCHED(w2,  w3,  w11, w0);  RND(g, h, a, b, c, d, e, f, 0x2748774cu, w2);
        SCHED(w3,  w4,  w12, w1);  RND(f, g, h, a, b, c, d, e, 0x34b0bcb5u, w3);
        SCHED(w4,  w5,  w13, w2);  RND(e, f, g, h, a, b, c, d, 0x391c0cb3u, w4);
        SCHED(w5,  w6,  w14, w3);  RND(d, e, f, g, h, a, b, c, 0x4ed8aa4au, w5);
        SCHED(w6,  w7m, w15, w4);  RND(c, d, e, f, g, h, a, b, 0x5b9cca4fu, w6);
        SCHED(w7m, w8,  w0,  w5);  RND(b, c, d, e, f, g, h, a, 0x682e6ff3u, w7m);
        SCHED(w8,  w9,  w1,  w6);  RND(a, b, c, d, e, f, g, h, 0x748f82eeu, w8);
        SCHED(w9,  w10, w2,  w7m); RND(h, a, b, c, d, e, f, g, 0x78a5636fu, w9);
        SCHED(w10, w11, w3,  w8);  RND(g, h, a, b, c, d, e, f, 0x84c87814u, w10);
        SCHED(w11, w12, w4,  w9);  RND(f, g, h, a, b, c, d, e, 0x8cc70208u, w11);
        SCHED(w12, w13, w5,  w10); RND(e, f, g, h, a, b, c, d, 0x90befffau, w12);
        SCHED(w13, w14, w6,  w11); RND(d, e, f, g, h, a, b, c, 0xa4506cebu, w13);
        SCHED(w14, w15, w7m, w12); RND(c, d, e, f, g, h, a, b, 0xbef9a3f7u, w14);
        SCHED(w15, w0,  w8,  w13); RND(b, c, d, e, f, g, h, a, 0xc67178f2u, w15);

        if (((0x6a09e667u + a) & mp.mask0) == 0u) {
            try_report(a, b, c, d, e, f, g, h, w7);
        }
    }
}
