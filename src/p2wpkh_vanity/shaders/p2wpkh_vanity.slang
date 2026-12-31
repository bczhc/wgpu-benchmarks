// Slang GPGPU compute shaders for Bitcoin P2WPKH (bc1q...) vanity address generation.
// Compiled to SPIR-V via `slangc -target spirv -profile spirv_1_5 -O3` + `spirv-opt -O`,
// and loaded into wgpu via `Features::PASSTHROUGH_SHADERS`.
//
// Compared to WGSL (~1,400+ lines of hand-unrolled generated code):
// - Uses native `[unroll]`, `uint64_t`, and clean scalar register loops (~330 lines total).
// - Zero dynamically-indexed local arrays after Slang + spirv-opt optimization.
// - No naga runtime bounds checks or loop-bounding overhead.

static const uint BATCH_M = 64u;
static const uint MAX_HITS = 256u;
static const uint MAX_PATTERNS = 32u;

struct Fe {
    uint v[8];
};

struct AffinePoint {
    Fe x;
    Fe y;
};

struct InitParams {
    AffinePoint p0;
    uint num_threads;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct PatternSpec {
    uint pat_lo;
    uint pat_hi;
    uint mask_lo;
    uint mask_hi;
    uint min_end_sym;
    uint max_end_sym;
    uint orig_pattern_idx;
    uint _pad;
};

struct SearchParams {
    uint batch_start_lo;
    uint batch_start_hi;
    uint num_threads;
    uint steps_per_dispatch;
    uint bech32_init;
    uint num_patterns;
    uint need_checksum;
    uint _pad1;
    PatternSpec patterns[32];
};

struct Hit {
    uint tid;
    uint batch_step_lo;
    uint batch_step_hi;
    int j_offset;
    uint parity;
    uint pattern_idx;
    uint end_sym;
    uint _pad;
};

struct ResultBuffer {
    uint count;
    uint _p0;
    uint _p1;
    uint _p2;
    Hit hits[256];
};

// ============================================================================
// secp256k1 field arithmetic modulo p = 2^256 - 2^32 - 977
// ============================================================================

[ForceInline]
Fe fe_zero() {
    Fe r;
    [unroll] for (int i = 0; i < 8; i++) r.v[i] = 0u;
    return r;
}

[ForceInline]
Fe fe_one() {
    Fe r;
    r.v[0] = 1u;
    [unroll] for (int i = 1; i < 8; i++) r.v[i] = 0u;
    return r;
}

[ForceInline]
bool fe_is_zero(Fe a) {
    uint acc = a.v[0];
    [unroll] for (int i = 1; i < 8; i++) acc |= a.v[i];
    return acc == 0u;
}

[ForceInline]
bool fe_eq(Fe a, Fe b) {
    uint acc = a.v[0] ^ b.v[0];
    [unroll] for (int i = 1; i < 8; i++) acc |= (a.v[i] ^ b.v[i]);
    return acc == 0u;
}

[ForceInline]
bool fe_gte_p(Fe a) {
    uint top = a.v[2] & a.v[3] & a.v[4] & a.v[5] & a.v[6] & a.v[7];
    if (top != 0xFFFFFFFFu) return false;
    if (a.v[1] == 0xFFFFFFFFu) return true;
    return (a.v[1] == 0xFFFFFFFEu) && (a.v[0] >= 0xFFFFFC2Fu);
}

[ForceInline]
Fe fe_add_omega(Fe a) {
    Fe r;
    uint64_t s = uint64_t(a.v[0]) + 977ull;
    r.v[0] = uint(s);
    s = uint64_t(a.v[1]) + 1ull + (s >> 32);
    r.v[1] = uint(s);
    [unroll] for (int i = 2; i < 8; i++) {
        s = uint64_t(a.v[i]) + (s >> 32);
        r.v[i] = uint(s);
    }
    return r;
}

[ForceInline]
Fe fe_sub_omega(Fe a) {
    Fe r;
    uint64_t d = uint64_t(a.v[0]) - 977ull;
    r.v[0] = uint(d);
    d = uint64_t(a.v[1]) - 1ull - (d >> 63);
    r.v[1] = uint(d);
    [unroll] for (int i = 2; i < 8; i++) {
        d = uint64_t(a.v[i]) - (d >> 63);
        r.v[i] = uint(d);
    }
    return r;
}

[ForceInline]
Fe fe_add(Fe a, Fe b) {
    Fe r;
    uint64_t c = 0ull;
    [unroll] for (int i = 0; i < 8; i++) {
        uint64_t s = uint64_t(a.v[i]) + uint64_t(b.v[i]) + c;
        r.v[i] = uint(s);
        c = s >> 32;
    }
    if (c != 0ull || fe_gte_p(r)) {
        r = fe_add_omega(r);
    }
    return r;
}

[ForceInline]
Fe fe_sub(Fe a, Fe b) {
    Fe r;
    uint64_t br = 0ull;
    [unroll] for (int i = 0; i < 8; i++) {
        uint64_t d = uint64_t(a.v[i]) - uint64_t(b.v[i]) - br;
        r.v[i] = uint(d);
        br = d >> 63;
    }
    if (br != 0ull) {
        r = fe_sub_omega(r);
    }
    return r;
}

[ForceInline]
Fe fe_reduce_512(uint64_t l[8], uint64_t h[8]) {
    uint64_t t[8];
    t[0] = l[0] + h[0] * 977ull + h[7] * 977ull;
    t[1] = l[1] + h[1] * 977ull + h[0] + h[7];
    [unroll] for (int m = 2; m < 8; m++) {
        t[m] = l[m] + h[m] * 977ull + h[m - 1];
    }

    uint64_t c = 0ull;
    [unroll] for (int m = 0; m < 8; m++) {
        t[m] += c;
        c = t[m] >> 32;
        t[m] &= 0xFFFFFFFFull;
    }

    t[0] += c * 977ull;
    t[1] += c;
    c = 0ull;
    Fe r;
    [unroll] for (int m = 0; m < 8; m++) {
        t[m] += c;
        c = t[m] >> 32;
        r.v[m] = uint(t[m]);
    }
    if (c != 0ull || fe_gte_p(r)) {
        r = fe_add_omega(r);
    }
    return r;
}

Fe fe_mul(Fe a, Fe b) {
    uint64_t a64[8], b64[8];
    [unroll] for (int i = 0; i < 8; i++) {
        a64[i] = uint64_t(a.v[i]);
        b64[i] = uint64_t(b.v[i]);
    }

    uint64_t l[8], h[8];
    uint64_t prev_hi = 0ull;
    uint64_t carry = 0ull;

    [unroll] for (int k = 0; k < 15; k++) {
        uint64_t cl = carry + prev_hi;
        uint64_t ch = 0ull;
        [unroll] for (int i = 0; i < 8; i++) {
            int j = k - i;
            if (j >= 0 && j < 8) {
                uint64_t p = a64[i] * b64[j];
                cl += p & 0xFFFFFFFFull;
                ch += p >> 32;
            }
        }
        if (k < 8) l[k] = cl & 0xFFFFFFFFull;
        else       h[k - 8] = cl & 0xFFFFFFFFull;
        carry = cl >> 32;
        prev_hi = ch;
    }
    h[7] = carry + prev_hi;
    return fe_reduce_512(l, h);
}

Fe fe_sqr(Fe a) {
    uint64_t a64[8];
    [unroll] for (int i = 0; i < 8; i++) {
        a64[i] = uint64_t(a.v[i]);
    }

    uint64_t l[8], h[8];
    uint64_t prev_hi = 0ull;
    uint64_t carry = 0ull;

    [unroll] for (int k = 0; k < 15; k++) {
        uint64_t dl = 0ull;
        uint64_t dh = 0ull;
        [unroll] for (int i = 0; i < 8; i++) {
            int j = k - i;
            if (j > i && j < 8) {
                uint64_t p = a64[i] * a64[j];
                dl += p & 0xFFFFFFFFull;
                dh += p >> 32;
            }
        }
        uint64_t cl = carry + prev_hi + (dl << 1);
        uint64_t ch = dh << 1;
        if ((k & 1) == 0) {
            int m = k >> 1;
            uint64_t p = a64[m] * a64[m];
            cl += p & 0xFFFFFFFFull;
            ch += p >> 32;
        }
        if (k < 8) l[k] = cl & 0xFFFFFFFFull;
        else       h[k - 8] = cl & 0xFFFFFFFFull;
        carry = cl >> 32;
        prev_hi = ch;
    }
    h[7] = carry + prev_hi;
    return fe_reduce_512(l, h);
}

Fe fe_sqr_n(Fe a, uint n) {
    Fe r = a;
    [loop] for (uint i = 0u; i < n; i++) {
        r = fe_sqr(r);
    }
    return r;
}

Fe fe_inv(Fe a) {
    Fe x2 = fe_mul(fe_sqr(a), a);
    Fe x3 = fe_mul(fe_sqr(x2), a);
    Fe x6 = fe_mul(fe_sqr_n(x3, 3u), x3);
    Fe x9 = fe_mul(fe_sqr_n(x6, 3u), x3);
    Fe x11 = fe_mul(fe_sqr_n(x9, 2u), x2);
    Fe x22 = fe_mul(fe_sqr_n(x11, 11u), x11);
    Fe x44 = fe_mul(fe_sqr_n(x22, 22u), x22);
    Fe x88 = fe_mul(fe_sqr_n(x44, 44u), x44);
    Fe x176 = fe_mul(fe_sqr_n(x88, 88u), x88);
    Fe x220 = fe_mul(fe_sqr_n(x176, 44u), x44);
    Fe x223 = fe_mul(fe_sqr_n(x220, 3u), x3);

    Fe t = fe_mul(fe_sqr_n(x223, 23u), x22);
    t = fe_mul(fe_sqr_n(t, 5u), a);
    t = fe_mul(fe_sqr_n(t, 3u), x2);
    t = fe_mul(fe_sqr_n(t, 2u), a);
    return t;
}

// ============================================================================
// Specialized 33-byte SHA-256 + 32-byte RIPEMD-160 + Bech32 polymod
// ============================================================================

struct Hash160 {
    uint h[5];
};

[ForceInline] uint rotr32(uint x, uint n) { return (x >> n) | (x << (32u - n)); }
[ForceInline] uint rotl32(uint x, uint n) { return (x << n) | (x >> (32u - n)); }
[ForceInline] uint bswap32(uint x) {
    return ((x & 0x000000FFu) << 24u) |
           ((x & 0x0000FF00u) << 8u) |
           ((x & 0x00FF0000u) >> 8u) |
           ((x & 0xFF000000u) >> 24u);
}

[ForceInline] uint sha256_s0(uint x) { return rotr32(x, 7u) ^ rotr32(x, 18u) ^ (x >> 3u); }
[ForceInline] uint sha256_s1(uint x) { return rotr32(x, 17u) ^ rotr32(x, 19u) ^ (x >> 10u); }
[ForceInline] uint sha256_S0(uint x) { return rotr32(x, 2u) ^ rotr32(x, 13u) ^ rotr32(x, 22u); }
[ForceInline] uint sha256_S1(uint x) { return rotr32(x, 6u) ^ rotr32(x, 11u) ^ rotr32(x, 25u); }

static const uint SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static const int RL[80] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5, 2, 14, 11, 8,
    3, 10, 14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12,
    1, 9, 11, 10, 0, 8, 12, 4, 13, 3, 7, 15, 14, 5, 6, 2,
    4, 0, 5, 9, 7, 12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13
};
static const int RR[80] = {
    5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12,
    6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12, 4, 9, 1, 2,
    15, 5, 1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13,
    8, 6, 4, 1, 3, 11, 15, 0, 5, 12, 2, 13, 9, 7, 10, 14,
    12, 15, 10, 4, 1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11
};
static const uint SL[80] = {
    11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8,
    7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15, 9, 11, 7, 13, 12,
    11, 13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5,
    11, 12, 14, 15, 14, 15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12,
    9, 15, 5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6
};
static const uint SR[80] = {
    8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6,
    9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12, 7, 6, 15, 13, 11,
    9, 7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5,
    15, 5, 8, 11, 14, 14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8,
    8, 5, 12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11
};
static const uint RMD_LK[5] = { 0x00000000u, 0x5A827999u, 0x6ED9EBA1u, 0x8F1BBCDCu, 0xA953FD4Eu };
static const uint RMD_RK[5] = { 0x50A28BE6u, 0x5C4DD124u, 0x6D703EF3u, 0x7A6D76E9u, 0x00000000u };

[ForceInline]
uint rmd_f(int rnd, uint x, uint y, uint z) {
    if (rnd == 0) return x ^ y ^ z;
    if (rnd == 1) return z ^ (x & (y ^ z));
    if (rnd == 2) return (x | (~y)) ^ z;
    if (rnd == 3) return y ^ (z & (x ^ y));
    return x ^ (y | (~z));
}

Hash160 pubkey_to_hash160_be(Fe x, uint prefix) {
    uint w[16];
    w[0]  = (prefix << 24u) | (x.v[7] >> 8u);
    w[1]  = (x.v[7] << 24u) | (x.v[6] >> 8u);
    w[2]  = (x.v[6] << 24u) | (x.v[5] >> 8u);
    w[3]  = (x.v[5] << 24u) | (x.v[4] >> 8u);
    w[4]  = (x.v[4] << 24u) | (x.v[3] >> 8u);
    w[5]  = (x.v[3] << 24u) | (x.v[2] >> 8u);
    w[6]  = (x.v[2] << 24u) | (x.v[1] >> 8u);
    w[7]  = (x.v[1] << 24u) | (x.v[0] >> 8u);
    w[8]  = (x.v[0] << 24u) | 0x00800000u;
    w[9]  = 0u; w[10] = 0u; w[11] = 0u; w[12] = 0u; w[13] = 0u; w[14] = 0u;
    w[15] = 264u;

    uint a = 0x6a09e667u, b = 0xbb67ae85u, c = 0x3c6ef372u, d = 0xa54ff53au;
    uint e = 0x510e527fu, f = 0x9b05688cu, g = 0x1f83d9abu, h = 0x5be0cd19u;

    [unroll] for (int i = 0; i < 64; i++) {
        if (i >= 16) {
            w[i & 15] = w[i & 15] + sha256_s0(w[(i - 15) & 15]) + w[(i - 7) & 15] + sha256_s1(w[(i - 2) & 15]);
        }
        uint t1 = h + sha256_S1(e) + (g ^ (e & (f ^ g))) + SHA256_K[i] + w[i & 15];
        uint t2 = sha256_S0(a) + ((a & b) | (c & (a | b)));
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    uint xm[16];
    xm[0] = bswap32(a + 0x6a09e667u);
    xm[1] = bswap32(b + 0xbb67ae85u);
    xm[2] = bswap32(c + 0x3c6ef372u);
    xm[3] = bswap32(d + 0xa54ff53au);
    xm[4] = bswap32(e + 0x510e527fu);
    xm[5] = bswap32(f + 0x9b05688cu);
    xm[6] = bswap32(g + 0x1f83d9abu);
    xm[7] = bswap32(h + 0x5be0cd19u);
    xm[8] = 0x00000080u;
    xm[9] = 0u; xm[10] = 0u; xm[11] = 0u; xm[12] = 0u; xm[13] = 0u;
    xm[14] = 256u; xm[15] = 0u;

    uint al = 0x67452301u, bl = 0xEFCDAB89u, cl = 0x98BADCFEu, dl = 0x10325476u, el = 0xC3D2E1F0u;
    [unroll] for (int i = 0; i < 80; i++) {
        int rnd = i / 16;
        uint t = rotl32(al + rmd_f(rnd, bl, cl, dl) + xm[RL[i]] + RMD_LK[rnd], SL[i]) + el;
        al = el; el = dl; dl = rotl32(cl, 10u); cl = bl; bl = t;
    }

    uint ar = 0x67452301u, br = 0xEFCDAB89u, cr = 0x98BADCFEu, dr = 0x10325476u, er = 0xC3D2E1F0u;
    [unroll] for (int i = 0; i < 80; i++) {
        int rnd = i / 16;
        uint t = rotl32(ar + rmd_f(4 - rnd, br, cr, dr) + xm[RR[i]] + RMD_RK[rnd], SR[i]) + er;
        ar = er; er = dr; dr = rotl32(cr, 10u); cr = br; br = t;
    }

    Hash160 res;
    res.h[0] = bswap32(0xEFCDAB89u + cl + dr);
    res.h[1] = bswap32(0x98BADCFEu + dl + er);
    res.h[2] = bswap32(0x10325476u + el + ar);
    res.h[3] = bswap32(0xC3D2E1F0u + al + br);
    res.h[4] = bswap32(0x67452301u + bl + cr);
    return res;
}

[ForceInline]
uint polymod_step(uint chk, uint val) {
    uint b = chk >> 25u;
    uint c = ((chk & 0x01FFFFFFu) << 5u) ^ val;
    c ^= ((b & 1u) != 0u) ? 0x3b6a57b2u : 0u;
    c ^= ((b & 2u) != 0u) ? 0x26508e6du : 0u;
    c ^= ((b & 4u) != 0u) ? 0x1ea119fau : 0u;
    c ^= ((b & 8u) != 0u) ? 0x3d4233ddu : 0u;
    c ^= ((b & 16u) != 0u) ? 0x2a1462b3u : 0u;
    return c;
}

// ============================================================================
// Entry point 1: init_points (Jacobian mixed addition P_tid = P_0 + tid * S)
// ============================================================================

#ifdef ENTRY_INIT

[[vk::binding(0, 0)]] StructuredBuffer<InitParams> init_params;
[[vk::binding(1, 0)]] StructuredBuffer<AffinePoint> stride_table;
[[vk::binding(2, 0)]] RWStructuredBuffer<AffinePoint> init_out_points;

struct JacPoint {
    Fe x;
    Fe y;
    Fe z;
};

JacPoint jac_double(JacPoint p) {
    if (fe_is_zero(p.z) || fe_is_zero(p.y)) {
        JacPoint inf = { fe_zero(), fe_one(), fe_zero() };
        return inf;
    }
    Fe xx = fe_sqr(p.x);
    Fe yy = fe_sqr(p.y);
    Fe yyyy = fe_sqr(yy);

    Fe xy2 = fe_mul(p.x, yy);
    Fe s2 = fe_add(xy2, xy2);
    Fe s = fe_add(s2, s2);
    Fe m = fe_add(fe_add(xx, xx), xx);

    Fe x3 = fe_sub(fe_sqr(m), fe_add(s, s));
    Fe y4_2 = fe_add(yyyy, yyyy);
    Fe y4_4 = fe_add(y4_2, y4_2);
    Fe y4_8 = fe_add(y4_4, y4_4);
    Fe y3 = fe_sub(fe_mul(m, fe_sub(s, x3)), y4_8);
    Fe yz = fe_mul(p.y, p.z);
    Fe z3 = fe_add(yz, yz);

    JacPoint outp = { x3, y3, z3 };
    return outp;
}

JacPoint jac_add_affine(JacPoint p, AffinePoint q) {
    if (fe_is_zero(p.z)) {
        JacPoint outp = { q.x, q.y, fe_one() };
        return outp;
    }
    Fe z1z1 = fe_sqr(p.z);
    Fe u2 = fe_mul(q.x, z1z1);
    Fe s2 = fe_mul(q.y, fe_mul(p.z, z1z1));
    Fe h = fe_sub(u2, p.x);
    Fe r = fe_sub(s2, p.y);

    if (fe_is_zero(h)) {
        if (fe_is_zero(r)) return jac_double(p);
        JacPoint inf = { fe_zero(), fe_one(), fe_zero() };
        return inf;
    }

    Fe hh = fe_sqr(h);
    Fe hhh = fe_mul(h, hh);
    Fe v = fe_mul(p.x, hh);

    Fe x3 = fe_sub(fe_sub(fe_sqr(r), hhh), fe_add(v, v));
    Fe y3 = fe_sub(fe_mul(r, fe_sub(v, x3)), fe_mul(p.y, hhh));
    Fe z3 = fe_mul(p.z, h);

    JacPoint outp = { x3, y3, z3 };
    return outp;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void init_points(uint3 gid : SV_DispatchThreadID) {
    uint tid = gid.x;
    InitParams ip = init_params[0];
    if (tid >= ip.num_threads) return;

    JacPoint acc = { ip.p0.x, ip.p0.y, fe_one() };
    uint bits = tid;
    uint idx = 0u;
    while (bits != 0u) {
        if ((bits & 1u) != 0u) {
            acc = jac_add_affine(acc, stride_table[idx]);
        }
        bits >>= 1u;
        idx += 1u;
    }

    if (fe_is_zero(acc.z)) {
        AffinePoint z = { fe_zero(), fe_zero() };
        init_out_points[tid] = z;
        return;
    }

    Fe z_inv = fe_inv(acc.z);
    Fe z_inv2 = fe_sqr(z_inv);
    Fe z_inv3 = fe_mul(z_inv2, z_inv);
    AffinePoint outp = { fe_mul(acc.x, z_inv2), fe_mul(acc.y, z_inv3) };
    init_out_points[tid] = outp;
}

#else

// ============================================================================
// Entry point 2: search_main (Montgomery batch inversion + P2WPKH matcher)
// ============================================================================

[[vk::binding(0, 0)]] ConstantBuffer<SearchParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<AffinePoint> g_table;
[[vk::binding(2, 0)]] RWStructuredBuffer<AffinePoint> points;
[[vk::binding(3, 0)]] RWStructuredBuffer<ResultBuffer> results;
[[vk::binding(4, 0)]] RWStructuredBuffer<Fe> scratch_prods;

[ForceInline]
void record_hit(
    uint tid,
    uint step_lo,
    uint step_hi,
    int j_offset,
    uint parity,
    uint pattern_idx,
    uint end_sym
) {
    uint idx;
    InterlockedAdd(results[0].count, 1u, idx);
    if (idx < MAX_HITS) {
        Hit h = { tid, step_lo, step_hi, j_offset, parity, pattern_idx, end_sym, 0u };
        results[0].hits[idx] = h;
    }
}

void check_x_both_parities(
    Fe x,
    uint tid,
    uint step_lo,
    uint step_hi,
    int j_offset
) {
    bool single = (params.num_patterns == 1u);
    bool need_cs = (params.need_checksum != 0u);
    PatternSpec p0 = params.patterns[0];

    [loop] for (uint parity = 2u; parity <= 3u; parity++) {
        Hash160 h160 = pubkey_to_hash160_be(x, parity);
        uint b0 = h160.h[0], b1 = h160.h[1], b2 = h160.h[2], b3 = h160.h[3], b4 = h160.h[4];

        uint syms[39];
        syms[0]  = 0u; // 'q'
        syms[1]  = (b0 >> 27u) & 31u;
        syms[2]  = (b0 >> 22u) & 31u;
        syms[3]  = (b0 >> 17u) & 31u;
        syms[4]  = (b0 >> 12u) & 31u;
        syms[5]  = (b0 >>  7u) & 31u;
        syms[6]  = (b0 >>  2u) & 31u;
        syms[7]  = ((b0 & 3u) << 3u) | (b1 >> 29u);
        syms[8]  = (b1 >> 24u) & 31u;
        syms[9]  = (b1 >> 19u) & 31u;
        syms[10] = (b1 >> 14u) & 31u;
        syms[11] = (b1 >>  9u) & 31u;
        syms[12] = (b1 >>  4u) & 31u;
        syms[13] = ((b1 & 15u) << 1u) | (b2 >> 31u);
        syms[14] = (b2 >> 26u) & 31u;
        syms[15] = (b2 >> 21u) & 31u;
        syms[16] = (b2 >> 16u) & 31u;
        syms[17] = (b2 >> 11u) & 31u;
        syms[18] = (b2 >>  6u) & 31u;
        syms[19] = (b2 >>  1u) & 31u;
        syms[20] = ((b2 & 1u) << 4u) | (b3 >> 28u);
        syms[21] = (b3 >> 23u) & 31u;
        syms[22] = (b3 >> 18u) & 31u;
        syms[23] = (b3 >> 13u) & 31u;
        syms[24] = (b3 >>  8u) & 31u;
        syms[25] = (b3 >>  3u) & 31u;
        syms[26] = ((b3 & 7u) << 2u) | (b4 >> 30u);
        syms[27] = (b4 >> 25u) & 31u;
        syms[28] = (b4 >> 20u) & 31u;
        syms[29] = (b4 >> 15u) & 31u;
        syms[30] = (b4 >> 10u) & 31u;
        syms[31] = (b4 >>  5u) & 31u;
        syms[32] = b4 & 31u;

        uint win_lo = 0u;
        uint win_hi = 0u;

        if (single) {
            [unroll] for (uint pos = 0u; pos <= 32u; pos++) {
                if (pos > 0u) {
                    win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u);
                    win_lo = (win_lo << 5u) | syms[pos];
                }
                if (((win_lo ^ p0.pat_lo) & p0.mask_lo) == 0u) {
                    if (((win_hi ^ p0.pat_hi) & p0.mask_hi) == 0u && pos >= p0.min_end_sym && pos <= p0.max_end_sym) {
                        record_hit(tid, step_lo, step_hi, j_offset, parity, p0.orig_pattern_idx, pos);
                    }
                }
            }
            if (need_cs) {
                uint chk = params.bech32_init;
                [unroll] for (uint k = 1u; k <= 32u; k++) chk = polymod_step(chk, syms[k]);
                [unroll] for (uint z = 0u; z < 6u; z++) chk = polymod_step(chk, 0u);
                uint polymod = chk ^ 1u;
                [unroll] for (uint c = 0u; c < 6u; c++) {
                    uint sym = (polymod >> (25u - 5u * c)) & 31u;
                    win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u);
                    win_lo = (win_lo << 5u) | sym;
                    uint pos = 33u + c;
                    if (((win_lo ^ p0.pat_lo) & p0.mask_lo) == 0u) {
                        if (((win_hi ^ p0.pat_hi) & p0.mask_hi) == 0u && pos >= p0.min_end_sym && pos <= p0.max_end_sym) {
                            record_hit(tid, step_lo, step_hi, j_offset, parity, p0.orig_pattern_idx, pos);
                        }
                    }
                }
            }
        } else {
            uint np = params.num_patterns;
            [unroll] for (uint pos = 0u; pos <= 32u; pos++) {
                if (pos > 0u) {
                    win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u);
                    win_lo = (win_lo << 5u) | syms[pos];
                }
                for (uint pi = 0u; pi < np; pi++) {
                    PatternSpec pat = params.patterns[pi];
                    if (((win_lo ^ pat.pat_lo) & pat.mask_lo) == 0u) {
                        if (((win_hi ^ pat.pat_hi) & pat.mask_hi) == 0u && pos >= pat.min_end_sym && pos <= pat.max_end_sym) {
                            record_hit(tid, step_lo, step_hi, j_offset, parity, pat.orig_pattern_idx, pos);
                        }
                    }
                }
            }
            if (need_cs) {
                uint chk = params.bech32_init;
                [unroll] for (uint k = 1u; k <= 32u; k++) chk = polymod_step(chk, syms[k]);
                [unroll] for (uint z = 0u; z < 6u; z++) chk = polymod_step(chk, 0u);
                uint polymod = chk ^ 1u;
                [unroll] for (uint c = 0u; c < 6u; c++) {
                    uint sym = (polymod >> (25u - 5u * c)) & 31u;
                    win_hi = (win_hi << 5u) | ((win_lo >> 25u) & 31u);
                    win_lo = (win_lo << 5u) | sym;
                    uint pos = 33u + c;
                    for (uint pi = 0u; pi < np; pi++) {
                        PatternSpec pat = params.patterns[pi];
                        if (((win_lo ^ pat.pat_lo) & pat.mask_lo) == 0u) {
                            if (((win_hi ^ pat.pat_hi) & pat.mask_hi) == 0u && pos >= pat.min_end_sym && pos <= pat.max_end_sym) {
                                record_hit(tid, step_lo, step_hi, j_offset, parity, pat.orig_pattern_idx, pos);
                            }
                        }
                    }
                }
            }
        }
    }
}

AffinePoint affine_double(AffinePoint p) {
    Fe xx = fe_sqr(p.x);
    Fe num = fe_add(fe_add(xx, xx), xx);
    Fe den = fe_add(p.y, p.y);
    Fe lam = fe_mul(num, fe_inv(den));
    Fe x3 = fe_sub(fe_sub(fe_sqr(lam), p.x), p.x);
    Fe y3 = fe_sub(fe_mul(lam, fe_sub(p.x, x3)), p.y);
    AffinePoint outp = { x3, y3 };
    return outp;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void search_main(uint3 gid : SV_DispatchThreadID) {
    uint tid = gid.x;
    uint nthreads = params.num_threads;
    if (tid >= nthreads) return;

    AffinePoint p = points[tid];

    [loop] for (uint s = 0u; s < params.steps_per_dispatch; s++) {
        uint step_lo = params.batch_start_lo + s;
        uint step_hi = params.batch_start_hi + ((step_lo < params.batch_start_lo) ? 1u : 0u);

        // 1. Check center point P itself (±k)
        check_x_both_parities(p.x, tid, step_lo, step_hi, 0);

        // 2. Montgomery batch inversion forward pass (i = 0..=64) in coalesced SoA scratch
        uint zero_mask_lo = 0u;
        uint zero_mask_hi = 0u;
        bool step_dx_zero = false;
        Fe acc = fe_one();

        [loop] for (uint i = 0u; i <= BATCH_M; i++) {
            Fe dx = fe_sub(g_table[i].x, p.x);
            Fe safe_dx = dx;
            if (fe_is_zero(dx)) {
                safe_dx = fe_one();
                if (i < 32u) zero_mask_lo |= (1u << i);
                else if (i < 64u) zero_mask_hi |= (1u << (i - 32u));
                else step_dx_zero = true;
            }
            acc = (i == 0u) ? safe_dx : fe_mul(acc, safe_dx);
            scratch_prods[i * nthreads + tid] = acc;
        }

        // 3. Single modular inversion for all 65 denominators
        Fe inv = fe_inv(acc);

        // 4. Advance P <- P + (2*M + 1)*G using i = BATCH_M
        AffinePoint next_p;
        {
            AffinePoint step_g = g_table[BATCH_M];
            Fe prev_prod = scratch_prods[(BATCH_M - 1u) * nthreads + tid];
            Fe inv_dx = fe_mul(inv, prev_prod);
            Fe dx_step = fe_sub(step_g.x, p.x);
            Fe safe_dx_step = step_dx_zero ? fe_one() : dx_step;
            inv = fe_mul(inv, safe_dx_step);

            if (!step_dx_zero) {
                Fe lam = fe_mul(fe_sub(step_g.y, p.y), inv_dx);
                Fe nx = fe_sub(fe_sub(fe_sqr(lam), p.x), step_g.x);
                Fe ny = fe_sub(fe_mul(lam, fe_sub(p.x, nx)), p.y);
                next_p.x = nx;
                next_p.y = ny;
            } else if (fe_eq(p.y, step_g.y)) {
                next_p = affine_double(p);
            } else {
                next_p.x = fe_zero();
                next_p.y = fe_zero();
            }
        }

        // 5. Backward pass for i = BATCH_M - 1 down to 0 (j = i + 1 in 1..=64)
        [loop] for (uint rev = 0u; rev < BATCH_M; rev++) {
            uint i = (BATCH_M - 1u) - rev;
            AffinePoint g = g_table[i];
            bool is_zero = (i < 32u) ? (((zero_mask_lo >> i) & 1u) != 0u)
                                     : (((zero_mask_hi >> (i - 32u)) & 1u) != 0u);

            Fe inv_dx;
            if (i == 0u) {
                inv_dx = inv;
            } else {
                Fe prev_prod = scratch_prods[(i - 1u) * nthreads + tid];
                inv_dx = fe_mul(inv, prev_prod);
                Fe dx = fe_sub(g.x, p.x);
                Fe safe_dx = is_zero ? fe_one() : dx;
                inv = fe_mul(inv, safe_dx);
            }

            if (!is_zero) {
                int j_i32 = int(i + 1u);
                [loop] for (uint side = 0u; side < 2u; side++) {
                    Fe dy = (side == 0u) ? fe_sub(g.y, p.y) : fe_add(g.y, p.y);
                    int j_off = (side == 0u) ? j_i32 : -j_i32;
                    Fe lam = fe_mul(dy, inv_dx);
                    Fe x3 = fe_sub(fe_sub(fe_sqr(lam), p.x), g.x);
                    check_x_both_parities(x3, tid, step_lo, step_hi, j_off);
                }
            }
        }

        p = next_p;
    }

    points[tid] = p;
}

#endif
