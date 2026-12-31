// secp256k1 field arithmetic modulo p = 2^256 - 2^32 - 977
// Limbs are 8 x u32 in little-endian order (v[0] = LSB, v[7] = MSB).

struct Fe {
    v: array<u32, 8>,
}

struct AffinePoint {
    x: Fe,
    y: Fe,
}

fn fe_zero() -> Fe {
    return Fe(array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u));
}

fn fe_one() -> Fe {
    return Fe(array<u32, 8>(1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u));
}

fn fe_is_zero(a: Fe) -> bool {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3] | a.v[4] | a.v[5] | a.v[6] | a.v[7]) == 0u;
}

fn fe_eq(a: Fe, b: Fe) -> bool {
    return ((a.v[0] ^ b.v[0]) | (a.v[1] ^ b.v[1]) | (a.v[2] ^ b.v[2]) | (a.v[3] ^ b.v[3]) |
            (a.v[4] ^ b.v[4]) | (a.v[5] ^ b.v[5]) | (a.v[6] ^ b.v[6]) | (a.v[7] ^ b.v[7])) == 0u;
}

fn fe_gte_p(a: Fe) -> bool {
    let top_all_ones = (a.v[2] & a.v[3] & a.v[4] & a.v[5] & a.v[6] & a.v[7]) == 0xFFFFFFFFu;
    if (!top_all_ones) {
        return false;
    }
    if (a.v[1] == 0xFFFFFFFFu) {
        return true;
    }
    return (a.v[1] == 0xFFFFFFFEu) && (a.v[0] >= 0xFFFFFC2Fu);
}

fn fe_add_omega(a: Fe) -> Fe {
    let s0 = a.v[0] + 977u; var c = select(0u, 1u, s0 < a.v[0]);
    let t1 = a.v[1] + 1u; let c1a = select(0u, 1u, t1 < a.v[1]); let s1 = t1 + c; let c1b = select(0u, 1u, s1 < t1); c = c1a + c1b;
    let s2 = a.v[2] + c; c = select(0u, 1u, s2 < a.v[2]);
    let s3 = a.v[3] + c; c = select(0u, 1u, s3 < a.v[3]);
    let s4 = a.v[4] + c; c = select(0u, 1u, s4 < a.v[4]);
    let s5 = a.v[5] + c; c = select(0u, 1u, s5 < a.v[5]);
    let s6 = a.v[6] + c; c = select(0u, 1u, s6 < a.v[6]);
    let s7 = a.v[7] + c; c = select(0u, 1u, s7 < a.v[7]);
    return Fe(array<u32, 8>(s0, s1, s2, s3, s4, s5, s6, s7));
}

fn fe_sub_omega(a: Fe) -> Fe {
    let b0 = select(0u, 1u, a.v[0] < 977u); let d0 = a.v[0] - 977u;
    let b1a = select(0u, 1u, a.v[1] < 1u); let t1 = a.v[1] - 1u; let b1b = select(0u, 1u, t1 < b0); let d1 = t1 - b0; var br = b1a + b1b;
    let b2 = select(0u, 1u, a.v[2] < br); let d2 = a.v[2] - br; br = b2;
    let b3 = select(0u, 1u, a.v[3] < br); let d3 = a.v[3] - br; br = b3;
    let b4 = select(0u, 1u, a.v[4] < br); let d4 = a.v[4] - br; br = b4;
    let b5 = select(0u, 1u, a.v[5] < br); let d5 = a.v[5] - br; br = b5;
    let b6 = select(0u, 1u, a.v[6] < br); let d6 = a.v[6] - br; br = b6;
    let b7 = select(0u, 1u, a.v[7] < br); let d7 = a.v[7] - br; br = b7;
    return Fe(array<u32, 8>(d0, d1, d2, d3, d4, d5, d6, d7));
}

fn fe_add(a: Fe, b: Fe) -> Fe {
    var c: u32 = 0u;
    let t0 = a.v[0] + b.v[0]; let c0a = select(0u, 1u, t0 < a.v[0]); let s0 = t0 + c; let c0b = select(0u, 1u, s0 < t0); c = c0a + c0b;
    let t1 = a.v[1] + b.v[1]; let c1a = select(0u, 1u, t1 < a.v[1]); let s1 = t1 + c; let c1b = select(0u, 1u, s1 < t1); c = c1a + c1b;
    let t2 = a.v[2] + b.v[2]; let c2a = select(0u, 1u, t2 < a.v[2]); let s2 = t2 + c; let c2b = select(0u, 1u, s2 < t2); c = c2a + c2b;
    let t3 = a.v[3] + b.v[3]; let c3a = select(0u, 1u, t3 < a.v[3]); let s3 = t3 + c; let c3b = select(0u, 1u, s3 < t3); c = c3a + c3b;
    let t4 = a.v[4] + b.v[4]; let c4a = select(0u, 1u, t4 < a.v[4]); let s4 = t4 + c; let c4b = select(0u, 1u, s4 < t4); c = c4a + c4b;
    let t5 = a.v[5] + b.v[5]; let c5a = select(0u, 1u, t5 < a.v[5]); let s5 = t5 + c; let c5b = select(0u, 1u, s5 < t5); c = c5a + c5b;
    let t6 = a.v[6] + b.v[6]; let c6a = select(0u, 1u, t6 < a.v[6]); let s6 = t6 + c; let c6b = select(0u, 1u, s6 < t6); c = c6a + c6b;
    let t7 = a.v[7] + b.v[7]; let c7a = select(0u, 1u, t7 < a.v[7]); let s7 = t7 + c; let c7b = select(0u, 1u, s7 < t7); c = c7a + c7b;
    var r = Fe(array<u32, 8>(s0, s1, s2, s3, s4, s5, s6, s7));
    if (c != 0u || fe_gte_p(r)) { r = fe_add_omega(r); }
    return r;
}

fn fe_sub(a: Fe, b: Fe) -> Fe {
    var br: u32 = 0u;
    let b0a = select(0u, 1u, a.v[0] < b.v[0]); let t0 = a.v[0] - b.v[0]; let b0b = select(0u, 1u, t0 < br); let d0 = t0 - br; br = b0a + b0b;
    let b1a = select(0u, 1u, a.v[1] < b.v[1]); let t1 = a.v[1] - b.v[1]; let b1b = select(0u, 1u, t1 < br); let d1 = t1 - br; br = b1a + b1b;
    let b2a = select(0u, 1u, a.v[2] < b.v[2]); let t2 = a.v[2] - b.v[2]; let b2b = select(0u, 1u, t2 < br); let d2 = t2 - br; br = b2a + b2b;
    let b3a = select(0u, 1u, a.v[3] < b.v[3]); let t3 = a.v[3] - b.v[3]; let b3b = select(0u, 1u, t3 < br); let d3 = t3 - br; br = b3a + b3b;
    let b4a = select(0u, 1u, a.v[4] < b.v[4]); let t4 = a.v[4] - b.v[4]; let b4b = select(0u, 1u, t4 < br); let d4 = t4 - br; br = b4a + b4b;
    let b5a = select(0u, 1u, a.v[5] < b.v[5]); let t5 = a.v[5] - b.v[5]; let b5b = select(0u, 1u, t5 < br); let d5 = t5 - br; br = b5a + b5b;
    let b6a = select(0u, 1u, a.v[6] < b.v[6]); let t6 = a.v[6] - b.v[6]; let b6b = select(0u, 1u, t6 < br); let d6 = t6 - br; br = b6a + b6b;
    let b7a = select(0u, 1u, a.v[7] < b.v[7]); let t7 = a.v[7] - b.v[7]; let b7b = select(0u, 1u, t7 < br); let d7 = t7 - br; br = b7a + b7b;
    var r = Fe(array<u32, 8>(d0, d1, d2, d3, d4, d5, d6, d7));
    if (br != 0u) { r = fe_sub_omega(r); }
    return r;
}

fn fe_neg(a: Fe) -> Fe {
    if (fe_is_zero(a)) {
        return a;
    }
    let p = Fe(array<u32, 8>(
        0xFFFFFC2Fu, 0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu,
        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
    ));
    return fe_sub(p, a);
}

fn fe_mul(a: Fe, b: Fe) -> Fe {
    let a0 = a.v[0] & 0xFFFFu; let a1 = a.v[0] >> 16u;
    let a2 = a.v[1] & 0xFFFFu; let a3 = a.v[1] >> 16u;
    let a4 = a.v[2] & 0xFFFFu; let a5 = a.v[2] >> 16u;
    let a6 = a.v[3] & 0xFFFFu; let a7 = a.v[3] >> 16u;
    let a8 = a.v[4] & 0xFFFFu; let a9 = a.v[4] >> 16u;
    let a10 = a.v[5] & 0xFFFFu; let a11 = a.v[5] >> 16u;
    let a12 = a.v[6] & 0xFFFFu; let a13 = a.v[6] >> 16u;
    let a14 = a.v[7] & 0xFFFFu; let a15 = a.v[7] >> 16u;
    let b0 = b.v[0] & 0xFFFFu; let b1 = b.v[0] >> 16u;
    let b2 = b.v[1] & 0xFFFFu; let b3 = b.v[1] >> 16u;
    let b4 = b.v[2] & 0xFFFFu; let b5 = b.v[2] >> 16u;
    let b6 = b.v[3] & 0xFFFFu; let b7 = b.v[3] >> 16u;
    let b8 = b.v[4] & 0xFFFFu; let b9 = b.v[4] >> 16u;
    let b10 = b.v[5] & 0xFFFFu; let b11 = b.v[5] >> 16u;
    let b12 = b.v[6] & 0xFFFFu; let b13 = b.v[6] >> 16u;
    let b14 = b.v[7] & 0xFFFFu; let b15 = b.v[7] >> 16u;
    var p: u32;
    var cl: u32;
    var ch: u32;
    var prev_hi: u32 = 0u;
    var carry: u32 = 0u;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l0 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l1 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l2 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l3 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l4 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l5 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l6 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l7 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l8 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l9 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l10 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l11 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l12 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l13 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l14 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a0 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a1 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l15 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a1 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a2 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b1; cl += p & 0xFFFFu; ch += p >> 16u;
    let h0 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a2 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a3 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b2; cl += p & 0xFFFFu; ch += p >> 16u;
    let h1 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a3 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a4 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b3; cl += p & 0xFFFFu; ch += p >> 16u;
    let h2 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a4 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a5 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b4; cl += p & 0xFFFFu; ch += p >> 16u;
    let h3 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a5 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a6 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b5; cl += p & 0xFFFFu; ch += p >> 16u;
    let h4 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a6 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a7 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b6; cl += p & 0xFFFFu; ch += p >> 16u;
    let h5 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a7 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a8 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b7; cl += p & 0xFFFFu; ch += p >> 16u;
    let h6 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a8 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a9 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b8; cl += p & 0xFFFFu; ch += p >> 16u;
    let h7 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a9 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a10 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b9; cl += p & 0xFFFFu; ch += p >> 16u;
    let h8 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a10 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a11 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b10; cl += p & 0xFFFFu; ch += p >> 16u;
    let h9 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a11 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a12 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b11; cl += p & 0xFFFFu; ch += p >> 16u;
    let h10 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a12 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a13 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b12; cl += p & 0xFFFFu; ch += p >> 16u;
    let h11 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a13 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a14 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b13; cl += p & 0xFFFFu; ch += p >> 16u;
    let h12 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a14 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    p = a15 * b14; cl += p & 0xFFFFu; ch += p >> 16u;
    let h13 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0u;
    p = a15 * b15; cl += p & 0xFFFFu; ch += p >> 16u;
    let h14 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    let h15 = carry + prev_hi;
    var t: array<u32, 16>;
    t[0] = l0 + h0 * 977u + h14 * 977u;
    t[1] = l1 + h1 * 977u + h15 * 977u;
    t[2] = l2 + h2 * 977u + h0 + h14;
    t[3] = l3 + h3 * 977u + h1 + h15;
    t[4] = l4 + h4 * 977u + h2;
    t[5] = l5 + h5 * 977u + h3;
    t[6] = l6 + h6 * 977u + h4;
    t[7] = l7 + h7 * 977u + h5;
    t[8] = l8 + h8 * 977u + h6;
    t[9] = l9 + h9 * 977u + h7;
    t[10] = l10 + h10 * 977u + h8;
    t[11] = l11 + h11 * 977u + h9;
    t[12] = l12 + h12 * 977u + h10;
    t[13] = l13 + h13 * 977u + h11;
    t[14] = l14 + h14 * 977u + h12;
    t[15] = l15 + h15 * 977u + h13;
    var c: u32 = 0u;
    for (var i = 0u; i < 16u; i++) {
        let s = t[i] + c;
        t[i] = s & 0xFFFFu;
        c = s >> 16u;
    }
    t[0] += c * 977u;
    t[2] += c;
    c = 0u;
    for (var i = 0u; i < 16u; i++) {
        let s = t[i] + c;
        t[i] = s & 0xFFFFu;
        c = s >> 16u;
    }
    var r: Fe;
    for (var i = 0u; i < 8u; i++) {
        r.v[i] = t[2u * i] | (t[2u * i + 1u] << 16u);
    }
    if (c != 0u || fe_gte_p(r)) {
        r = fe_add_omega(r);
    }
    return r;
}

fn fe_sqr(a: Fe) -> Fe {
    let a0 = a.v[0] & 0xFFFFu; let a1 = a.v[0] >> 16u;
    let a2 = a.v[1] & 0xFFFFu; let a3 = a.v[1] >> 16u;
    let a4 = a.v[2] & 0xFFFFu; let a5 = a.v[2] >> 16u;
    let a6 = a.v[3] & 0xFFFFu; let a7 = a.v[3] >> 16u;
    let a8 = a.v[4] & 0xFFFFu; let a9 = a.v[4] >> 16u;
    let a10 = a.v[5] & 0xFFFFu; let a11 = a.v[5] >> 16u;
    let a12 = a.v[6] & 0xFFFFu; let a13 = a.v[6] >> 16u;
    let a14 = a.v[7] & 0xFFFFu; let a15 = a.v[7] >> 16u;
    var p: u32;
    var dl: u32;
    var dh: u32;
    var cl: u32;
    var ch: u32;
    var prev_hi: u32 = 0u;
    var carry: u32 = 0u;
    dl = 0u; dh = 0u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a0 * a0; cl += p & 0xFFFFu; ch += p >> 16u;
    let l0 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a1; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l1 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a2; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a1 * a1; cl += p & 0xFFFFu; ch += p >> 16u;
    let l2 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a3; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a2; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l3 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a4; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a3; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a2 * a2; cl += p & 0xFFFFu; ch += p >> 16u;
    let l4 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a5; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a4; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a3; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l5 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a6; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a5; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a4; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a3 * a3; cl += p & 0xFFFFu; ch += p >> 16u;
    let l6 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a7; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a6; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a5; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a3 * a4; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l7 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a8; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a7; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a6; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a3 * a5; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a4 * a4; cl += p & 0xFFFFu; ch += p >> 16u;
    let l8 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a9; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a8; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a7; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a3 * a6; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a4 * a5; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l9 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a10; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a9; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a8; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a3 * a7; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a4 * a6; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a5 * a5; cl += p & 0xFFFFu; ch += p >> 16u;
    let l10 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a11; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a10; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a9; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a3 * a8; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a4 * a7; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a5 * a6; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l11 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a11; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a10; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a3 * a9; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a4 * a8; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a5 * a7; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a6 * a6; cl += p & 0xFFFFu; ch += p >> 16u;
    let l12 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a11; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a3 * a10; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a4 * a9; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a5 * a8; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a6 * a7; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l13 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a3 * a11; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a4 * a10; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a5 * a9; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a6 * a8; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a7 * a7; cl += p & 0xFFFFu; ch += p >> 16u;
    let l14 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a0 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a1 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a3 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a4 * a11; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a5 * a10; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a6 * a9; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a7 * a8; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l15 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a1 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a2 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a3 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a4 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a5 * a11; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a6 * a10; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a7 * a9; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a8 * a8; cl += p & 0xFFFFu; ch += p >> 16u;
    let h0 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a2 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a3 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a4 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a5 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a6 * a11; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a7 * a10; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a8 * a9; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let h1 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a3 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a4 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a5 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a6 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a7 * a11; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a8 * a10; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a9 * a9; cl += p & 0xFFFFu; ch += p >> 16u;
    let h2 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a4 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a5 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a6 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a7 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a8 * a11; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a9 * a10; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let h3 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a5 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a6 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a7 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a8 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a9 * a11; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a10 * a10; cl += p & 0xFFFFu; ch += p >> 16u;
    let h4 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a6 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a7 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a8 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a9 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a10 * a11; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let h5 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a7 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a8 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a9 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a10 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a11 * a11; cl += p & 0xFFFFu; ch += p >> 16u;
    let h6 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a8 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a9 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a10 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a11 * a12; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let h7 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a9 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a10 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a11 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a12 * a12; cl += p & 0xFFFFu; ch += p >> 16u;
    let h8 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a10 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a11 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a12 * a13; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let h9 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a11 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a12 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a13 * a13; cl += p & 0xFFFFu; ch += p >> 16u;
    let h10 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a12 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    p = a13 * a14; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let h11 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a13 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a14 * a14; cl += p & 0xFFFFu; ch += p >> 16u;
    let h12 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    p = a14 * a15; dl += p & 0xFFFFu; dh += p >> 16u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let h13 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    dl = 0u; dh = 0u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a15 * a15; cl += p & 0xFFFFu; ch += p >> 16u;
    let h14 = cl & 0xFFFFu;
    carry = cl >> 16u; prev_hi = ch;
    let h15 = carry + prev_hi;
    var t: array<u32, 16>;
    t[0] = l0 + h0 * 977u + h14 * 977u;
    t[1] = l1 + h1 * 977u + h15 * 977u;
    t[2] = l2 + h2 * 977u + h0 + h14;
    t[3] = l3 + h3 * 977u + h1 + h15;
    t[4] = l4 + h4 * 977u + h2;
    t[5] = l5 + h5 * 977u + h3;
    t[6] = l6 + h6 * 977u + h4;
    t[7] = l7 + h7 * 977u + h5;
    t[8] = l8 + h8 * 977u + h6;
    t[9] = l9 + h9 * 977u + h7;
    t[10] = l10 + h10 * 977u + h8;
    t[11] = l11 + h11 * 977u + h9;
    t[12] = l12 + h12 * 977u + h10;
    t[13] = l13 + h13 * 977u + h11;
    t[14] = l14 + h14 * 977u + h12;
    t[15] = l15 + h15 * 977u + h13;
    var c: u32 = 0u;
    for (var i = 0u; i < 16u; i++) {
        let s = t[i] + c;
        t[i] = s & 0xFFFFu;
        c = s >> 16u;
    }
    t[0] += c * 977u;
    t[2] += c;
    c = 0u;
    for (var i = 0u; i < 16u; i++) {
        let s = t[i] + c;
        t[i] = s & 0xFFFFu;
        c = s >> 16u;
    }
    var r: Fe;
    for (var i = 0u; i < 8u; i++) {
        r.v[i] = t[2u * i] | (t[2u * i + 1u] << 16u);
    }
    if (c != 0u || fe_gte_p(r)) {
        r = fe_add_omega(r);
    }
    return r;
}

fn fe_sqr_n(a: Fe, n: u32) -> Fe {
    var r = a;
    for (var i = 0u; i < n; i++) {
        r = fe_sqr(r);
    }
    return r;
}

// Modular inverse a^(p - 2) mod p using secp256k1's optimal addition chain
// (255 squarings + 14 multiplications).
// p - 2 = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2D
fn fe_inv(a: Fe) -> Fe {
    let x2 = fe_mul(fe_sqr(a), a);
    let x3 = fe_mul(fe_sqr(x2), a);
    let x6 = fe_mul(fe_sqr_n(x3, 3u), x3);
    let x9 = fe_mul(fe_sqr_n(x6, 3u), x3);
    let x11 = fe_mul(fe_sqr_n(x9, 2u), x2);
    let x22 = fe_mul(fe_sqr_n(x11, 11u), x11);
    let x44 = fe_mul(fe_sqr_n(x22, 22u), x22);
    let x88 = fe_mul(fe_sqr_n(x44, 44u), x44);
    let x176 = fe_mul(fe_sqr_n(x88, 88u), x88);
    let x220 = fe_mul(fe_sqr_n(x176, 44u), x44);
    let x223 = fe_mul(fe_sqr_n(x220, 3u), x3);

    // 223 ones, 1 zero, 22 ones -> shift 23 + mul x22
    var t = fe_mul(fe_sqr_n(x223, 23u), x22);
    // Remaining 10 bits: 0000101101
    t = fe_mul(fe_sqr_n(t, 5u), a);
    t = fe_mul(fe_sqr_n(t, 3u), x2);
    t = fe_mul(fe_sqr_n(t, 2u), a);
    return t;
}
