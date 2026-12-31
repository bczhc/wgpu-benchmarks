// secp256k1 field arithmetic modulo p = 2^256 - 2^32 - 977 (SHADER_INT64 fast path)
// Limbs are 8 x u32 in little-endian order (v[0] = LSB, v[7] = MSB).
// Fully unrolled scalar operations (zero dynamic local array indexing).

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
    let s0 = u64(a.v[0]) + 977lu;
    let s1 = u64(a.v[1]) + 1lu + (s0 >> 32u);
    let s2 = u64(a.v[2]) + (s1 >> 32u);
    let s3 = u64(a.v[3]) + (s2 >> 32u);
    let s4 = u64(a.v[4]) + (s3 >> 32u);
    let s5 = u64(a.v[5]) + (s4 >> 32u);
    let s6 = u64(a.v[6]) + (s5 >> 32u);
    let s7 = u64(a.v[7]) + (s6 >> 32u);
    return Fe(array<u32, 8>(u32(s0), u32(s1), u32(s2), u32(s3), u32(s4), u32(s5), u32(s6), u32(s7)));
}

fn fe_sub_omega(a: Fe) -> Fe {
    let d0 = u64(a.v[0]) - 977lu;
    let d1 = u64(a.v[1]) - 1lu - (d0 >> 63u);
    let d2 = u64(a.v[2]) - (d1 >> 63u);
    let d3 = u64(a.v[3]) - (d2 >> 63u);
    let d4 = u64(a.v[4]) - (d3 >> 63u);
    let d5 = u64(a.v[5]) - (d4 >> 63u);
    let d6 = u64(a.v[6]) - (d5 >> 63u);
    let d7 = u64(a.v[7]) - (d6 >> 63u);
    return Fe(array<u32, 8>(u32(d0), u32(d1), u32(d2), u32(d3), u32(d4), u32(d5), u32(d6), u32(d7)));
}

fn fe_add(a: Fe, b: Fe) -> Fe {
    let s0 = u64(a.v[0]) + u64(b.v[0]);
    let s1 = u64(a.v[1]) + u64(b.v[1]) + (s0 >> 32u);
    let s2 = u64(a.v[2]) + u64(b.v[2]) + (s1 >> 32u);
    let s3 = u64(a.v[3]) + u64(b.v[3]) + (s2 >> 32u);
    let s4 = u64(a.v[4]) + u64(b.v[4]) + (s3 >> 32u);
    let s5 = u64(a.v[5]) + u64(b.v[5]) + (s4 >> 32u);
    let s6 = u64(a.v[6]) + u64(b.v[6]) + (s5 >> 32u);
    let s7 = u64(a.v[7]) + u64(b.v[7]) + (s6 >> 32u);
    var r = Fe(array<u32, 8>(u32(s0), u32(s1), u32(s2), u32(s3), u32(s4), u32(s5), u32(s6), u32(s7)));
    if ((s7 >> 32u) != 0lu || fe_gte_p(r)) {
        r = fe_add_omega(r);
    }
    return r;
}

fn fe_sub(a: Fe, b: Fe) -> Fe {
    let d0 = u64(a.v[0]) - u64(b.v[0]);
    let d1 = u64(a.v[1]) - u64(b.v[1]) - (d0 >> 63u);
    let d2 = u64(a.v[2]) - u64(b.v[2]) - (d1 >> 63u);
    let d3 = u64(a.v[3]) - u64(b.v[3]) - (d2 >> 63u);
    let d4 = u64(a.v[4]) - u64(b.v[4]) - (d3 >> 63u);
    let d5 = u64(a.v[5]) - u64(b.v[5]) - (d4 >> 63u);
    let d6 = u64(a.v[6]) - u64(b.v[6]) - (d5 >> 63u);
    let d7 = u64(a.v[7]) - u64(b.v[7]) - (d6 >> 63u);
    var r = Fe(array<u32, 8>(u32(d0), u32(d1), u32(d2), u32(d3), u32(d4), u32(d5), u32(d6), u32(d7)));
    if ((d7 >> 63u) != 0lu) {
        r = fe_sub_omega(r);
    }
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
    let a0 = u64(a.v[0]); let b0 = u64(b.v[0]);
    let a1 = u64(a.v[1]); let b1 = u64(b.v[1]);
    let a2 = u64(a.v[2]); let b2 = u64(b.v[2]);
    let a3 = u64(a.v[3]); let b3 = u64(b.v[3]);
    let a4 = u64(a.v[4]); let b4 = u64(b.v[4]);
    let a5 = u64(a.v[5]); let b5 = u64(b.v[5]);
    let a6 = u64(a.v[6]); let b6 = u64(b.v[6]);
    let a7 = u64(a.v[7]); let b7 = u64(b.v[7]);
    var p: u64;
    var cl: u64;
    var ch: u64;
    var prev_hi: u64 = 0lu;
    var carry: u64 = 0lu;
    cl = carry + prev_hi; ch = 0lu;
    p = a0 * b0; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l0 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a0 * b1; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a1 * b0; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l1 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a0 * b2; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a1 * b1; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a2 * b0; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l2 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a0 * b3; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a1 * b2; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a2 * b1; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a3 * b0; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l3 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a0 * b4; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a1 * b3; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a2 * b2; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a3 * b1; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a4 * b0; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l4 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a0 * b5; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a1 * b4; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a2 * b3; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a3 * b2; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a4 * b1; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a5 * b0; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l5 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a0 * b6; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a1 * b5; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a2 * b4; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a3 * b3; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a4 * b2; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a5 * b1; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a6 * b0; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l6 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a0 * b7; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a1 * b6; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a2 * b5; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a3 * b4; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a4 * b3; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a5 * b2; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a6 * b1; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a7 * b0; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l7 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a1 * b7; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a2 * b6; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a3 * b5; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a4 * b4; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a5 * b3; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a6 * b2; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a7 * b1; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let h0 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a2 * b7; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a3 * b6; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a4 * b5; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a5 * b4; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a6 * b3; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a7 * b2; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let h1 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a3 * b7; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a4 * b6; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a5 * b5; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a6 * b4; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a7 * b3; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let h2 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a4 * b7; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a5 * b6; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a6 * b5; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a7 * b4; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let h3 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a5 * b7; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a6 * b6; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a7 * b5; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let h4 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a6 * b7; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    p = a7 * b6; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let h5 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    cl = carry + prev_hi; ch = 0lu;
    p = a7 * b7; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let h6 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    let h7 = carry + prev_hi;
    var t0 = l0 + h0 * 977lu + h7 * 977lu;
    var t1 = l1 + h1 * 977lu + h0 + h7;
    var t2 = l2 + h2 * 977lu + h1;
    var t3 = l3 + h3 * 977lu + h2;
    var t4 = l4 + h4 * 977lu + h3;
    var t5 = l5 + h5 * 977lu + h4;
    var t6 = l6 + h6 * 977lu + h5;
    var t7 = l7 + h7 * 977lu + h6;
    var c: u64 = 0lu;
    t0 += c; c = t0 >> 32u; t0 &= 0xFFFFFFFFlu;
    t1 += c; c = t1 >> 32u; t1 &= 0xFFFFFFFFlu;
    t2 += c; c = t2 >> 32u; t2 &= 0xFFFFFFFFlu;
    t3 += c; c = t3 >> 32u; t3 &= 0xFFFFFFFFlu;
    t4 += c; c = t4 >> 32u; t4 &= 0xFFFFFFFFlu;
    t5 += c; c = t5 >> 32u; t5 &= 0xFFFFFFFFlu;
    t6 += c; c = t6 >> 32u; t6 &= 0xFFFFFFFFlu;
    t7 += c; c = t7 >> 32u; t7 &= 0xFFFFFFFFlu;
    t0 += c * 977lu;
    t1 += c;
    c = 0lu;
    t0 += c; c = t0 >> 32u; t0 &= 0xFFFFFFFFlu;
    t1 += c; c = t1 >> 32u; t1 &= 0xFFFFFFFFlu;
    t2 += c; c = t2 >> 32u; t2 &= 0xFFFFFFFFlu;
    t3 += c; c = t3 >> 32u; t3 &= 0xFFFFFFFFlu;
    t4 += c; c = t4 >> 32u; t4 &= 0xFFFFFFFFlu;
    t5 += c; c = t5 >> 32u; t5 &= 0xFFFFFFFFlu;
    t6 += c; c = t6 >> 32u; t6 &= 0xFFFFFFFFlu;
    t7 += c; c = t7 >> 32u; t7 &= 0xFFFFFFFFlu;
    var r = Fe(array<u32, 8>(u32(t0), u32(t1), u32(t2), u32(t3), u32(t4), u32(t5), u32(t6), u32(t7)));
    if (c != 0lu || fe_gte_p(r)) { r = fe_add_omega(r); }
    return r;
}

fn fe_sqr(a: Fe) -> Fe {
    let a0 = u64(a.v[0]);
    let a1 = u64(a.v[1]);
    let a2 = u64(a.v[2]);
    let a3 = u64(a.v[3]);
    let a4 = u64(a.v[4]);
    let a5 = u64(a.v[5]);
    let a6 = u64(a.v[6]);
    let a7 = u64(a.v[7]);
    var p: u64;
    var dl: u64;
    var dh: u64;
    var cl: u64;
    var ch: u64;
    var prev_hi: u64 = 0lu;
    var carry: u64 = 0lu;
    dl = 0lu; dh = 0lu;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a0 * a0; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l0 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a0 * a1; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l1 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a0 * a2; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a1 * a1; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l2 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a0 * a3; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a1 * a2; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l3 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a0 * a4; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a1 * a3; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a2 * a2; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l4 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a0 * a5; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a1 * a4; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a2 * a3; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l5 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a0 * a6; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a1 * a5; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a2 * a4; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a3 * a3; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let l6 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a0 * a7; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a1 * a6; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a2 * a5; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a3 * a4; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let l7 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a1 * a7; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a2 * a6; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a3 * a5; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a4 * a4; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let h0 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a2 * a7; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a3 * a6; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a4 * a5; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let h1 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a3 * a7; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a4 * a6; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a5 * a5; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let h2 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a4 * a7; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    p = a5 * a6; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let h3 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a5 * a7; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a6 * a6; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let h4 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    p = a6 * a7; dl += p & 0xFFFFFFFFlu; dh += p >> 32u;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    let h5 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    dl = 0lu; dh = 0lu;
    cl = carry + prev_hi + (dl << 1u); ch = (dh << 1u);
    p = a7 * a7; cl += p & 0xFFFFFFFFlu; ch += p >> 32u;
    let h6 = cl & 0xFFFFFFFFlu;
    carry = cl >> 32u; prev_hi = ch;
    let h7 = carry + prev_hi;
    var t0 = l0 + h0 * 977lu + h7 * 977lu;
    var t1 = l1 + h1 * 977lu + h0 + h7;
    var t2 = l2 + h2 * 977lu + h1;
    var t3 = l3 + h3 * 977lu + h2;
    var t4 = l4 + h4 * 977lu + h3;
    var t5 = l5 + h5 * 977lu + h4;
    var t6 = l6 + h6 * 977lu + h5;
    var t7 = l7 + h7 * 977lu + h6;
    var c: u64 = 0lu;
    t0 += c; c = t0 >> 32u; t0 &= 0xFFFFFFFFlu;
    t1 += c; c = t1 >> 32u; t1 &= 0xFFFFFFFFlu;
    t2 += c; c = t2 >> 32u; t2 &= 0xFFFFFFFFlu;
    t3 += c; c = t3 >> 32u; t3 &= 0xFFFFFFFFlu;
    t4 += c; c = t4 >> 32u; t4 &= 0xFFFFFFFFlu;
    t5 += c; c = t5 >> 32u; t5 &= 0xFFFFFFFFlu;
    t6 += c; c = t6 >> 32u; t6 &= 0xFFFFFFFFlu;
    t7 += c; c = t7 >> 32u; t7 &= 0xFFFFFFFFlu;
    t0 += c * 977lu;
    t1 += c;
    c = 0lu;
    t0 += c; c = t0 >> 32u; t0 &= 0xFFFFFFFFlu;
    t1 += c; c = t1 >> 32u; t1 &= 0xFFFFFFFFlu;
    t2 += c; c = t2 >> 32u; t2 &= 0xFFFFFFFFlu;
    t3 += c; c = t3 >> 32u; t3 &= 0xFFFFFFFFlu;
    t4 += c; c = t4 >> 32u; t4 &= 0xFFFFFFFFlu;
    t5 += c; c = t5 >> 32u; t5 &= 0xFFFFFFFFlu;
    t6 += c; c = t6 >> 32u; t6 &= 0xFFFFFFFFlu;
    t7 += c; c = t7 >> 32u; t7 &= 0xFFFFFFFFlu;
    var r = Fe(array<u32, 8>(u32(t0), u32(t1), u32(t2), u32(t3), u32(t4), u32(t5), u32(t6), u32(t7)));
    if (c != 0lu || fe_gte_p(r)) { r = fe_add_omega(r); }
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
