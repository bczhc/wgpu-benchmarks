// Specialized SHA-256 (33-byte compressed pubkey), RIPEMD-160 (32-byte digest),
// and Bech32 P2WPKH polymod helpers.

struct Hash160 {
    h: array<u32, 5>,
}

fn rotr32(x: u32, n: u32) -> u32 {
    return (x >> n) | (x << (32u - n));
}

fn rotl32(x: u32, n: u32) -> u32 {
    return (x << n) | (x >> (32u - n));
}

fn bswap32(x: u32) -> u32 {
    return ((x & 0x000000FFu) << 24u) |
           ((x & 0x0000FF00u) << 8u) |
           ((x & 0x00FF0000u) >> 8u) |
           ((x & 0xFF000000u) >> 24u);
}

fn sha256_s0(x: u32) -> u32 {
    return rotr32(x, 7u) ^ rotr32(x, 18u) ^ (x >> 3u);
}

fn sha256_s1(x: u32) -> u32 {
    return rotr32(x, 17u) ^ rotr32(x, 19u) ^ (x >> 10u);
}

fn sha256_S0(x: u32) -> u32 {
    return rotr32(x, 2u) ^ rotr32(x, 13u) ^ rotr32(x, 22u);
}

fn sha256_S1(x: u32) -> u32 {
    return rotr32(x, 6u) ^ rotr32(x, 11u) ^ rotr32(x, 25u);
}

fn pubkey_to_hash160_be(x: Fe, prefix: u32) -> Hash160 {
    var w0: u32 = (prefix << 24u) | (x.v[7] >> 8u);
    var w1: u32 = (x.v[7] << 24u) | (x.v[6] >> 8u);
    var w2: u32 = (x.v[6] << 24u) | (x.v[5] >> 8u);
    var w3: u32 = (x.v[5] << 24u) | (x.v[4] >> 8u);
    var w4: u32 = (x.v[4] << 24u) | (x.v[3] >> 8u);
    var w5: u32 = (x.v[3] << 24u) | (x.v[2] >> 8u);
    var w6: u32 = (x.v[2] << 24u) | (x.v[1] >> 8u);
    var w7: u32 = (x.v[1] << 24u) | (x.v[0] >> 8u);
    var w8: u32 = (x.v[0] << 24u) | 0x00800000u;
    var w9: u32 = 0u;
    var w10: u32 = 0u;
    var w11: u32 = 0u;
    var w12: u32 = 0u;
    var w13: u32 = 0u;
    var w14: u32 = 0u;
    var w15: u32 = 264u;

    var a: u32 = 0x6a09e667u;
    var b: u32 = 0xbb67ae85u;
    var c: u32 = 0x3c6ef372u;
    var d: u32 = 0xa54ff53au;
    var e: u32 = 0x510e527fu;
    var f: u32 = 0x9b05688cu;
    var g: u32 = 0x1f83d9abu;
    var h: u32 = 0x5be0cd19u;
    var t1: u32;
    var t2: u32;

    t1 = h + sha256_S1(e) + (g ^ (e & (f ^ g))) + 0x428a2f98u + w0; t2 = sha256_S0(a) + ((a & b) | (c & (a | b))); d += t1; h = t1 + t2;
    t1 = g + sha256_S1(d) + (f ^ (d & (e ^ f))) + 0x71374491u + w1; t2 = sha256_S0(h) + ((h & a) | (b & (h | a))); c += t1; g = t1 + t2;
    t1 = f + sha256_S1(c) + (e ^ (c & (d ^ e))) + 0xb5c0fbcfu + w2; t2 = sha256_S0(g) + ((g & h) | (a & (g | h))); b += t1; f = t1 + t2;
    t1 = e + sha256_S1(b) + (d ^ (b & (c ^ d))) + 0xe9b5dba5u + w3; t2 = sha256_S0(f) + ((f & g) | (h & (f | g))); a += t1; e = t1 + t2;
    t1 = d + sha256_S1(a) + (c ^ (a & (b ^ c))) + 0x3956c25bu + w4; t2 = sha256_S0(e) + ((e & f) | (g & (e | f))); h += t1; d = t1 + t2;
    t1 = c + sha256_S1(h) + (b ^ (h & (a ^ b))) + 0x59f111f1u + w5; t2 = sha256_S0(d) + ((d & e) | (f & (d | e))); g += t1; c = t1 + t2;
    t1 = b + sha256_S1(g) + (a ^ (g & (h ^ a))) + 0x923f82a4u + w6; t2 = sha256_S0(c) + ((c & d) | (e & (c | d))); f += t1; b = t1 + t2;
    t1 = a + sha256_S1(f) + (h ^ (f & (g ^ h))) + 0xab1c5ed5u + w7; t2 = sha256_S0(b) + ((b & c) | (d & (b | c))); e += t1; a = t1 + t2;
    t1 = h + sha256_S1(e) + (g ^ (e & (f ^ g))) + 0xd807aa98u + w8; t2 = sha256_S0(a) + ((a & b) | (c & (a | b))); d += t1; h = t1 + t2;
    t1 = g + sha256_S1(d) + (f ^ (d & (e ^ f))) + 0x12835b01u; t2 = sha256_S0(h) + ((h & a) | (b & (h | a))); c += t1; g = t1 + t2;
    t1 = f + sha256_S1(c) + (e ^ (c & (d ^ e))) + 0x243185beu; t2 = sha256_S0(g) + ((g & h) | (a & (g | h))); b += t1; f = t1 + t2;
    t1 = e + sha256_S1(b) + (d ^ (b & (c ^ d))) + 0x550c7dc3u; t2 = sha256_S0(f) + ((f & g) | (h & (f | g))); a += t1; e = t1 + t2;
    t1 = d + sha256_S1(a) + (c ^ (a & (b ^ c))) + 0x72be5d74u; t2 = sha256_S0(e) + ((e & f) | (g & (e | f))); h += t1; d = t1 + t2;
    t1 = c + sha256_S1(h) + (b ^ (h & (a ^ b))) + 0x80deb1feu; t2 = sha256_S0(d) + ((d & e) | (f & (d | e))); g += t1; c = t1 + t2;
    t1 = b + sha256_S1(g) + (a ^ (g & (h ^ a))) + 0x9bdc06a7u; t2 = sha256_S0(c) + ((c & d) | (e & (c | d))); f += t1; b = t1 + t2;
    t1 = a + sha256_S1(f) + (h ^ (f & (g ^ h))) + 0xc19bf174u + 264u; t2 = sha256_S0(b) + ((b & c) | (d & (b | c))); e += t1; a = t1 + t2;
    w0 = w0 + sha256_s0(w1);
    t1 = h + sha256_S1(e) + (g ^ (e & (f ^ g))) + 0xe49b69c1u + w0; t2 = sha256_S0(a) + ((a & b) | (c & (a | b))); d += t1; h = t1 + t2;
    w1 = w1 + sha256_s0(w2) + 0x00a50000u;
    t1 = g + sha256_S1(d) + (f ^ (d & (e ^ f))) + 0xefbe4786u + w1; t2 = sha256_S0(h) + ((h & a) | (b & (h | a))); c += t1; g = t1 + t2;
    w2 = w2 + sha256_s0(w3) + sha256_s1(w0);
    t1 = f + sha256_S1(c) + (e ^ (c & (d ^ e))) + 0x0fc19dc6u + w2; t2 = sha256_S0(g) + ((g & h) | (a & (g | h))); b += t1; f = t1 + t2;
    w3 = w3 + sha256_s0(w4) + sha256_s1(w1);
    t1 = e + sha256_S1(b) + (d ^ (b & (c ^ d))) + 0x240ca1ccu + w3; t2 = sha256_S0(f) + ((f & g) | (h & (f | g))); a += t1; e = t1 + t2;
    w4 = w4 + sha256_s0(w5) + sha256_s1(w2);
    t1 = d + sha256_S1(a) + (c ^ (a & (b ^ c))) + 0x2de92c6fu + w4; t2 = sha256_S0(e) + ((e & f) | (g & (e | f))); h += t1; d = t1 + t2;
    w5 = w5 + sha256_s0(w6) + sha256_s1(w3);
    t1 = c + sha256_S1(h) + (b ^ (h & (a ^ b))) + 0x4a7484aau + w5; t2 = sha256_S0(d) + ((d & e) | (f & (d | e))); g += t1; c = t1 + t2;
    w6 = w6 + sha256_s0(w7) + w15 + sha256_s1(w4);
    t1 = b + sha256_S1(g) + (a ^ (g & (h ^ a))) + 0x5cb0a9dcu + w6; t2 = sha256_S0(c) + ((c & d) | (e & (c | d))); f += t1; b = t1 + t2;
    w7 = w7 + sha256_s0(w8) + w0 + sha256_s1(w5);
    t1 = a + sha256_S1(f) + (h ^ (f & (g ^ h))) + 0x76f988dau + w7; t2 = sha256_S0(b) + ((b & c) | (d & (b | c))); e += t1; a = t1 + t2;
    w8 = w8 + sha256_s0(w9) + w1 + sha256_s1(w6);
    t1 = h + sha256_S1(e) + (g ^ (e & (f ^ g))) + 0x983e5152u + w8; t2 = sha256_S0(a) + ((a & b) | (c & (a | b))); d += t1; h = t1 + t2;
    w9 = sha256_s0(w10) + w2 + sha256_s1(w7);
    t1 = g + sha256_S1(d) + (f ^ (d & (e ^ f))) + 0xa831c66du + w9; t2 = sha256_S0(h) + ((h & a) | (b & (h | a))); c += t1; g = t1 + t2;
    w10 = sha256_s0(w11) + w3 + sha256_s1(w8);
    t1 = f + sha256_S1(c) + (e ^ (c & (d ^ e))) + 0xb00327c8u + w10; t2 = sha256_S0(g) + ((g & h) | (a & (g | h))); b += t1; f = t1 + t2;
    w11 = sha256_s0(w12) + w4 + sha256_s1(w9);
    t1 = e + sha256_S1(b) + (d ^ (b & (c ^ d))) + 0xbf597fc7u + w11; t2 = sha256_S0(f) + ((f & g) | (h & (f | g))); a += t1; e = t1 + t2;
    w12 = sha256_s0(w13) + w5 + sha256_s1(w10);
    t1 = d + sha256_S1(a) + (c ^ (a & (b ^ c))) + 0xc6e00bf3u + w12; t2 = sha256_S0(e) + ((e & f) | (g & (e | f))); h += t1; d = t1 + t2;
    w13 = sha256_s0(w14) + w6 + sha256_s1(w11);
    t1 = c + sha256_S1(h) + (b ^ (h & (a ^ b))) + 0xd5a79147u + w13; t2 = sha256_S0(d) + ((d & e) | (f & (d | e))); g += t1; c = t1 + t2;
    w14 = sha256_s0(w15) + w7 + sha256_s1(w12);
    t1 = b + sha256_S1(g) + (a ^ (g & (h ^ a))) + 0x06ca6351u + w14; t2 = sha256_S0(c) + ((c & d) | (e & (c | d))); f += t1; b = t1 + t2;
    w15 = w15 + sha256_s0(w0) + w8 + sha256_s1(w13);
    t1 = a + sha256_S1(f) + (h ^ (f & (g ^ h))) + 0x14292967u + w15; t2 = sha256_S0(b) + ((b & c) | (d & (b | c))); e += t1; a = t1 + t2;
    w0 = w0 + sha256_s0(w1) + w9 + sha256_s1(w14);
    t1 = h + sha256_S1(e) + (g ^ (e & (f ^ g))) + 0x27b70a85u + w0; t2 = sha256_S0(a) + ((a & b) | (c & (a | b))); d += t1; h = t1 + t2;
    w1 = w1 + sha256_s0(w2) + w10 + sha256_s1(w15);
    t1 = g + sha256_S1(d) + (f ^ (d & (e ^ f))) + 0x2e1b2138u + w1; t2 = sha256_S0(h) + ((h & a) | (b & (h | a))); c += t1; g = t1 + t2;
    w2 = w2 + sha256_s0(w3) + w11 + sha256_s1(w0);
    t1 = f + sha256_S1(c) + (e ^ (c & (d ^ e))) + 0x4d2c6dfcu + w2; t2 = sha256_S0(g) + ((g & h) | (a & (g | h))); b += t1; f = t1 + t2;
    w3 = w3 + sha256_s0(w4) + w12 + sha256_s1(w1);
    t1 = e + sha256_S1(b) + (d ^ (b & (c ^ d))) + 0x53380d13u + w3; t2 = sha256_S0(f) + ((f & g) | (h & (f | g))); a += t1; e = t1 + t2;
    w4 = w4 + sha256_s0(w5) + w13 + sha256_s1(w2);
    t1 = d + sha256_S1(a) + (c ^ (a & (b ^ c))) + 0x650a7354u + w4; t2 = sha256_S0(e) + ((e & f) | (g & (e | f))); h += t1; d = t1 + t2;
    w5 = w5 + sha256_s0(w6) + w14 + sha256_s1(w3);
    t1 = c + sha256_S1(h) + (b ^ (h & (a ^ b))) + 0x766a0abbu + w5; t2 = sha256_S0(d) + ((d & e) | (f & (d | e))); g += t1; c = t1 + t2;
    w6 = w6 + sha256_s0(w7) + w15 + sha256_s1(w4);
    t1 = b + sha256_S1(g) + (a ^ (g & (h ^ a))) + 0x81c2c92eu + w6; t2 = sha256_S0(c) + ((c & d) | (e & (c | d))); f += t1; b = t1 + t2;
    w7 = w7 + sha256_s0(w8) + w0 + sha256_s1(w5);
    t1 = a + sha256_S1(f) + (h ^ (f & (g ^ h))) + 0x92722c85u + w7; t2 = sha256_S0(b) + ((b & c) | (d & (b | c))); e += t1; a = t1 + t2;
    w8 = w8 + sha256_s0(w9) + w1 + sha256_s1(w6);
    t1 = h + sha256_S1(e) + (g ^ (e & (f ^ g))) + 0xa2bfe8a1u + w8; t2 = sha256_S0(a) + ((a & b) | (c & (a | b))); d += t1; h = t1 + t2;
    w9 = w9 + sha256_s0(w10) + w2 + sha256_s1(w7);
    t1 = g + sha256_S1(d) + (f ^ (d & (e ^ f))) + 0xa81a664bu + w9; t2 = sha256_S0(h) + ((h & a) | (b & (h | a))); c += t1; g = t1 + t2;
    w10 = w10 + sha256_s0(w11) + w3 + sha256_s1(w8);
    t1 = f + sha256_S1(c) + (e ^ (c & (d ^ e))) + 0xc24b8b70u + w10; t2 = sha256_S0(g) + ((g & h) | (a & (g | h))); b += t1; f = t1 + t2;
    w11 = w11 + sha256_s0(w12) + w4 + sha256_s1(w9);
    t1 = e + sha256_S1(b) + (d ^ (b & (c ^ d))) + 0xc76c51a3u + w11; t2 = sha256_S0(f) + ((f & g) | (h & (f | g))); a += t1; e = t1 + t2;
    w12 = w12 + sha256_s0(w13) + w5 + sha256_s1(w10);
    t1 = d + sha256_S1(a) + (c ^ (a & (b ^ c))) + 0xd192e819u + w12; t2 = sha256_S0(e) + ((e & f) | (g & (e | f))); h += t1; d = t1 + t2;
    w13 = w13 + sha256_s0(w14) + w6 + sha256_s1(w11);
    t1 = c + sha256_S1(h) + (b ^ (h & (a ^ b))) + 0xd6990624u + w13; t2 = sha256_S0(d) + ((d & e) | (f & (d | e))); g += t1; c = t1 + t2;
    w14 = w14 + sha256_s0(w15) + w7 + sha256_s1(w12);
    t1 = b + sha256_S1(g) + (a ^ (g & (h ^ a))) + 0xf40e3585u + w14; t2 = sha256_S0(c) + ((c & d) | (e & (c | d))); f += t1; b = t1 + t2;
    w15 = w15 + sha256_s0(w0) + w8 + sha256_s1(w13);
    t1 = a + sha256_S1(f) + (h ^ (f & (g ^ h))) + 0x106aa070u + w15; t2 = sha256_S0(b) + ((b & c) | (d & (b | c))); e += t1; a = t1 + t2;
    w0 = w0 + sha256_s0(w1) + w9 + sha256_s1(w14);
    t1 = h + sha256_S1(e) + (g ^ (e & (f ^ g))) + 0x19a4c116u + w0; t2 = sha256_S0(a) + ((a & b) | (c & (a | b))); d += t1; h = t1 + t2;
    w1 = w1 + sha256_s0(w2) + w10 + sha256_s1(w15);
    t1 = g + sha256_S1(d) + (f ^ (d & (e ^ f))) + 0x1e376c08u + w1; t2 = sha256_S0(h) + ((h & a) | (b & (h | a))); c += t1; g = t1 + t2;
    w2 = w2 + sha256_s0(w3) + w11 + sha256_s1(w0);
    t1 = f + sha256_S1(c) + (e ^ (c & (d ^ e))) + 0x2748774cu + w2; t2 = sha256_S0(g) + ((g & h) | (a & (g | h))); b += t1; f = t1 + t2;
    w3 = w3 + sha256_s0(w4) + w12 + sha256_s1(w1);
    t1 = e + sha256_S1(b) + (d ^ (b & (c ^ d))) + 0x34b0bcb5u + w3; t2 = sha256_S0(f) + ((f & g) | (h & (f | g))); a += t1; e = t1 + t2;
    w4 = w4 + sha256_s0(w5) + w13 + sha256_s1(w2);
    t1 = d + sha256_S1(a) + (c ^ (a & (b ^ c))) + 0x391c0cb3u + w4; t2 = sha256_S0(e) + ((e & f) | (g & (e | f))); h += t1; d = t1 + t2;
    w5 = w5 + sha256_s0(w6) + w14 + sha256_s1(w3);
    t1 = c + sha256_S1(h) + (b ^ (h & (a ^ b))) + 0x4ed8aa4au + w5; t2 = sha256_S0(d) + ((d & e) | (f & (d | e))); g += t1; c = t1 + t2;
    w6 = w6 + sha256_s0(w7) + w15 + sha256_s1(w4);
    t1 = b + sha256_S1(g) + (a ^ (g & (h ^ a))) + 0x5b9cca4fu + w6; t2 = sha256_S0(c) + ((c & d) | (e & (c | d))); f += t1; b = t1 + t2;
    w7 = w7 + sha256_s0(w8) + w0 + sha256_s1(w5);
    t1 = a + sha256_S1(f) + (h ^ (f & (g ^ h))) + 0x682e6ff3u + w7; t2 = sha256_S0(b) + ((b & c) | (d & (b | c))); e += t1; a = t1 + t2;
    w8 = w8 + sha256_s0(w9) + w1 + sha256_s1(w6);
    t1 = h + sha256_S1(e) + (g ^ (e & (f ^ g))) + 0x748f82eeu + w8; t2 = sha256_S0(a) + ((a & b) | (c & (a | b))); d += t1; h = t1 + t2;
    w9 = w9 + sha256_s0(w10) + w2 + sha256_s1(w7);
    t1 = g + sha256_S1(d) + (f ^ (d & (e ^ f))) + 0x78a5636fu + w9; t2 = sha256_S0(h) + ((h & a) | (b & (h | a))); c += t1; g = t1 + t2;
    w10 = w10 + sha256_s0(w11) + w3 + sha256_s1(w8);
    t1 = f + sha256_S1(c) + (e ^ (c & (d ^ e))) + 0x84c87814u + w10; t2 = sha256_S0(g) + ((g & h) | (a & (g | h))); b += t1; f = t1 + t2;
    w11 = w11 + sha256_s0(w12) + w4 + sha256_s1(w9);
    t1 = e + sha256_S1(b) + (d ^ (b & (c ^ d))) + 0x8cc70208u + w11; t2 = sha256_S0(f) + ((f & g) | (h & (f | g))); a += t1; e = t1 + t2;
    w12 = w12 + sha256_s0(w13) + w5 + sha256_s1(w10);
    t1 = d + sha256_S1(a) + (c ^ (a & (b ^ c))) + 0x90befffau + w12; t2 = sha256_S0(e) + ((e & f) | (g & (e | f))); h += t1; d = t1 + t2;
    w13 = w13 + sha256_s0(w14) + w6 + sha256_s1(w11);
    t1 = c + sha256_S1(h) + (b ^ (h & (a ^ b))) + 0xa4506cebu + w13; t2 = sha256_S0(d) + ((d & e) | (f & (d | e))); g += t1; c = t1 + t2;
    w14 = w14 + sha256_s0(w15) + w7 + sha256_s1(w12);
    t1 = b + sha256_S1(g) + (a ^ (g & (h ^ a))) + 0xbef9a3f7u + w14; t2 = sha256_S0(c) + ((c & d) | (e & (c | d))); f += t1; b = t1 + t2;
    w15 = w15 + sha256_s0(w0) + w8 + sha256_s1(w13);
    t1 = a + sha256_S1(f) + (h ^ (f & (g ^ h))) + 0xc67178f2u + w15; t2 = sha256_S0(b) + ((b & c) | (d & (b | c))); e += t1; a = t1 + t2;

    let x0 = bswap32(a + 0x6a09e667u);
    let x1 = bswap32(b + 0xbb67ae85u);
    let x2 = bswap32(c + 0x3c6ef372u);
    let x3 = bswap32(d + 0xa54ff53au);
    let x4 = bswap32(e + 0x510e527fu);
    let x5 = bswap32(f + 0x9b05688cu);
    let x6 = bswap32(g + 0x1f83d9abu);
    let x7 = bswap32(h + 0x5be0cd19u);

    var al: u32 = 0x67452301u;
    var bl: u32 = 0xEFCDAB89u;
    var cl: u32 = 0x98BADCFEu;
    var dl: u32 = 0x10325476u;
    var el: u32 = 0xC3D2E1F0u;

    al = rotl32(al + (bl ^ cl ^ dl) + x0, 11u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (al ^ bl ^ cl) + x1, 14u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (el ^ al ^ bl) + x2, 15u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (dl ^ el ^ al) + x3, 12u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (cl ^ dl ^ el) + x4, 5u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (bl ^ cl ^ dl) + x5, 8u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (al ^ bl ^ cl) + x6, 7u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (el ^ al ^ bl) + x7, 9u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (dl ^ el ^ al) + 0x00000080u, 11u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (cl ^ dl ^ el), 13u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (bl ^ cl ^ dl), 14u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (al ^ bl ^ cl), 15u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (el ^ al ^ bl), 6u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (dl ^ el ^ al), 7u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (cl ^ dl ^ el) + 256u, 9u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (bl ^ cl ^ dl), 8u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (cl ^ (al & (bl ^ cl))) + x7 + 0x5a827999u, 7u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (bl ^ (el & (al ^ bl))) + x4 + 0x5a827999u, 6u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (al ^ (dl & (el ^ al))) + 0x5a827999u, 8u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (el ^ (cl & (dl ^ el))) + x1 + 0x5a827999u, 13u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (dl ^ (bl & (cl ^ dl))) + 0x5a827999u, 11u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (cl ^ (al & (bl ^ cl))) + x6 + 0x5a827999u, 9u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (bl ^ (el & (al ^ bl))) + 0x5a827999u, 7u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (al ^ (dl & (el ^ al))) + x3 + 0x5a827999u, 15u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (el ^ (cl & (dl ^ el))) + 0x5a827999u, 7u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (dl ^ (bl & (cl ^ dl))) + x0 + 0x5a827999u, 12u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (cl ^ (al & (bl ^ cl))) + 0x5a827999u, 15u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (bl ^ (el & (al ^ bl))) + x5 + 0x5a827999u, 9u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (al ^ (dl & (el ^ al))) + x2 + 0x5a827999u, 11u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (el ^ (cl & (dl ^ el))) + 256u + 0x5a827999u, 7u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (dl ^ (bl & (cl ^ dl))) + 0x5a827999u, 13u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (cl ^ (al & (bl ^ cl))) + 0x00000080u + 0x5a827999u, 12u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + ((el | (~al)) ^ bl) + x3 + 0x6ed9eba1u, 11u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + ((dl | (~el)) ^ al) + 0x6ed9eba1u, 13u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + ((cl | (~dl)) ^ el) + 256u + 0x6ed9eba1u, 6u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + ((bl | (~cl)) ^ dl) + x4 + 0x6ed9eba1u, 7u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + ((al | (~bl)) ^ cl) + 0x6ed9eba1u, 14u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + ((el | (~al)) ^ bl) + 0x6ed9eba1u, 9u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + ((dl | (~el)) ^ al) + 0x00000080u + 0x6ed9eba1u, 13u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + ((cl | (~dl)) ^ el) + x1 + 0x6ed9eba1u, 15u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + ((bl | (~cl)) ^ dl) + x2 + 0x6ed9eba1u, 14u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + ((al | (~bl)) ^ cl) + x7 + 0x6ed9eba1u, 8u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + ((el | (~al)) ^ bl) + x0 + 0x6ed9eba1u, 13u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + ((dl | (~el)) ^ al) + x6 + 0x6ed9eba1u, 6u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + ((cl | (~dl)) ^ el) + 0x6ed9eba1u, 5u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + ((bl | (~cl)) ^ dl) + 0x6ed9eba1u, 12u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + ((al | (~bl)) ^ cl) + x5 + 0x6ed9eba1u, 7u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + ((el | (~al)) ^ bl) + 0x6ed9eba1u, 5u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (el ^ (al & (dl ^ el))) + x1 + 0x8f1bbcdcu, 11u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (dl ^ (el & (cl ^ dl))) + 0x8f1bbcdcu, 12u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (cl ^ (dl & (bl ^ cl))) + 0x8f1bbcdcu, 14u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (bl ^ (cl & (al ^ bl))) + 0x8f1bbcdcu, 15u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (al ^ (bl & (el ^ al))) + x0 + 0x8f1bbcdcu, 14u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (el ^ (al & (dl ^ el))) + 0x00000080u + 0x8f1bbcdcu, 15u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (dl ^ (el & (cl ^ dl))) + 0x8f1bbcdcu, 9u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (cl ^ (dl & (bl ^ cl))) + x4 + 0x8f1bbcdcu, 8u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (bl ^ (cl & (al ^ bl))) + 0x8f1bbcdcu, 9u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (al ^ (bl & (el ^ al))) + x3 + 0x8f1bbcdcu, 14u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (el ^ (al & (dl ^ el))) + x7 + 0x8f1bbcdcu, 5u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (dl ^ (el & (cl ^ dl))) + 0x8f1bbcdcu, 6u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (cl ^ (dl & (bl ^ cl))) + 256u + 0x8f1bbcdcu, 8u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (bl ^ (cl & (al ^ bl))) + x5 + 0x8f1bbcdcu, 6u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (al ^ (bl & (el ^ al))) + x6 + 0x8f1bbcdcu, 5u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (el ^ (al & (dl ^ el))) + x2 + 0x8f1bbcdcu, 12u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (cl ^ (dl | (~el))) + x4 + 0xa953fd4eu, 9u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (bl ^ (cl | (~dl))) + x0 + 0xa953fd4eu, 15u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (al ^ (bl | (~cl))) + x5 + 0xa953fd4eu, 5u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (el ^ (al | (~bl))) + 0xa953fd4eu, 11u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (dl ^ (el | (~al))) + x7 + 0xa953fd4eu, 6u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (cl ^ (dl | (~el))) + 0xa953fd4eu, 8u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (bl ^ (cl | (~dl))) + x2 + 0xa953fd4eu, 13u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (al ^ (bl | (~cl))) + 0xa953fd4eu, 12u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (el ^ (al | (~bl))) + 256u + 0xa953fd4eu, 5u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (dl ^ (el | (~al))) + x1 + 0xa953fd4eu, 12u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (cl ^ (dl | (~el))) + x3 + 0xa953fd4eu, 13u) + al; dl = rotl32(dl, 10u);
    al = rotl32(al + (bl ^ (cl | (~dl))) + 0x00000080u + 0xa953fd4eu, 14u) + el; cl = rotl32(cl, 10u);
    el = rotl32(el + (al ^ (bl | (~cl))) + 0xa953fd4eu, 11u) + dl; bl = rotl32(bl, 10u);
    dl = rotl32(dl + (el ^ (al | (~bl))) + x6 + 0xa953fd4eu, 8u) + cl; al = rotl32(al, 10u);
    cl = rotl32(cl + (dl ^ (el | (~al))) + 0xa953fd4eu, 5u) + bl; el = rotl32(el, 10u);
    bl = rotl32(bl + (cl ^ (dl | (~el))) + 0xa953fd4eu, 6u) + al; dl = rotl32(dl, 10u);

    var ar: u32 = 0x67452301u;
    var br: u32 = 0xEFCDAB89u;
    var cr: u32 = 0x98BADCFEu;
    var dr: u32 = 0x10325476u;
    var er: u32 = 0xC3D2E1F0u;

    ar = rotl32(ar + (br ^ (cr | (~dr))) + x5 + 0x50a28be6u, 8u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (ar ^ (br | (~cr))) + 256u + 0x50a28be6u, 9u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (er ^ (ar | (~br))) + x7 + 0x50a28be6u, 9u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (dr ^ (er | (~ar))) + x0 + 0x50a28be6u, 11u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (cr ^ (dr | (~er))) + 0x50a28be6u, 13u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (br ^ (cr | (~dr))) + x2 + 0x50a28be6u, 15u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (ar ^ (br | (~cr))) + 0x50a28be6u, 15u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (er ^ (ar | (~br))) + x4 + 0x50a28be6u, 5u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (dr ^ (er | (~ar))) + 0x50a28be6u, 7u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (cr ^ (dr | (~er))) + x6 + 0x50a28be6u, 7u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (br ^ (cr | (~dr))) + 0x50a28be6u, 8u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (ar ^ (br | (~cr))) + 0x00000080u + 0x50a28be6u, 11u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (er ^ (ar | (~br))) + x1 + 0x50a28be6u, 14u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (dr ^ (er | (~ar))) + 0x50a28be6u, 14u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (cr ^ (dr | (~er))) + x3 + 0x50a28be6u, 12u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (br ^ (cr | (~dr))) + 0x50a28be6u, 6u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (br ^ (cr & (ar ^ br))) + x6 + 0x5c4dd124u, 9u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (ar ^ (br & (er ^ ar))) + 0x5c4dd124u, 13u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (er ^ (ar & (dr ^ er))) + x3 + 0x5c4dd124u, 15u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (dr ^ (er & (cr ^ dr))) + x7 + 0x5c4dd124u, 7u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (cr ^ (dr & (br ^ cr))) + x0 + 0x5c4dd124u, 12u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (br ^ (cr & (ar ^ br))) + 0x5c4dd124u, 8u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (ar ^ (br & (er ^ ar))) + x5 + 0x5c4dd124u, 9u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (er ^ (ar & (dr ^ er))) + 0x5c4dd124u, 11u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (dr ^ (er & (cr ^ dr))) + 256u + 0x5c4dd124u, 7u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (cr ^ (dr & (br ^ cr))) + 0x5c4dd124u, 7u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (br ^ (cr & (ar ^ br))) + 0x00000080u + 0x5c4dd124u, 12u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (ar ^ (br & (er ^ ar))) + 0x5c4dd124u, 7u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (er ^ (ar & (dr ^ er))) + x4 + 0x5c4dd124u, 6u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (dr ^ (er & (cr ^ dr))) + 0x5c4dd124u, 15u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (cr ^ (dr & (br ^ cr))) + x1 + 0x5c4dd124u, 13u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (br ^ (cr & (ar ^ br))) + x2 + 0x5c4dd124u, 11u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + ((er | (~ar)) ^ br) + 0x6d703ef3u, 9u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + ((dr | (~er)) ^ ar) + x5 + 0x6d703ef3u, 7u) + br; er = rotl32(er, 10u);
    br = rotl32(br + ((cr | (~dr)) ^ er) + x1 + 0x6d703ef3u, 15u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + ((br | (~cr)) ^ dr) + x3 + 0x6d703ef3u, 11u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + ((ar | (~br)) ^ cr) + x7 + 0x6d703ef3u, 8u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + ((er | (~ar)) ^ br) + 256u + 0x6d703ef3u, 6u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + ((dr | (~er)) ^ ar) + x6 + 0x6d703ef3u, 6u) + br; er = rotl32(er, 10u);
    br = rotl32(br + ((cr | (~dr)) ^ er) + 0x6d703ef3u, 14u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + ((br | (~cr)) ^ dr) + 0x6d703ef3u, 12u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + ((ar | (~br)) ^ cr) + 0x00000080u + 0x6d703ef3u, 13u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + ((er | (~ar)) ^ br) + 0x6d703ef3u, 5u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + ((dr | (~er)) ^ ar) + x2 + 0x6d703ef3u, 14u) + br; er = rotl32(er, 10u);
    br = rotl32(br + ((cr | (~dr)) ^ er) + 0x6d703ef3u, 13u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + ((br | (~cr)) ^ dr) + x0 + 0x6d703ef3u, 13u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + ((ar | (~br)) ^ cr) + x4 + 0x6d703ef3u, 7u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + ((er | (~ar)) ^ br) + 0x6d703ef3u, 5u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (ar ^ (dr & (er ^ ar))) + 0x00000080u + 0x7a6d76e9u, 15u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (er ^ (cr & (dr ^ er))) + x6 + 0x7a6d76e9u, 5u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (dr ^ (br & (cr ^ dr))) + x4 + 0x7a6d76e9u, 8u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (cr ^ (ar & (br ^ cr))) + x1 + 0x7a6d76e9u, 11u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (br ^ (er & (ar ^ br))) + x3 + 0x7a6d76e9u, 14u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (ar ^ (dr & (er ^ ar))) + 0x7a6d76e9u, 14u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (er ^ (cr & (dr ^ er))) + 0x7a6d76e9u, 6u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (dr ^ (br & (cr ^ dr))) + x0 + 0x7a6d76e9u, 14u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (cr ^ (ar & (br ^ cr))) + x5 + 0x7a6d76e9u, 6u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (br ^ (er & (ar ^ br))) + 0x7a6d76e9u, 9u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (ar ^ (dr & (er ^ ar))) + x2 + 0x7a6d76e9u, 12u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (er ^ (cr & (dr ^ er))) + 0x7a6d76e9u, 9u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (dr ^ (br & (cr ^ dr))) + 0x7a6d76e9u, 12u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (cr ^ (ar & (br ^ cr))) + x7 + 0x7a6d76e9u, 5u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (br ^ (er & (ar ^ br))) + 0x7a6d76e9u, 15u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (ar ^ (dr & (er ^ ar))) + 256u + 0x7a6d76e9u, 8u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (cr ^ dr ^ er), 8u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (br ^ cr ^ dr), 5u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (ar ^ br ^ cr), 12u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (er ^ ar ^ br) + x4, 9u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (dr ^ er ^ ar) + x1, 12u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (cr ^ dr ^ er) + x5, 5u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (br ^ cr ^ dr) + 0x00000080u, 14u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (ar ^ br ^ cr) + x7, 6u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (er ^ ar ^ br) + x6, 8u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (dr ^ er ^ ar) + x2, 13u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (cr ^ dr ^ er), 6u) + ar; dr = rotl32(dr, 10u);
    ar = rotl32(ar + (br ^ cr ^ dr) + 256u, 5u) + er; cr = rotl32(cr, 10u);
    er = rotl32(er + (ar ^ br ^ cr) + x0, 15u) + dr; br = rotl32(br, 10u);
    dr = rotl32(dr + (er ^ ar ^ br) + x3, 13u) + cr; ar = rotl32(ar, 10u);
    cr = rotl32(cr + (dr ^ er ^ ar), 11u) + br; er = rotl32(er, 10u);
    br = rotl32(br + (cr ^ dr ^ er), 11u) + ar; dr = rotl32(dr, 10u);

    let r0 = 0xEFCDAB89u + cl + dr;
    let r1 = 0x98BADCFEu + dl + er;
    let r2 = 0x10325476u + el + ar;
    let r3 = 0xC3D2E1F0u + al + br;
    let r4 = 0x67452301u + bl + cr;

    return Hash160(array<u32, 5>(
        bswap32(r0),
        bswap32(r1),
        bswap32(r2),
        bswap32(r3),
        bswap32(r4)
    ));
}

fn polymod_step(chk: u32, val: u32) -> u32 {
    let b = chk >> 25u;
    var c = ((chk & 0x01FFFFFFu) << 5u) ^ val;
    c ^= select(0u, 0x3b6a57b2u, (b & 1u) != 0u);
    c ^= select(0u, 0x26508e6du, (b & 2u) != 0u);
    c ^= select(0u, 0x1ea119fau, (b & 4u) != 0u);
    c ^= select(0u, 0x3d4233ddu, (b & 8u) != 0u);
    c ^= select(0u, 0x2a1462b3u, (b & 16u) != 0u);
    return c;
}
