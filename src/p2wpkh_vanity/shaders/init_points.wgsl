// GPU point initializer: computes P_tid = P_0 + tid * (THREAD_STRIDE * G)
// Concatenated after secp256k1.wgsl.

struct InitParams {
    p0: AffinePoint,
    num_threads: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> init_params: InitParams;
@group(0) @binding(1) var<storage, read> stride_table: array<AffinePoint>;
@group(0) @binding(2) var<storage, read_write> points: array<AffinePoint>;

struct JacPoint {
    x: Fe,
    y: Fe,
    z: Fe,
}

fn jac_double(p: JacPoint) -> JacPoint {
    if (fe_is_zero(p.z) || fe_is_zero(p.y)) {
        return JacPoint(fe_zero(), fe_one(), fe_zero());
    }
    let xx = fe_sqr(p.x);
    let yy = fe_sqr(p.y);
    let yyyy = fe_sqr(yy);

    // S = 4 * X * Y^2
    let xy2 = fe_mul(p.x, yy);
    let s2 = fe_add(xy2, xy2);
    let s = fe_add(s2, s2);

    // M = 3 * X^2
    let m = fe_add(fe_add(xx, xx), xx);

    // X3 = M^2 - 2 * S
    let x3 = fe_sub(fe_sqr(m), fe_add(s, s));

    // Y3 = M * (S - X3) - 8 * Y^4
    let y4_2 = fe_add(yyyy, yyyy);
    let y4_4 = fe_add(y4_2, y4_2);
    let y4_8 = fe_add(y4_4, y4_4);
    let y3 = fe_sub(fe_mul(m, fe_sub(s, x3)), y4_8);

    // Z3 = 2 * Y * Z
    let yz = fe_mul(p.y, p.z);
    let z3 = fe_add(yz, yz);

    return JacPoint(x3, y3, z3);
}

fn jac_add_affine(p: JacPoint, q: AffinePoint) -> JacPoint {
    if (fe_is_zero(p.z)) {
        return JacPoint(q.x, q.y, fe_one());
    }
    let z1z1 = fe_sqr(p.z);
    let u2 = fe_mul(q.x, z1z1);
    let s2 = fe_mul(q.y, fe_mul(p.z, z1z1));
    let h = fe_sub(u2, p.x);
    let r = fe_sub(s2, p.y);

    if (fe_is_zero(h)) {
        if (fe_is_zero(r)) {
            return jac_double(p);
        }
        return JacPoint(fe_zero(), fe_one(), fe_zero());
    }

    let hh = fe_sqr(h);
    let hhh = fe_mul(h, hh);
    let v = fe_mul(p.x, hh);

    let x3 = fe_sub(fe_sub(fe_sqr(r), hhh), fe_add(v, v));
    let y3 = fe_sub(fe_mul(r, fe_sub(v, x3)), fe_mul(p.y, hhh));
    let z3 = fe_mul(p.z, h);

    return JacPoint(x3, y3, z3);
}

@compute @workgroup_size(128)
fn init_points(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= init_params.num_threads) {
        return;
    }

    var acc = JacPoint(init_params.p0.x, init_params.p0.y, fe_one());
    var bits = tid;
    var idx = 0u;
    while (bits != 0u) {
        if ((bits & 1u) != 0u) {
            acc = jac_add_affine(acc, stride_table[idx]);
        }
        bits = bits >> 1u;
        idx += 1u;
    }

    if (fe_is_zero(acc.z)) {
        points[tid] = AffinePoint(fe_zero(), fe_zero());
        return;
    }

    let z_inv = fe_inv(acc.z);
    let z_inv2 = fe_sqr(z_inv);
    let z_inv3 = fe_mul(z_inv2, z_inv);
    points[tid] = AffinePoint(fe_mul(acc.x, z_inv2), fe_mul(acc.y, z_inv3));
}
