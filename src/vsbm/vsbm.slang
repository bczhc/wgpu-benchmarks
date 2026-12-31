// VSBM (Mandelbulb raymarcher) Slang port for Vulkan SPIR-V passthrough
//
// Compile variants via preprocessor defines:
//   -DSTAGE_VS              -> vs_main (vertex shader)
//   -DKERNEL_ORIG           -> fs_main with original atan2/acos/sin/cos kernel
//   -DKERNEL_FAST_TRIG      -> fs_main with polynomial fast_atan2/fast_acos kernel
//   -DKERNEL_ALGEBRAIC      -> fs_main with algebraic power-8 kernel (matches vsbm-opt.rs)
//   -DKERNEL_ALGEBRAIC_OPT  -> fs_main with division-free normalized-rho algebraic kernel

static const int KERNEL_ITERATIONS = 5;

struct Uniforms {
    float3 origin;
    float canvas_w;
    float3 right;
    float canvas_h;
    float3 up;
    float _p3;
    float3 forward;
    float _p4;
    float2 screen_size;
    float len;
    float _p5;
};

#ifndef STAGE_VS
[[vk::push_constant]]
ConstantBuffer<Uniforms> ui;
#endif

#ifdef STAGE_VS

[shader("vertex")]
float4 vs_main(uint idx : SV_VulkanVertexID) : SV_Position {
    static const float2 pos[6] = {
        float2(-1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0),
        float2( 1.0,  1.0),
        float2( 1.0, -1.0),
        float2(-1.0, -1.0),
    };
    return float4(pos[idx], 0.0, 1.0);
}

#else

float2 pixel_to_ndc(float2 pos) {
    float2 ndc = pos / float2(ui.canvas_w, ui.canvas_h) * 2.0 - 1.0;
    return float2(ndc.x, -ndc.y);
}

#if defined(KERNEL_FAST_TRIG)

float fast_atan2(float y, float x) {
    float ax = abs(x);
    float ay = abs(y);
    float t0 = min(ax, ay) / max(ax, ay);
    float t1 = t0 * t0;
    float r = 0.0208351;
    r = r * t1 - 0.085133;
    r = r * t1 + 0.180141;
    r = r * t1 - 0.3302995;
    r = r * t1 + 0.999866;
    r = r * t0;
    r = (ay > ax) ? (1.5707963 - r) : r;
    r = (x < 0.0) ? (r - 3.1415927) : r;
    r = ((min(x, y) < 0.0) && (max(x, y) >= 0.0)) ? -r : r;
    return r;
}

float fast_acos(float x) {
    float ax = abs(x);
    float r = -0.0187293;
    r = r * ax + 0.0742610;
    r = r * ax - 0.2121144;
    r = r * ax + 1.5707288;
    r = r * sqrt(1.0 - ax);
    return (x < 0.0) ? (3.1415927 - r) : r;
}

float kernel(float3 ver) {
    float3 a = ver;
    [loop]
    for (int i = 0; i < KERNEL_ITERATIONS; i++) {
        float b = length(a);
        float c = fast_atan2(a.y, a.x) * 8.0;
        float d = fast_acos(a.z / b) * 8.0;
        b = b * b * b * b * b * b * b * b;
        float sd = sin(d);
        a = float3(b * sd * cos(c), b * sd * sin(c), b * cos(d)) + ver;
        if (b > 6.0) { break; }
    }
    return 4.0 - dot(a, a);
}

#elif defined(KERNEL_ALGEBRAIC)

float kernel(float3 ver) {
    float3 a = ver;
    [loop]
    for (int i = 0; i < KERNEL_ITERATIONS; i++) {
        float x2 = a.x * a.x;
        float y2 = a.y * a.y;
        float z2 = a.z * a.z;
        float rho2 = x2 + y2;
        float r2 = rho2 + z2;
        float r4 = r2 * r2;
        float b = r4 * r4;

        float zm = z2 - rho2;
        float z4_re = zm * zm - 4.0 * z2 * rho2;
        float z4_im_over_rho = 4.0 * a.z * zm;
        float z8_re = z4_re * z4_re - z4_im_over_rho * z4_im_over_rho * rho2;
        float z8_im_over_rho = 2.0 * z4_re * z4_im_over_rho;

        float p2_re = x2 - y2;
        float p2_im = 2.0 * a.x * a.y;
        float p4_re = p2_re * p2_re - p2_im * p2_im;
        float p4_im = 2.0 * p2_re * p2_im;
        float p8_re = p4_re * p4_re - p4_im * p4_im;
        float p8_im = 2.0 * p4_re * p4_im;

        float rho6 = rho2 * rho2 * rho2;
        float scale = (rho2 == 0.0) ? 0.0 : (z8_im_over_rho * rsqrt(rho2) / rho6);

        a = float3(scale * p8_re, scale * p8_im, z8_re) + ver;
        if (b > 6.0) { break; }
    }
    return 4.0 - dot(a, a);
}

#elif defined(KERNEL_ALGEBRAIC_OPT)

// Division-free algebraic power-8 Mandelbulb kernel:
// Normalizes (a.x, a.y) by inv_rho = rsqrt(rho2) once, uses double-angle identities
// c_{2k} = 2*c_k^2 - 1 on the unit circle, and checks r2 > 6^(1/4) directly instead of r^8 > 6.
float kernel(float3 ver) {
    float3 a = ver;
    [loop]
    for (int i = 0; i < KERNEL_ITERATIONS; i++) {
        float x2 = a.x * a.x;
        float y2 = a.y * a.y;
        float z2 = a.z * a.z;
        float rho2 = x2 + y2;
        float r2 = rho2 + z2;

        float zm = z2 - rho2;
        float z4_re = zm * zm - 4.0 * z2 * rho2;
        float z4_im_over_rho = 4.0 * a.z * zm;
        float z8_re = z4_re * z4_re - z4_im_over_rho * z4_im_over_rho * rho2;
        float z8_im_over_rho = 2.0 * z4_re * z4_im_over_rho;

        float inv_rho = (rho2 > 0.0) ? rsqrt(rho2) : 0.0;
        float inv_rho2 = inv_rho * inv_rho;
        float c2 = (x2 - y2) * inv_rho2;
        float s2 = (2.0 * a.x * a.y) * inv_rho2;
        float c4 = 2.0 * c2 * c2 - 1.0;
        float s4 = 2.0 * c2 * s2;
        float c8 = 2.0 * c4 * c4 - 1.0;
        float s8 = 2.0 * c4 * s4;

        float z8_im = z8_im_over_rho * (rho2 * inv_rho);
        a = float3(z8_im * c8, z8_im * s8, z8_re) + ver;
        if (r2 > 1.56508458) { break; }
    }
    return 4.0 - dot(a, a);
}

#else // KERNEL_ORIG (default)

float kernel(float3 ver) {
    float3 a = ver;
    [loop]
    for (int i = 0; i < KERNEL_ITERATIONS; i++) {
        float b = length(a);
        float c = atan2(a.y, a.x) * 8.0;
        float d = acos(a.z / b) * 8.0;
        b = b * b * b * b * b * b * b * b;
        float sd = sin(d);
        a = float3(b * sd * cos(c), b * sd * sin(c), b * cos(d)) + ver;
        if (b > 6.0) { break; }
    }
    return 4.0 - dot(a, a);
}

#endif

[shader("fragment")]
float4 fs_main(float4 fs_pos : SV_Position) : SV_Target0 {
    float2 c = pixel_to_ndc(fs_pos.xy);
    static const float M_L = 0.381966;
    static const float M_R = 0.618033;
    static const float step_size = 0.002;

    float3 dir = ui.forward + ui.right * (c.x * ui.screen_size.x) + ui.up * (c.y * ui.screen_size.y);
    float3 local_dir = normalize(float3(c.x * ui.screen_size.x, c.y * ui.screen_size.y, -1.0));

    float step_len = step_size * ui.len;
    float max_r = 2.0 * ui.len;
    float3 step_dir = dir * step_len;

    float v1 = kernel(ui.origin + step_dir);
    float v2 = kernel(ui.origin);
    int hit_sign = 0;
    float r3 = 0.0;

    [loop]
    for (int k = 2; k < 1002; k++) {
        float fk = float(k);
        float3 ver = ui.origin + step_dir * fk;
        float v = kernel(ver);

        if (v > 0.0 && v1 < 0.0) {
            float r1 = step_len * float(k - 1);
            float r2 = step_len * fk;
            [loop]
            for (int l = 0; l < 8; l++) {
                r3 = r1 * 0.5 + r2 * 0.5;
                if (kernel(ui.origin + dir * r3) > 0.0) { r2 = r3; } else { r1 = r3; }
            }
            if (r3 < max_r) { hit_sign = 1; break; }
        }

        if (v < v1 && v1 > v2 && v1 < 0.0 && (v1 * 2.0 > v || v1 * 2.0 > v2)) {
            float r1 = step_len * float(k - 2);
            float r2 = step_len * (fk - 2.0 + 2.0 * M_L);
            float r3_g = step_len * (fk - 2.0 + 2.0 * M_R);
            float r4 = step_len * fk;
            float m2 = kernel(ui.origin + dir * r2);
            float m3 = kernel(ui.origin + dir * r3_g);

            [loop]
            for (int l = 0; l < 8; l++) {
                if (m2 > m3) {
                    r4 = r3_g; r3_g = r2; r2 = r4 * M_L + r1 * M_R;
                    m3 = m2; m2 = kernel(ui.origin + dir * r2);
                } else {
                    r1 = r2; r2 = r3_g; r3_g = r4 * M_R + r1 * M_L;
                    m2 = m3; m3 = kernel(ui.origin + dir * r3_g);
                }
            }

            float target_r = (m2 > 0.0 || m3 > 0.0) ? r2 : r3_g;
            if (kernel(ui.origin + dir * target_r) > 0.0) {
                float ra = step_len * float(k - 2);
                float rb = target_r;
                [loop]
                for (int l = 0; l < 8; l++) {
                    r3 = ra * 0.5 + rb * 0.5;
                    if (kernel(ui.origin + dir * r3) > 0.0) { rb = r3; } else { ra = r3; }
                }
                if (r3 < max_r && r3 > step_len) { hit_sign = 1; break; }
            }
        }
        v2 = v1; v1 = v;
    }

    if (hit_sign == 1) {
        float3 hit_pos = ui.origin + dir * r3;
        float r_sq = dot(hit_pos, hit_pos);
        float eps = r3 * 0.00025;

        float3 n;
        n.x = kernel(hit_pos - ui.right * eps) - kernel(hit_pos + ui.right * eps);
        n.y = kernel(hit_pos - ui.up * eps) - kernel(hit_pos + ui.up * eps);
        n.z = kernel(hit_pos + ui.forward * eps) - kernel(hit_pos - ui.forward * eps);
        n = normalize(n);

        float3 reflect_v = reflect(local_dir, n);
        static const float3 light_dir = float3(0.276, 0.920, 0.276);

        float spec = pow(max(0.0, dot(reflect_v, light_dir)), 4.0);
        float diff = max(0.0, dot(n, light_dir));
        float shade = spec * 0.45 + diff * 0.25 + 0.3;

        float3 color = (sin(float3(r_sq * 10.0, r_sq * 10.0 + 2.05, r_sq * 10.0 - 2.05)) * 0.5 + 0.5) * shade;
        return float4(color, 1.0);
    } else {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
}

#endif
