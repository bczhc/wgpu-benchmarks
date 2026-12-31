//! Optimized GPU SHA-256 miner benchmark (wgpu WGSL & Slang SPIR-V passthrough)
//!
//! Backends (`--shader`):
//! - `slang` (default): Precompiled Vulkan SPIR-V from `src/sha256_miner/shaders/sha256_miner.slang`
//!   via `PASSTHROUGH_SHADERS`. Sweeps the final 32-bit big-endian word `w7` (up to 2^32 nonces per
//!   28-byte prefix) with CPU-precomputed Rounds 0..6 midstate, collapsed 3-add Round 7, folded
//!   32-byte SHA-256 padding (Rounds 8..15), and precomputed W16..W21 + partial schedule sums
//!   through W36. Supports any `--difficulty 0..=256` from a single `.spv`.
//! - `wgsl`: Runtime-generated WGSL with 16-word rolling register schedule and 64 unrolled rounds
//!   (supports `--unchecked` to disable Naga `force_loop_bounding`).

use anyhow::anyhow;
use bytemuck::{Pod, Zeroable, bytes_of, cast_slice_mut};
use clap::{Parser, ValueEnum};
use num_format::{Locale, ToFormattedString};
use sha2::Digest;
use std::process::exit;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;
use wgpu::wgt::PollType;
use wgpu::{
    Backends, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBinding, BufferBindingType,
    BufferDescriptor, BufferUsages, ComputePipeline, ComputePipelineDescriptor, Device,
    DeviceDescriptor, ExperimentalFeatures, Features, Instance, InstanceDescriptor, MapMode,
    PipelineCompilationOptions, PipelineLayoutDescriptor, Queue, ShaderModuleDescriptor,
    ShaderModuleDescriptorPassthrough, ShaderRuntimeChecks, ShaderSource, ShaderStages,
};
use wgpu_benchmarks::{default, set_up_logger};

const INPUT_SIZE: usize = 32;
const WGSL_RESULT_WORDS: usize = 9; // 8 words of input + 1 found flag
const WGSL_RESULT_BYTES: u64 = (WGSL_RESULT_WORDS * size_of::<u32>()) as u64;
const SLANG_RESULT_WORDS: usize = 2; // found_w7 + found flag
const SLANG_RESULT_BYTES: u64 = (SLANG_RESULT_WORDS * size_of::<u32>()) as u64;

const SLANG_SPV: &[u8] = include_bytes!("../sha256_miner/shaders/sha256_miner.spv");
const SLANG_WORKGROUP_SIZE: u32 = 256;

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_H: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum ShaderBackend {
    Slang,
    Wgsl,
}

#[derive(Parser, Debug)]
#[command(about = "Optimized GPU SHA-256 Miner Simulator (wgpu WGSL & Slang SPIR-V)")]
struct Args {
    /// Shader backend: slang (SPIR-V passthrough) or wgsl (naga)
    #[arg(long, value_enum, default_value_t = ShaderBackend::Slang)]
    shader: ShaderBackend,

    /// Number of threads per workgroup (WORKGROUP_SIZE; fixed at 256 for slang)
    #[arg(long, default_value_t = 256)]
    workgroup_size: u32,

    /// Number of workgroups to dispatch in the X dimension (DISPATCH_X)
    #[arg(long, default_value_t = 2048)]
    dispatch_x: u32,

    /// Number of hash iterations performed by each individual thread
    #[arg(short, long, default_value_t = 64)]
    iterations: u32,

    /// Target difficulty in leading zero bits (0..=256)
    #[arg(short, long, default_value_t = 32)]
    difficulty: u32,

    /// Starting 32-byte input in hex
    #[arg(long)]
    start: Option<String>,

    /// Disable naga shader runtime checks (WGSL backend only)
    #[arg(long, default_value_t = false)]
    unchecked: bool,

    /// Fixed-duration throughput benchmark in seconds (runs at difficulty 256 and prints avg GH/s)
    #[arg(short, long)]
    benchmark: Option<f64>,

    /// Suppress per-dispatch stderr progress logs
    #[arg(short, long, default_value_t = false)]
    quiet: bool,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct MidstateParams {
    a7: u32,
    b7: u32,
    c7: u32,
    d7: u32,
    e7: u32,
    f7: u32,
    g7: u32,
    r7_c1: u32,
    r7_c2: u32,
    kw16: u32,
    kw17: u32,
    kw18: u32,
    kw19: u32,
    kw20: u32,
    kw21: u32,
    w18: u32,
    w19: u32,
    w20: u32,
    w21: u32,
    p22: u32,
    p23: u32,
    p24: u32,
    p31: u32,
    p32: u32,
    p33: u32,
    p34: u32,
    p35: u32,
    p36: u32,
    w7_base: u32,
    iterations: u32,
    max_nonces: u32,
    difficulty_gt32: u32,
    masks: [u32; 8],
}

#[inline(always)]
fn ch(x: u32, y: u32, z: u32) -> u32 {
    (x & y) ^ (!x & z)
}
#[inline(always)]
fn maj(x: u32, y: u32, z: u32) -> u32 {
    (x & y) ^ (x & z) ^ (y & z)
}
#[inline(always)]
fn ep0(x: u32) -> u32 {
    x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22)
}
#[inline(always)]
fn ep1(x: u32) -> u32 {
    x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25)
}
#[inline(always)]
fn sig0(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}
#[inline(always)]
fn sig1(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

fn compute_midstate(
    prefix28: &[u8; 28],
    w7_base: u32,
    iterations: u32,
    max_nonces: u32,
    difficulty: u32,
    masks: [u32; 8],
) -> MidstateParams {
    let mut w = [0u32; 7];
    for i in 0..7 {
        w[i] = u32::from_be_bytes(prefix28[i * 4..(i + 1) * 4].try_into().unwrap());
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = SHA256_H;
    for r in 0..7 {
        let t1 = h
            .wrapping_add(ep1(e))
            .wrapping_add(ch(e, f, g))
            .wrapping_add(SHA256_K[r])
            .wrapping_add(w[r]);
        let t2 = ep0(a).wrapping_add(maj(a, b, c));
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }

    let r7_c1 = h
        .wrapping_add(ep1(e))
        .wrapping_add(ch(e, f, g))
        .wrapping_add(SHA256_K[7]);
    let r7_c2 = ep0(a).wrapping_add(maj(a, b, c));

    let w16 = sig0(w[1]).wrapping_add(w[0]);
    let w17 = sig1(256).wrapping_add(sig0(w[2])).wrapping_add(w[1]);
    let w18 = sig1(w16).wrapping_add(sig0(w[3])).wrapping_add(w[2]);
    let w19 = sig1(w17).wrapping_add(sig0(w[4])).wrapping_add(w[3]);
    let w20 = sig1(w18).wrapping_add(sig0(w[5])).wrapping_add(w[4]);
    let w21 = sig1(w19).wrapping_add(sig0(w[6])).wrapping_add(w[5]);

    let p22 = sig1(w20).wrapping_add(256).wrapping_add(w[6]);
    let p23 = sig1(w21)
        .wrapping_add(w16)
        .wrapping_add(sig0(0x8000_0000));
    let p24 = w17.wrapping_add(0x8000_0000);
    let p31 = sig0(w16).wrapping_add(256);

    let p32 = sig0(w17).wrapping_add(w16);
    let p33 = sig0(w18).wrapping_add(w17);
    let p34 = sig0(w19).wrapping_add(w18);
    let p35 = sig0(w20).wrapping_add(w19);
    let p36 = sig0(w21).wrapping_add(w20);

    MidstateParams {
        a7: a,
        b7: b,
        c7: c,
        d7: d,
        e7: e,
        f7: f,
        g7: g,
        r7_c1,
        r7_c2,
        kw16: SHA256_K[16].wrapping_add(w16),
        kw17: SHA256_K[17].wrapping_add(w17),
        kw18: SHA256_K[18].wrapping_add(w18),
        kw19: SHA256_K[19].wrapping_add(w19),
        kw20: SHA256_K[20].wrapping_add(w20),
        kw21: SHA256_K[21].wrapping_add(w21),
        w18,
        w19,
        w20,
        w21,
        p22,
        p23,
        p24,
        p31,
        p32,
        p33,
        p34,
        p35,
        p36,
        w7_base,
        iterations,
        max_nonces,
        difficulty_gt32: u32::from(difficulty > 32),
        masks,
    }
}

fn difficulty_masks(difficulty_bits: u32) -> [u32; 8] {
    let mut masks = [0u32; 8];
    let mut rem = difficulty_bits.min(256);
    for m in &mut masks {
        if rem >= 32 {
            *m = 0xFFFF_FFFF;
            rem -= 32;
        } else if rem > 0 {
            *m = !0u32 << (32 - rem);
            rem = 0;
        }
    }
    masks
}

fn generate_wgsl(difficulty_bits: u32) -> String {
    let mut rounds = String::with_capacity(16 * 1024);
    for r in 0..64 {
        if r >= 16 {
            let idx = r % 16;
            let im2 = (r - 2) % 16;
            let im7 = (r - 7) % 16;
            let im15 = (r - 15) % 16;
            rounds.push_str(&format!(
                "        w{idx} = sig1(w{im2}) + w{im7} + sig0(w{im15}) + w{idx};\n"
            ));
        }
        let w = r % 16;
        let k = SHA256_K[r];
        rounds.push_str(&format!(
            "        t1 = h + ep1(e) + ch(e, f, g) + 0x{k:08x}u + w{w}; \
             t2 = ep0(a) + maj(a, b, c); \
             h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;\n"
        ));
    }

    let state_vars = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let mut conds = Vec::new();
    let full_words = (difficulty_bits / 32) as usize;
    for i in 0..full_words.min(8) {
        conds.push(format!("(0x{:08x}u + {}) == 0u", SHA256_H[i], state_vars[i]));
    }
    let rem_bits = difficulty_bits % 32;
    if rem_bits > 0 && full_words < 8 {
        let shift = 32 - rem_bits;
        conds.push(format!(
            "((0x{:08x}u + {}) >> {shift}u) == 0u",
            SHA256_H[full_words], state_vars[full_words]
        ));
    }
    let check_expr = if conds.is_empty() {
        "true".to_string()
    } else {
        conds.join(" && ")
    };

    format!(
        r#"override WORKGROUP_SIZE = 256u;
override ITERATIONS_PER_THREAD = 64u;
override RUNS_PER_DISPATCH = 524288u;

struct StartInput {{
    u0: u32, u1: u32, u2: u32, u3: u32,
    u4: u32, u5: u32, u6: u32, u7: u32,
}};

@group(0) @binding(0) var<uniform> start: StartInput;
@group(0) @binding(1) var<storage, read_write> result: array<u32, 9>;

fn rotr(a: u32, b: u32) -> u32 {{ return (a >> b) | (a << (32u - b)); }}
fn ch(x: u32, y: u32, z: u32) -> u32 {{ return (x & y) ^ (~x & z); }}
fn maj(x: u32, y: u32, z: u32) -> u32 {{ return (x & y) ^ (x & z) ^ (y & z); }}
fn ep0(x: u32) -> u32 {{ return rotr(x, 2u) ^ rotr(x, 13u) ^ rotr(x, 22u); }}
fn ep1(x: u32) -> u32 {{ return rotr(x, 6u) ^ rotr(x, 11u) ^ rotr(x, 25u); }}
fn sig0(x: u32) -> u32 {{ return rotr(x, 7u) ^ rotr(x, 18u) ^ (x >> 3u); }}
fn sig1(x: u32) -> u32 {{ return rotr(x, 17u) ^ rotr(x, 19u) ^ (x >> 10u); }}
fn bswap32(x: u32) -> u32 {{
    return ((x & 0x000000ffu) << 24u)
         | ((x & 0x0000ff00u) << 8u)
         | ((x & 0x00ff0000u) >> 8u)
         | ((x & 0xff000000u) >> 24u);
}}

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {{
    let b0 = start.u0; let b1 = start.u1; let b2 = start.u2; let b3 = start.u3;
    let b4 = start.u4; let b5 = start.u5; let b6 = start.u6; let b7 = start.u7;

    for (var iter = 0u; iter < ITERATIONS_PER_THREAD; iter += 1u) {{
        let addition = iter * RUNS_PER_DISPATCH + global_id.x;

        // 256-bit little-endian add: s[0..8] = b[0..8] + addition
        let s0 = b0 + addition;
        var carry = select(0u, 1u, s0 < b0);
        let s1 = b1 + carry; carry = select(0u, 1u, s1 < b1);
        let s2 = b2 + carry; carry = select(0u, 1u, s2 < b2);
        let s3 = b3 + carry; carry = select(0u, 1u, s3 < b3);
        let s4 = b4 + carry; carry = select(0u, 1u, s4 < b4);
        let s5 = b5 + carry; carry = select(0u, 1u, s5 < b5);
        let s6 = b6 + carry; carry = select(0u, 1u, s6 < b6);
        let s7 = b7 + carry;

        // Pack into big-endian SHA-256 block words (fixed 32-byte message + padding)
        var w0 = bswap32(s0);
        var w1 = bswap32(s1);
        var w2 = bswap32(s2);
        var w3 = bswap32(s3);
        var w4 = bswap32(s4);
        var w5 = bswap32(s5);
        var w6 = bswap32(s6);
        var w7 = bswap32(s7);
        var w8 = 0x80000000u;
        var w9 = 0u;
        var w10 = 0u;
        var w11 = 0u;
        var w12 = 0u;
        var w13 = 0u;
        var w14 = 0u;
        var w15 = 256u;

        var a = 0x6a09e667u;
        var b = 0xbb67ae85u;
        var c = 0x3c6ef372u;
        var d = 0xa54ff53au;
        var e = 0x510e527fu;
        var f = 0x9b05688cu;
        var g = 0x1f83d9abu;
        var h = 0x5be0cd19u;
        var t1: u32;
        var t2: u32;

{rounds}
        if ({check_expr}) {{
            result[0] = s0; result[1] = s1; result[2] = s2; result[3] = s3;
            result[4] = s4; result[5] = s5; result[6] = s6; result[7] = s7;
            result[8] = 1u;
        }}
    }}
}}
"#
    )
}

struct State {
    backend: ShaderBackend,
    device: Device,
    queue: Queue,
    pipeline: ComputePipeline,
    uniform_buffer: Buffer,
    result_buffer: Buffer,
    map_read_buffer: Buffer,
    bind_group: BindGroup,
    iterations: u32,
    difficulty: u32,
    masks: [u32; 8],
}

impl State {
    async fn new(args: &Args, effective_difficulty: u32) -> anyhow::Result<Self> {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::from_env().unwrap_or_default(),
            flags: Default::default(),
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        });
        let adapter = instance.request_adapter(&default!()).await?;
        let info = adapter.get_info();
        eprintln!(
            "Adapter: {} ({}, {:?}) | Backend: {:?}",
            info.name, info.driver_info, info.backend, args.shader
        );

        let runs_per_dispatch = args.dispatch_x * args.workgroup_size;

        let (device, queue, pipeline, uniform_buffer, result_buffer, map_read_buffer, bind_group) =
            match args.shader {
                ShaderBackend::Slang => {
                    if !adapter.features().contains(Features::PASSTHROUGH_SHADERS) {
                        return Err(anyhow!(
                            "Adapter '{}' does not support PASSTHROUGH_SHADERS (required for --shader slang)",
                            info.name
                        ));
                    }
                    let (device, queue) = adapter
                        .request_device(&DeviceDescriptor {
                            label: Some("sha256-miner-slang"),
                            required_features: Features::PASSTHROUGH_SHADERS,
                            required_limits: Default::default(),
                            experimental_features: unsafe { ExperimentalFeatures::enabled() },
                            memory_hints: wgpu::MemoryHints::Performance,
                            trace: Default::default(),
                        })
                        .await?;

                    let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                        label: Some("sha256-slang-bgl"),
                        entries: &[
                            BindGroupLayoutEntry {
                                binding: 0,
                                visibility: ShaderStages::COMPUTE,
                                ty: BindingType::Buffer {
                                    ty: BufferBindingType::Uniform,
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                            BindGroupLayoutEntry {
                                binding: 1,
                                visibility: ShaderStages::COMPUTE,
                                ty: BindingType::Buffer {
                                    ty: BufferBindingType::Storage { read_only: false },
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                        ],
                    });
                    let pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                        label: Some("sha256-slang-pl"),
                        bind_group_layouts: &[Some(&bgl)],
                        immediate_size: 0,
                    });

                    let spv_words = wgpu::util::make_spirv_raw(SLANG_SPV);
                    let shader_module = unsafe {
                        device.create_shader_module_passthrough(
                            ShaderModuleDescriptorPassthrough {
                                label: Some("sha256-miner-slang-spv"),
                                num_workgroups: (SLANG_WORKGROUP_SIZE, 1, 1),
                                spirv: Some(spv_words),
                                dxil: None,
                                msl: None,
                                hlsl: None,
                                glsl: None,
                                wgsl: None,
                                metallib: None,
                            },
                        )
                    };

                    let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
                        label: Some("sha256-miner-slang"),
                        layout: Some(&pl),
                        module: &shader_module,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        cache: None,
                    });

                    let uniform_buffer = device.create_buffer(&BufferDescriptor {
                        label: Some("midstate-params"),
                        size: size_of::<MidstateParams>() as u64,
                        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let result_buffer = device.create_buffer(&BufferDescriptor {
                        label: Some("result"),
                        size: SLANG_RESULT_BYTES,
                        usage: BufferUsages::STORAGE
                            | BufferUsages::COPY_DST
                            | BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    });
                    let map_read_buffer = device.create_buffer(&BufferDescriptor {
                        label: Some("result-readback"),
                        size: SLANG_RESULT_BYTES,
                        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let bind_group = device.create_bind_group(&BindGroupDescriptor {
                        label: Some("sha256-slang-bg"),
                        layout: &bgl,
                        entries: &[
                            BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: &uniform_buffer,
                                    offset: 0,
                                    size: None,
                                }),
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: &result_buffer,
                                    offset: 0,
                                    size: None,
                                }),
                            },
                        ],
                    });

                    (
                        device,
                        queue,
                        pipeline,
                        uniform_buffer,
                        result_buffer,
                        map_read_buffer,
                        bind_group,
                    )
                }
                ShaderBackend::Wgsl => {
                    let (device, queue) =
                        adapter.request_device(&DeviceDescriptor::default()).await?;

                    let wgsl = generate_wgsl(effective_difficulty);
                    let shader_module = if args.unchecked {
                        unsafe {
                            device.create_shader_module_trusted(
                                ShaderModuleDescriptor {
                                    label: Some("sha256-miner-opt"),
                                    source: ShaderSource::Wgsl(wgsl.into()),
                                },
                                ShaderRuntimeChecks::unchecked(),
                            )
                        }
                    } else {
                        device.create_shader_module(ShaderModuleDescriptor {
                            label: Some("sha256-miner-opt"),
                            source: ShaderSource::Wgsl(wgsl.into()),
                        })
                    };

                    let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
                        label: Some("sha256-miner-opt"),
                        layout: None,
                        module: &shader_module,
                        entry_point: Some("main"),
                        compilation_options: PipelineCompilationOptions {
                            constants: &[
                                ("WORKGROUP_SIZE", args.workgroup_size as f64),
                                ("ITERATIONS_PER_THREAD", args.iterations as f64),
                                ("RUNS_PER_DISPATCH", runs_per_dispatch as f64),
                            ],
                            zero_initialize_workgroup_memory: false,
                        },
                        cache: None,
                    });

                    let uniform_buffer = device.create_buffer(&BufferDescriptor {
                        label: Some("start-input"),
                        size: INPUT_SIZE as u64,
                        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let result_buffer = device.create_buffer(&BufferDescriptor {
                        label: Some("result"),
                        size: WGSL_RESULT_BYTES,
                        usage: BufferUsages::STORAGE
                            | BufferUsages::COPY_DST
                            | BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    });
                    let map_read_buffer = device.create_buffer(&BufferDescriptor {
                        label: Some("result-readback"),
                        size: WGSL_RESULT_BYTES,
                        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });

                    let bind_group = device.create_bind_group(&BindGroupDescriptor {
                        label: None,
                        layout: &pipeline.get_bind_group_layout(0),
                        entries: &[
                            BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: &uniform_buffer,
                                    offset: 0,
                                    size: None,
                                }),
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: &result_buffer,
                                    offset: 0,
                                    size: None,
                                }),
                            },
                        ],
                    });

                    (
                        device,
                        queue,
                        pipeline,
                        uniform_buffer,
                        result_buffer,
                        map_read_buffer,
                        bind_group,
                    )
                }
            };

        Ok(Self {
            backend: args.shader,
            device,
            queue,
            pipeline,
            uniform_buffer,
            result_buffer,
            map_read_buffer,
            bind_group,
            iterations: args.iterations,
            difficulty: effective_difficulty,
            masks: difficulty_masks(effective_difficulty),
        })
    }

    fn dispatch_slang(&self, prefix28: &[u8; 28], w7_base: u32, max_nonces: u32) {
        let params = compute_midstate(
            prefix28,
            w7_base,
            self.iterations,
            max_nonces,
            self.difficulty,
            self.masks,
        );
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytes_of(&params));

        let needed_threads = max_nonces.div_ceil(self.iterations);
        let wg = needed_threads.div_ceil(SLANG_WORKGROUP_SIZE);

        let mut encoder = self.device.create_command_encoder(&default!());
        {
            let mut pass = encoder.begin_compute_pass(&default!());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(wg, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.result_buffer, 0, &self.map_read_buffer, 0, None);
        self.queue.submit([encoder.finish()]);
    }

    fn dispatch_wgsl(&self, workgroups_x: u32, start: &[u8; INPUT_SIZE]) {
        let mut words = [0u32; 8];
        for (i, chunk) in start.chunks_exact(4).enumerate() {
            words[i] = u32::from_le_bytes(chunk.try_into().unwrap());
        }
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytes_of(&words));

        let mut encoder = self.device.create_command_encoder(&default!());
        {
            let mut pass = encoder.begin_compute_pass(&default!());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.result_buffer, 0, &self.map_read_buffer, 0, None);
        self.queue.submit([encoder.finish()]);
    }

    async fn read_result_words(&self, to: &mut [u32]) -> anyhow::Result<()> {
        let (tx, rx) = oneshot::channel();
        self.map_read_buffer.map_async(MapMode::Read, .., |e| {
            tx.send(e).unwrap();
        });
        self.device.poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;
        rx.await??;

        let view = self.map_read_buffer.get_mapped_range(..);
        cast_slice_mut::<u32, u8>(to).copy_from_slice(&view);
        drop(view);
        self.map_read_buffer.unmap();
        Ok(())
    }
}

fn add_big_int(data: &mut [u8], mut carry: u64) {
    for byte in data.iter_mut() {
        if carry == 0 {
            break;
        }
        let sum = *byte as u64 + (carry & 0xFF);
        *byte = (sum & 0xFF) as u8;
        carry = (carry >> 8) + (sum >> 8);
    }
}

fn verify_leading_zero_bits(digest: &[u8], difficulty: u32) -> bool {
    let full_bytes = (difficulty / 8) as usize;
    if digest.iter().take(full_bytes).any(|&b| b != 0) {
        return false;
    }
    let rem = difficulty % 8;
    if rem > 0 && full_bytes < digest.len() {
        let mask = !0u8 << (8 - rem);
        if (digest[full_bytes] & mask) != 0 {
            return false;
        }
    }
    true
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let program_start = Instant::now();
    set_up_logger();

    let mut args = Args::parse();
    if args.difficulty > 256 {
        return Err(anyhow!("difficulty must be <= 256"));
    }
    if args.shader == ShaderBackend::Slang && args.workgroup_size != SLANG_WORKGROUP_SIZE {
        eprintln!(
            "Note: Slang SPIR-V shader uses fixed workgroup_size={SLANG_WORKGROUP_SIZE}; overriding --workgroup-size."
        );
        args.workgroup_size = SLANG_WORKGROUP_SIZE;
    }
    let runs_per_dispatch = args
        .dispatch_x
        .checked_mul(args.workgroup_size)
        .ok_or_else(|| anyhow!("dispatch_x * workgroup_size overflowed u32"))?;
    let hashes_per_dispatch: u64 = (runs_per_dispatch as u64) * (args.iterations as u64);
    if hashes_per_dispatch > u32::MAX as u64 {
        return Err(anyhow!(
            "dispatch_x * workgroup_size * iterations must be <= u32::MAX ({})",
            u32::MAX
        ));
    }

    let effective_difficulty = if args.benchmark.is_some() {
        256
    } else {
        args.difficulty
    };

    eprintln!("Args: {:?}", args);

    let arg_start = hex::decode(args.start.as_deref().unwrap_or_default())?;
    if arg_start.len() > INPUT_SIZE {
        return Err(anyhow!("Length of `start` must be <= 32"));
    }

    let state = State::new(&args, effective_difficulty).await?;
    let mut input_data = [0_u8; INPUT_SIZE];
    input_data[..arg_start.len()].copy_from_slice(&arg_start);

    // For Slang midstate mode: split 32-byte input into 28-byte prefix + 32-bit BE nonce w7.
    let mut prefix28 = [0u8; 28];
    prefix28.copy_from_slice(&input_data[..28]);
    let mut w7_cur = u32::from_be_bytes(input_data[28..32].try_into().unwrap());

    if let Some(bench_secs) = args.benchmark {
        // Warm up GPU clocks before timing
        match state.backend {
            ShaderBackend::Slang => {
                let mut res = [0u32; SLANG_RESULT_WORDS];
                state.dispatch_slang(&prefix28, w7_cur, hashes_per_dispatch as u32);
                state.read_result_words(&mut res).await?;
            }
            ShaderBackend::Wgsl => {
                let mut res = [0u32; WGSL_RESULT_WORDS];
                state.dispatch_wgsl(args.dispatch_x, &input_data);
                state.read_result_words(&mut res).await?;
            }
        }

        let target_dur = Duration::from_secs_f64(bench_secs);
        let t0 = Instant::now();
        let mut hashes = 0u64;
        let mut dispatches = 0u64;
        while t0.elapsed() < target_dur {
            match state.backend {
                ShaderBackend::Slang => {
                    let rem_epoch = (u32::MAX as u64) - (w7_cur as u64) + 1;
                    let batch = hashes_per_dispatch.min(rem_epoch).min(u32::MAX as u64) as u32;
                    let mut res = [0u32; SLANG_RESULT_WORDS];
                    state.dispatch_slang(&prefix28, w7_cur, batch);
                    state.read_result_words(&mut res).await?;
                    hashes += batch as u64;
                    if batch as u64 == rem_epoch {
                        w7_cur = 0;
                        add_big_int(&mut prefix28, 1);
                    } else {
                        w7_cur += batch;
                    }
                }
                ShaderBackend::Wgsl => {
                    let mut res = [0u32; WGSL_RESULT_WORDS];
                    state.dispatch_wgsl(args.dispatch_x, &input_data);
                    state.read_result_words(&mut res).await?;
                    add_big_int(&mut input_data, hashes_per_dispatch);
                    hashes += hashes_per_dispatch;
                }
            }
            dispatches += 1;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let gh_s = (hashes as f64) / elapsed / 1e9;
        println!(
            "Benchmark ({:?}, unchecked={}, dx={}, wg={}, iter={}): {:.3} GH/s ({} hashes in {:.3}s, {} dispatches)",
            args.shader,
            args.unchecked,
            args.dispatch_x,
            args.workgroup_size,
            args.iterations,
            gh_s,
            hashes.to_formatted_string(&Locale::en),
            elapsed,
            dispatches
        );
        return Ok(());
    }

    let mut counter = 0_usize;
    let compute_start = Instant::now();
    let mut hashes = 0_u64;

    loop {
        if !args.quiet {
            let elapsed = compute_start.elapsed();
            let hashrate = if elapsed.as_secs_f64() > 0.0 {
                (hashes as f64 / elapsed.as_secs_f64()).round() as u64
            } else {
                0
            };
            let mut cur_bytes = input_data;
            if state.backend == ShaderBackend::Slang {
                cur_bytes[..28].copy_from_slice(&prefix28);
                cur_bytes[28..32].copy_from_slice(&w7_cur.to_be_bytes());
            }
            eprintln!(
                "dispatch: {}, start: {}, elapsed: {:?}, hashes: {}, hashrate: {} H/s",
                counter,
                hex::encode(cur_bytes),
                elapsed,
                hashes.to_formatted_string(&Locale::en),
                hashrate.to_formatted_string(&Locale::en)
            );
        }

        let found_bytes: Option<[u8; INPUT_SIZE]> = match state.backend {
            ShaderBackend::Slang => {
                let rem_epoch = (u32::MAX as u64) - (w7_cur as u64) + 1;
                let batch = hashes_per_dispatch.min(rem_epoch).min(u32::MAX as u64) as u32;
                let mut res = [0u32; SLANG_RESULT_WORDS];
                state.dispatch_slang(&prefix28, w7_cur, batch);
                state.read_result_words(&mut res).await?;
                hashes += batch as u64;

                let hit = if res[1] != 0 {
                    let mut out = [0u8; INPUT_SIZE];
                    out[..28].copy_from_slice(&prefix28);
                    out[28..32].copy_from_slice(&res[0].to_be_bytes());
                    Some(out)
                } else {
                    None
                };

                if batch as u64 == rem_epoch {
                    w7_cur = 0;
                    add_big_int(&mut prefix28, 1);
                } else {
                    w7_cur += batch;
                }
                hit
            }
            ShaderBackend::Wgsl => {
                let mut res = [0u32; WGSL_RESULT_WORDS];
                state.dispatch_wgsl(args.dispatch_x, &input_data);
                hashes += hashes_per_dispatch;
                add_big_int(&mut input_data, hashes_per_dispatch);
                state.read_result_words(&mut res).await?;

                if res[8] != 0 {
                    let mut out = [0u8; INPUT_SIZE];
                    for (i, &w) in res[..8].iter().enumerate() {
                        out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
                    }
                    Some(out)
                } else {
                    None
                }
            }
        };

        if let Some(found_bytes) = found_bytes {
            let digest = sha2::Sha256::digest(found_bytes);
            let hash = hex::encode(digest);
            if !verify_leading_zero_bits(&digest, effective_difficulty) {
                return Err(anyhow!(
                    "CPU verification failed for input {} -> sha256 {} (expected {} leading zero bits)",
                    hex::encode(found_bytes),
                    hash,
                    effective_difficulty
                ));
            }
            let total_elapsed = compute_start.elapsed();
            let avg_hashrate = (hashes as f64 / total_elapsed.as_secs_f64()).round() as u64;

            println!("Result:");
            println!("  backend: {:?}", args.shader);
            println!("  input: {}", hex::encode(found_bytes));
            println!("  sha256: {}", hash);
            println!(
                "  preparation time: {:?}",
                compute_start.duration_since(program_start)
            );
            println!("  computation elapsed: {:?}", total_elapsed);
            println!(
                "  avg hashrate: {} H/s ({:.3} GH/s)",
                avg_hashrate.to_formatted_string(&Locale::en),
                avg_hashrate as f64 / 1e9
            );
            exit(0);
        }
        counter += 1;
    }
}
