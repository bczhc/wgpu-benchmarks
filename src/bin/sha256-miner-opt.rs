//! Optimized GPU SHA-256 miner benchmark (wgpu)
//!
//! Why this is ~8-10x faster than the original `sha256-miner.rs` on Vulkan:
//! - Eliminates all dynamically-indexed local arrays (`SHA256_CTX.data[64]`, `m[64]`,
//!   `this_input[32]`, `buf[32]`, `k[64]`) that caused local-memory spilling under naga + Vulkan.
//! - Keeps the 32-byte input in 8 scalar `u32` registers with 256-bit carry addition.
//! - Uses a 16-word rolling register schedule (`w0..w15`) with 64 unrolled SHA-256 rounds
//!   and inlined `K` constants (generated in Rust while keeping the outer `ITERATIONS_PER_THREAD`
//!   loop rolled for compact I-cache footprint and fast compile time).
//! - Checks target difficulty directly on the big-endian `u32` digest words without unpacking bytes.

use anyhow::anyhow;
use bytemuck::{bytes_of, cast_slice_mut};
use clap::Parser;
use num_format::{Locale, ToFormattedString};
use sha2::Digest;
use std::process::exit;
use std::time::Instant;
use tokio::sync::oneshot;
use wgpu::wgt::PollType;
use wgpu::{
    Backends, BindGroup, BindGroupDescriptor, BindGroupEntry, BindingResource, Buffer,
    BufferBinding, BufferDescriptor, BufferUsages, ComputePipeline, ComputePipelineDescriptor,
    Device, DeviceDescriptor, Instance, InstanceDescriptor, MapMode, PipelineCompilationOptions,
    Queue, ShaderModuleDescriptor, ShaderRuntimeChecks, ShaderSource,
};
use wgpu_benchmarks::{default, set_up_logger};

const INPUT_SIZE: usize = 32;
const RESULT_WORDS: usize = 9; // 8 words of input + 1 found flag
const RESULT_BUFFER_BYTES: u64 = (RESULT_WORDS * size_of::<u32>()) as u64;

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

#[derive(Parser, Debug)]
#[command(about = "Optimized GPU SHA-256 Miner Simulator (wgpu)")]
struct Args {
    /// Number of threads per workgroup (WORKGROUP_SIZE)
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

    /// Starting 32-byte input in hex (little-endian counter)
    #[arg(long)]
    start: Option<String>,

    /// Disable naga shader runtime checks (bounds checks & force_loop_bounding)
    #[arg(long, default_value_t = false)]
    unchecked: bool,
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
    device: Device,
    queue: Queue,
    pipeline: ComputePipeline,
    input_buffer: Buffer,
    result_buffer: Buffer,
    map_read_buffer: Buffer,
    bind_group: BindGroup,
}

impl State {
    async fn new(args: &Args) -> anyhow::Result<Self> {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::from_env().unwrap_or_default(),
            flags: Default::default(),
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        });
        let adapter = instance.request_adapter(&default!()).await?;
        eprintln!("Adapter: {:?}", adapter.get_info());
        let (device, queue) = adapter.request_device(&DeviceDescriptor::default()).await?;

        let wgsl = generate_wgsl(args.difficulty);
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
                    (
                        "RUNS_PER_DISPATCH",
                        (args.dispatch_x * args.workgroup_size) as f64,
                    ),
                ],
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        });

        let input_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("start-input"),
            size: INPUT_SIZE as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let result_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("result"),
            size: RESULT_BUFFER_BYTES,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let map_read_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("result-readback"),
            size: RESULT_BUFFER_BYTES,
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
                        buffer: &input_buffer,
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

        Ok(Self {
            device,
            queue,
            pipeline,
            input_buffer,
            result_buffer,
            map_read_buffer,
            bind_group,
        })
    }

    fn compute_dispatch(&self, workgroups_x: u32, start: &[u8; INPUT_SIZE]) {
        let mut words = [0u32; 8];
        for (i, chunk) in start.chunks_exact(4).enumerate() {
            words[i] = u32::from_le_bytes(chunk.try_into().unwrap());
        }
        self.queue
            .write_buffer(&self.input_buffer, 0, bytes_of(&words));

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

    async fn read_result(&self, to: &mut [u32; RESULT_WORDS]) -> anyhow::Result<()> {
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

fn add_big_int(data: &mut [u8; 32], mut carry: u64) {
    for byte in data.iter_mut() {
        if carry == 0 {
            break;
        }
        let sum = *byte as u64 + (carry & 0xFF);
        *byte = (sum & 0xFF) as u8;
        carry = (carry >> 8) + (sum >> 8);
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let program_start = Instant::now();
    set_up_logger();

    let args = Args::parse();
    if args.difficulty > 256 {
        return Err(anyhow!("difficulty must be <= 256"));
    }
    let runs_per_dispatch = args
        .dispatch_x
        .checked_mul(args.workgroup_size)
        .ok_or_else(|| anyhow!("dispatch_x * workgroup_size overflowed u32"))?;
    let hashes_per_dispatch = runs_per_dispatch
        .checked_mul(args.iterations)
        .ok_or_else(|| anyhow!("runs_per_dispatch * iterations must fit in u32"))?;

    eprintln!("Args: {:?}", args);

    let arg_start = hex::decode(args.start.as_deref().unwrap_or_default())?;
    if arg_start.len() > INPUT_SIZE {
        return Err(anyhow!("Length of `start` must be <= 32"));
    }

    let state = State::new(&args).await?;
    let mut input_data = [0_u8; INPUT_SIZE];
    input_data[..arg_start.len()].copy_from_slice(&arg_start);
    let mut result = [0_u32; RESULT_WORDS];
    let mut counter = 0_usize;
    let compute_start = Instant::now();
    let mut hashes = 0_u64;

    loop {
        let elapsed = compute_start.elapsed();
        let hashrate = if elapsed.as_secs_f64() > 0.0 {
            (hashes as f64 / elapsed.as_secs_f64()).round() as u64
        } else {
            0
        };
        eprintln!(
            "dispatch: {}, start: {}, elapsed: {:?}, hashes: {}, hashrate: {} H/s",
            counter,
            hex::encode(input_data),
            elapsed,
            hashes.to_formatted_string(&Locale::en),
            hashrate.to_formatted_string(&Locale::en)
        );

        state.compute_dispatch(args.dispatch_x, &input_data);
        hashes += hashes_per_dispatch as u64;
        add_big_int(&mut input_data, hashes_per_dispatch as u64);
        state.read_result(&mut result).await?;

        if result[8] != 0 {
            let mut found_bytes = [0u8; INPUT_SIZE];
            for (i, &w) in result[..8].iter().enumerate() {
                found_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            let hash = hex::encode(sha2::Sha256::digest(found_bytes));
            let total_elapsed = compute_start.elapsed();
            let avg_hashrate = (hashes as f64 / total_elapsed.as_secs_f64()).round() as u64;

            println!("Result:");
            println!("  input: {}", hex::encode(found_bytes));
            println!("  sha256: {}", hash);
            println!(
                "  preparation time: {:?}",
                compute_start.duration_since(program_start)
            );
            println!("  computation elapsed: {:?}", total_elapsed);
            println!(
                "  avg hashrate: {} H/s",
                avg_hashrate.to_formatted_string(&Locale::en)
            );
            exit(0);
        }
        counter += 1;
    }
}
