use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

pub const WORKGROUP_SIZE: u32 = 256;
pub const MAX_GPU_HITS: usize = 4096;

/// Largest k such that x1 = 9*k + 1 <= u32::MAX (so x1*(x1-1) < 2^64 and i <= 19).
pub const K_MAX_U64_PATH: u64 = (u32::MAX as u64 - 1) / 9;
/// Largest k such that x1 = 9*k + 1 <= u64::MAX.
pub const K_MAX_U128_PATH: u64 = (u64::MAX - 1) / 9;

pub const WGSL_U64: &str = include_str!("shaders/kaprekar_u64.wgsl");
pub const WGSL_U128: &str = include_str!("shaders/kaprekar_u128.wgsl");
pub const SLANG_U64_SPV: &[u8] = include_bytes!("shaders/kaprekar_u64.spv");
pub const SLANG_U128_SPV: &[u8] = include_bytes!("shaders/kaprekar_u128.spv");

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ShaderBackend {
    Slang,
    Wgsl,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct KaprekarHit {
    pub n: u128,
    pub part1: u128,
    pub part2: u128,
}

/// Exact CPU check matching `/home/bczhc/code/rust/apps/kaprekar/src/main.rs`.
#[inline(always)]
pub fn check_split(n: u128) -> Option<(u128, u128)> {
    let mut i = 1_u32;
    loop {
        let m = 10_u128.pow(i);
        let part1 = n / m;
        let part2 = n % m;
        if (part1 + part2).checked_mul(part1 + part2) == Some(n) {
            return Some((part1, part2));
        }
        if part1 < 10 {
            break None;
        }
        i += 1;
    }
}

/// Exact reference verification (no external BigInt needed since (p1+p2)^2 == n fits in u128).
#[inline(always)]
pub fn verify_hit(n: u128, p1: u128, p2: u128) -> bool {
    p1.checked_add(p2)
        .and_then(|s| s.checked_mul(s))
        == Some(n)
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct BatchParams {
    k_base_lo: u32,
    k_base_hi: u32,
    k_end_lo: u32,
    k_end_hi: u32,
    iters_per_thread: u32,
    i_min: u32,
    i_max: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct DivEntry {
    inv64_lo: u32,
    inv64_hi: u32,
    bound64_lo: u32,
    bound64_hi: u32,
    ddq64_lo: u32,
    ddq64_hi: u32,
    _pad0: u32,
    _pad1: u32,
    inv128: [u32; 4],
    bound128: [u32; 4],
    ddq128: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct HitRaw {
    x_lo: u32,
    x_hi: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct HitBuffer {
    count: u32,
    _pad: u32,
    hits: [HitRaw; MAX_GPU_HITS],
}

impl Default for HitBuffer {
    fn default() -> Self {
        Self {
            count: 0,
            _pad: 0,
            hits: [HitRaw::default(); MAX_GPU_HITS],
        }
    }
}

fn mod_inv_u64(a: u64) -> u64 {
    debug_assert!(a & 1 == 1);
    let mut x = 1u64;
    for _ in 0..6 {
        x = x.wrapping_mul(2u64.wrapping_sub(a.wrapping_mul(x)));
    }
    assert_eq!(a.wrapping_mul(x), 1);
    x
}

fn mod_inv_u128(a: u128) -> u128 {
    debug_assert!(a & 1 == 1);
    let mut x = 1u128;
    for _ in 0..7 {
        x = x.wrapping_mul(2u128.wrapping_sub(a.wrapping_mul(x)));
    }
    assert_eq!(a.wrapping_mul(x), 1);
    x
}

fn split_u128_words(v: u128) -> [u32; 4] {
    [
        (v & 0xFFFF_FFFF) as u32,
        ((v >> 32) & 0xFFFF_FFFF) as u32,
        ((v >> 64) & 0xFFFF_FFFF) as u32,
        ((v >> 96) & 0xFFFF_FFFF) as u32,
    ]
}

fn build_div_table() -> [DivEntry; 39] {
    let mut table = [DivEntry::default(); 39];
    let mut pow10: u128 = 1;
    for i in 1..=38 {
        pow10 *= 10;
        let m128 = pow10 - 1;
        let inv128 = mod_inv_u128(m128);
        let bound128 = u128::MAX / m128;
        let ddq128 = inv128.wrapping_mul(162);

        let (inv64, bound64, ddq64) = if i <= 19 {
            let m64 = m128 as u64;
            let inv = mod_inv_u64(m64);
            let bnd = u64::MAX / m64;
            let ddq = inv.wrapping_mul(162);
            (inv, bnd, ddq)
        } else {
            (0, 0, 0)
        };

        table[i] = DivEntry {
            inv64_lo: inv64 as u32,
            inv64_hi: (inv64 >> 32) as u32,
            bound64_lo: bound64 as u32,
            bound64_hi: (bound64 >> 32) as u32,
            ddq64_lo: ddq64 as u32,
            ddq64_hi: (ddq64 >> 32) as u32,
            _pad0: 0,
            _pad1: 0,
            inv128: split_u128_words(inv128),
            bound128: split_u128_words(bound128),
            ddq128: split_u128_words(ddq128),
        };
    }
    table
}

/// Exact `[i_min, i_max]` split exponent bounds for any `x` in `[x_lo, x_hi]` (`x_lo >= 2`).
fn exponent_bounds(x_lo: u64, x_hi: u64) -> (u32, u32) {
    let x_lo_128 = x_lo as u128;
    let x_hi_128 = x_hi as u128;
    let max_prod = x_hi_128 * x_hi_128.saturating_sub(1);

    let mut i_min = 1u32;
    let mut pow10: u128 = 10;
    while i_min < 38 && pow10 < x_lo_128 {
        i_min += 1;
        pow10 *= 10;
    }

    let mut i_max = 1u32;
    let mut p: u128 = 10;
    for i in 1..=38u32 {
        if p - 1 <= max_prod {
            i_max = i;
        } else {
            break;
        }
        if i < 38 {
            p *= 10;
        }
    }
    if i_max < i_min {
        i_max = i_min;
    }
    (i_min, i_max)
}

#[derive(Clone, Debug)]
pub struct GpuAdapterSummary {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub driver: String,
    pub supports_int64: bool,
    pub supports_passthrough: bool,
}

fn create_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
}

pub fn list_gpus() -> Vec<GpuAdapterSummary> {
    let instance = create_instance();
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    adapters
        .into_iter()
        .enumerate()
        .map(|(index, a)| {
            let info = a.get_info();
            let feats = a.features();
            GpuAdapterSummary {
                index,
                name: info.name,
                backend: format!("{:?}", info.backend),
                driver: format!("{} ({})", info.driver, info.driver_info),
                supports_int64: feats.contains(wgpu::Features::SHADER_INT64),
                supports_passthrough: feats.contains(wgpu::Features::PASSTHROUGH_SHADERS),
            }
        })
        .collect()
}

fn select_adapter(gpu_index: Option<usize>) -> Result<(wgpu::Adapter, GpuAdapterSummary), String> {
    let instance = create_instance();
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    if adapters.is_empty() {
        return Err("No wgpu adapters found.".to_string());
    }
    let idx = if let Some(i) = gpu_index {
        if i >= adapters.len() {
            return Err(format!("GPU index {i} out of range (found {})", adapters.len()));
        }
        i
    } else {
        adapters
            .iter()
            .enumerate()
            .max_by_key(|(_, a)| {
                let info = a.get_info();
                let t = match info.device_type {
                    wgpu::DeviceType::DiscreteGpu => 100,
                    wgpu::DeviceType::IntegratedGpu => 50,
                    wgpu::DeviceType::VirtualGpu => 25,
                    wgpu::DeviceType::Other => 10,
                    wgpu::DeviceType::Cpu => 1,
                };
                let b = match info.backend {
                    wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12 => 10,
                    _ => 1,
                };
                t + b
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    };
    let adapter = adapters.into_iter().nth(idx).unwrap();
    let info = adapter.get_info();
    let feats = adapter.features();
    let summary = GpuAdapterSummary {
        index: idx,
        name: info.name,
        backend: format!("{:?}", info.backend),
        driver: format!("{} ({})", info.driver, info.driver_info),
        supports_int64: feats.contains(wgpu::Features::SHADER_INT64),
        supports_passthrough: feats.contains(wgpu::Features::PASSTHROUGH_SHADERS),
    };
    Ok((adapter, summary))
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SearchStats {
    pub bases_scanned: u64,
    pub dispatches_u64: u64,
    pub dispatches_u128: u64,
    pub raw_gpu_hits: u64,
}

pub struct KaprekarGpuEngine {
    pub adapter_info: GpuAdapterSummary,
    pub backend: ShaderBackend,
    pub workgroups: u32,
    pub iters_per_thread: u32,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline_u64: wgpu::ComputePipeline,
    pipeline_u128: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    hit_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
}

impl KaprekarGpuEngine {
    pub fn new(
        gpu_index: Option<usize>,
        backend: ShaderBackend,
        workgroups: u32,
        iters_per_thread: u32,
    ) -> Result<Self, String> {
        if workgroups == 0 || iters_per_thread == 0 {
            return Err("workgroups and iters_per_thread must be >= 1".to_string());
        }

        let (adapter, adapter_info) = select_adapter(gpu_index)?;
        if !adapter_info.supports_int64 {
            return Err(format!(
                "Adapter '{}' does not support SHADER_INT64.",
                adapter_info.name
            ));
        }

        let (required_features, experimental_features) = match backend {
            ShaderBackend::Slang => {
                if !adapter_info.supports_passthrough {
                    return Err(format!(
                        "Adapter '{}' ({}) does not support PASSTHROUGH_SHADERS.",
                        adapter_info.name, adapter_info.backend
                    ));
                }
                (
                    wgpu::Features::SHADER_INT64 | wgpu::Features::PASSTHROUGH_SHADERS,
                    unsafe { wgpu::ExperimentalFeatures::enabled() },
                )
            }
            ShaderBackend::Wgsl => (
                wgpu::Features::SHADER_INT64,
                wgpu::ExperimentalFeatures::disabled(),
            ),
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("kaprekar-gpu-device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            experimental_features,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("Failed to request GPU device: {e}"))?;

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kaprekar_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kaprekar_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let (mod_u64, mod_u128) = match backend {
            ShaderBackend::Slang => {
                let w64 = wgpu::util::make_spirv_raw(SLANG_U64_SPV);
                let w128 = wgpu::util::make_spirv_raw(SLANG_U128_SPV);
                let m64 = unsafe {
                    device.create_shader_module_passthrough(
                        wgpu::ShaderModuleDescriptorPassthrough {
                            label: Some("kaprekar_slang_u64"),
                            num_workgroups: (WORKGROUP_SIZE, 1, 1),
                            spirv: Some(w64),
                            dxil: None,
                            msl: None,
                            hlsl: None,
                            glsl: None,
                            wgsl: None,
                            metallib: None,
                        },
                    )
                };
                let m128 = unsafe {
                    device.create_shader_module_passthrough(
                        wgpu::ShaderModuleDescriptorPassthrough {
                            label: Some("kaprekar_slang_u128"),
                            num_workgroups: (WORKGROUP_SIZE, 1, 1),
                            spirv: Some(w128),
                            dxil: None,
                            msl: None,
                            hlsl: None,
                            glsl: None,
                            wgsl: None,
                            metallib: None,
                        },
                    )
                };
                (m64, m128)
            }
            ShaderBackend::Wgsl => {
                let m64 = unsafe {
                    device.create_shader_module_trusted(
                        wgpu::ShaderModuleDescriptor {
                            label: Some("kaprekar_wgsl_u64"),
                            source: wgpu::ShaderSource::Wgsl(WGSL_U64.into()),
                        },
                        wgpu::ShaderRuntimeChecks::unchecked(),
                    )
                };
                let m128 = unsafe {
                    device.create_shader_module_trusted(
                        wgpu::ShaderModuleDescriptor {
                            label: Some("kaprekar_wgsl_u128"),
                            source: wgpu::ShaderSource::Wgsl(WGSL_U128.into()),
                        },
                        wgpu::ShaderRuntimeChecks::unchecked(),
                    )
                };
                (m64, m128)
            }
        };

        let pipeline_u64 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("kaprekar_pipe_u64"),
            layout: Some(&pl),
            module: &mod_u64,
            entry_point: Some("search_u64"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_u128 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("kaprekar_pipe_u128"),
            layout: Some(&pl),
            module: &mod_u128,
            entry_point: Some("search_u128"),
            compilation_options: Default::default(),
            cache: None,
        });

        let div_table = build_div_table();
        let div_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kaprekar_div_table"),
            contents: bytemuck::bytes_of(&div_table),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kaprekar_params"),
            size: std::mem::size_of::<BatchParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let hit_buf_size = std::mem::size_of::<HitBuffer>() as u64;
        let hit_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kaprekar_hit_buf"),
            size: hit_buf_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kaprekar_readback"),
            size: hit_buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kaprekar_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: div_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: hit_buf.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            adapter_info,
            backend,
            workgroups,
            iters_per_thread,
            device,
            queue,
            pipeline_u64,
            pipeline_u128,
            bind_group,
            params_buf,
            hit_buf,
            readback_buf,
        })
    }

    fn dispatch_k_chunk(
        &self,
        k_start: u64,
        k_end: u64,
        use_u128: bool,
        iters: u32,
        stats: &mut SearchStats,
    ) -> Result<Vec<u64>, String> {
        let total_k = k_end - k_start + 1;
        let needed_threads = total_k.div_ceil(iters as u64);
        let wg = needed_threads.div_ceil(WORKGROUP_SIZE as u64) as u32;

        let x_lo = k_start * 9;
        let x_hi = k_end * 9 + 1;
        let (i_min, mut i_max) = exponent_bounds(x_lo, x_hi);
        if !use_u128 && i_max > 19 {
            i_max = 19;
        }

        let params = BatchParams {
            k_base_lo: k_start as u32,
            k_base_hi: (k_start >> 32) as u32,
            k_end_lo: k_end as u32,
            k_end_hi: (k_end >> 32) as u32,
            iters_per_thread: iters,
            i_min,
            i_max,
            _pad: 0,
        };

        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        let zero_count: [u32; 2] = [0, 0];
        self.queue
            .write_buffer(&self.hit_buf, 0, bytemuck::bytes_of(&zero_count));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kaprekar_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kaprekar_pass"),
                timestamp_writes: None,
            });
            if use_u128 {
                pass.set_pipeline(&self.pipeline_u128);
                stats.dispatches_u128 += 1;
            } else {
                pass.set_pipeline(&self.pipeline_u64);
                stats.dispatches_u64 += 1;
            }
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(wg, 1, 1);
        }

        let copy_size = std::mem::size_of::<HitBuffer>() as u64;
        encoder.copy_buffer_to_buffer(&self.hit_buf, 0, &self.readback_buf, 0, copy_size);
        self.queue.submit([encoder.finish()]);

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| format!("Readback channel error: {e}"))?
            .map_err(|e| format!("Readback map error: {e}"))?;

        let data = slice.get_mapped_range();
        let hit_buf: &HitBuffer = bytemuck::from_bytes(&data);
        let count = hit_buf.count as usize;
        stats.raw_gpu_hits += count as u64;

        if count > MAX_GPU_HITS {
            drop(data);
            self.readback_buf.unmap();
            if total_k <= 1 {
                return Err(format!(
                    "GPU hit buffer overflow ({count} > {MAX_GPU_HITS}) at k={k_start}"
                ));
            }
            let mid = k_start + total_k / 2;
            let mut left = self.dispatch_k_chunk(k_start, mid - 1, use_u128, iters, stats)?;
            let mut right = self.dispatch_k_chunk(mid, k_end, use_u128, iters, stats)?;
            left.append(&mut right);
            return Ok(left);
        }

        let mut raw_xs = Vec::with_capacity(count);
        for h in &hit_buf.hits[..count] {
            raw_xs.push((h.x_lo as u64) | ((h.x_hi as u64) << 32));
        }
        drop(data);
        self.readback_buf.unmap();
        Ok(raw_xs)
    }

    /// Search all bases `x` in `start.isqrt()..=end.isqrt()` (exact match to original `kaprekar`).
    /// Calls `on_hit` in strictly ascending order of `n`.
    pub fn search_range<F>(
        &self,
        start: u128,
        end: u128,
        force_u128: bool,
        mut on_hit: F,
    ) -> Result<SearchStats, String>
    where
        F: FnMut(KaprekarHit),
    {
        let mut stats = SearchStats::default();
        if start > end {
            return Ok(stats);
        }
        let base_min = start.isqrt() as u64;
        let base_max = end.isqrt() as u64;
        stats.bases_scanned = (base_max - base_min).saturating_add(1);

        // Handle small x <= 10_000 on CPU (< 0.05 ms) to avoid tiny M_i (9, 99, 999, 9999)
        // generating dense false-positive atomic hits on GPU.
        const CPU_SMALL_MAX: u64 = 10_000;
        let cpu_end = base_max.min(CPU_SMALL_MAX);
        if base_min <= cpu_end {
            for small_x in base_min..=cpu_end {
                let rem9 = small_x % 9;
                if rem9 != 0 && rem9 != 1 {
                    continue;
                }
                let n = (small_x as u128) * (small_x as u128);
                if let Some((p1, p2)) = check_split(n) {
                    debug_assert!(verify_hit(n, p1, p2));
                    on_hit(KaprekarHit {
                        n,
                        part1: p1,
                        part2: p2,
                    });
                }
            }
        }

        if base_max <= CPU_SMALL_MAX {
            return Ok(stats);
        }

        let gpu_base_min = base_min.max(CPU_SMALL_MAX + 1);
        let k_min = (gpu_base_min / 9).max(1);
        let k_max = (base_max / 9).min(K_MAX_U128_PATH);
        if k_min > k_max {
            return Ok(stats);
        }

        let target_threads = (self.workgroups as u64) * (WORKGROUP_SIZE as u64);
        let k_per_dispatch = target_threads * (self.iters_per_thread as u64);

        // Split at every decimal decade k_p = (10^d - 1) / 9 (where x1 = 10^d) AND at
        // K_MAX_U64_PATH so every GPU dispatch has tight [i_min, i_max] with i_min = d
        // (eliminating smaller-M_i false-positive storms) and uses search_u64 for x < 2^32.
        let mut split_points: Vec<u64> = Vec::with_capacity(20);
        let mut pow10: u128 = 10_000; // 10^4
        for _d in 4..=19 {
            let kp = ((pow10 - 1) / 9) as u64;
            split_points.push(kp);
            pow10 *= 10;
        }
        if !force_u128 {
            split_points.push(K_MAX_U64_PATH);
        }
        split_points.sort_unstable();
        split_points.dedup();

        let mut segments: Vec<(u64, u64, bool)> = Vec::new();
        let mut seg_cur = k_min;
        for &sp in &split_points {
            if sp < seg_cur {
                continue;
            }
            if sp >= k_max {
                break;
            }
            let use_u128 = force_u128 || sp > K_MAX_U64_PATH;
            segments.push((seg_cur, sp, use_u128));
            seg_cur = sp + 1;
        }
        if seg_cur <= k_max {
            let use_u128 = force_u128 || k_max > K_MAX_U64_PATH;
            segments.push((seg_cur, k_max, use_u128));
        }

        for (seg_start, seg_end, use_u128) in segments {
            let mut k_cur = seg_start;
            while k_cur <= seg_end {
                let k_batch_end = k_cur
                    .saturating_add(k_per_dispatch - 1)
                    .min(seg_end);
                let batch_k = k_batch_end - k_cur + 1;
                let eff_iters = batch_k
                    .div_ceil(target_threads)
                    .clamp(1, self.iters_per_thread as u64) as u32;

                let mut raw_xs = self.dispatch_k_chunk(
                    k_cur,
                    k_batch_end,
                    use_u128,
                    eff_iters,
                    &mut stats,
                )?;

                if !raw_xs.is_empty() {
                    raw_xs.sort_unstable();
                    raw_xs.dedup();
                    for x in raw_xs {
                        if x < gpu_base_min || x > base_max {
                            continue;
                        }
                        let n = (x as u128) * (x as u128);
                        if let Some((p1, p2)) = check_split(n) {
                            debug_assert!(verify_hit(n, p1, p2));
                            if verify_hit(n, p1, p2) {
                                on_hit(KaprekarHit {
                                    n,
                                    part1: p1,
                                    part2: p2,
                                });
                            }
                        }
                    }
                }

                if k_batch_end == seg_end {
                    break;
                }
                k_cur = k_batch_end + 1;
            }
        }

        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_div_table_inverses_and_bounds() {
        let tbl = build_div_table();
        let mut pow10 = 1u128;
        for i in 1..=38 {
            pow10 *= 10;
            let m = pow10 - 1;
            let e = tbl[i];
            let inv128 = (e.inv128[0] as u128)
                | ((e.inv128[1] as u128) << 32)
                | ((e.inv128[2] as u128) << 64)
                | ((e.inv128[3] as u128) << 96);
            let bnd128 = (e.bound128[0] as u128)
                | ((e.bound128[1] as u128) << 32)
                | ((e.bound128[2] as u128) << 64)
                | ((e.bound128[3] as u128) << 96);
            assert_eq!(m.wrapping_mul(inv128), 1);
            assert_eq!(bnd128, u128::MAX / m);
            // Verify exact divisibility test on a multiple (that fits in u128) and a non-multiple
            let k_mult = 7u128.min(bnd128);
            let mult = m.wrapping_mul(k_mult);
            assert!(mult.wrapping_mul(inv128) <= bnd128);
            assert!(mult.wrapping_add(1).wrapping_mul(inv128) > bnd128);
            if i <= 19 {
                let inv64 = (e.inv64_lo as u64) | ((e.inv64_hi as u64) << 32);
                let bnd64 = (e.bound64_lo as u64) | ((e.bound64_hi as u64) << 32);
                let m64 = m as u64;
                assert_eq!(m64.wrapping_mul(inv64), 1);
                assert_eq!(bnd64, u64::MAX / m64);
            }
        }
    }
}
