use std::sync::mpsc;

use bitcoin::secp256k1::SecretKey;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::crypto::{
    AffinePoint, BATCH_M, Fe, KEYS_PER_BATCH_PER_THREAD, STRIDE_BITS, build_g_table,
    build_init_tables,
};
use super::pattern::{GpuPatternSpec, MAX_GPU_PATTERNS};

pub const WORKGROUP_SIZE: u32 = 128;
pub const MAX_HITS: usize = 256;

pub const SECP256K1_U32_WGSL: &str = include_str!("shaders/secp256k1.wgsl");
pub const SECP256K1_U64_WGSL: &str = include_str!("shaders/secp256k1_u64.wgsl");
pub const HASH_BECH32_WGSL: &str = include_str!("shaders/hash_bech32.wgsl");
pub const INIT_POINTS_WGSL: &str = include_str!("shaders/init_points.wgsl");
pub const SEARCH_WGSL: &str = include_str!("shaders/search.wgsl");

pub const SLANG_INIT_SPV: &[u8] = include_bytes!("shaders/init_points.spv");
pub const SLANG_SEARCH_SPV: &[u8] = include_bytes!("shaders/search.spv");

/// Shader compilation backend.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ShaderBackend {
    /// WGSL via naga (auto-uses SHADER_INT64 u64 arithmetic when supported, otherwise u32).
    Wgsl,
    /// Pure 32-bit WGSL fallback (for testing or GPUs without SHADER_INT64).
    WgslU32,
    /// Precompiled Slang -> SPIR-V loaded via wgpu PASSTHROUGH_SHADERS (Vulkan).
    Slang,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct InitParams {
    p0: AffinePoint,
    num_threads: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SearchParams {
    batch_start_lo: u32,
    batch_start_hi: u32,
    num_threads: u32,
    steps_per_dispatch: u32,
    bech32_init: u32,
    num_patterns: u32,
    need_checksum: u32,
    _pad1: u32,
    patterns: [GpuPatternSpec; MAX_GPU_PATTERNS],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuHit {
    pub tid: u32,
    pub batch_step_lo: u32,
    pub batch_step_hi: u32,
    pub j_offset: i32,
    pub parity: u32,
    pub pattern_idx: u32,
    pub end_sym: u32,
    pub _pad: u32,
}

impl GpuHit {
    pub fn batch_step(&self) -> u64 {
        (self.batch_step_lo as u64) | ((self.batch_step_hi as u64) << 32)
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ResultBuffer {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    hits: [GpuHit; MAX_HITS],
}

impl Default for ResultBuffer {
    fn default() -> Self {
        Self {
            count: 0,
            _p0: 0,
            _p1: 0,
            _p2: 0,
            hits: [GpuHit::default(); MAX_HITS],
        }
    }
}

#[derive(Clone, Debug)]
pub struct GpuAdapterInfo {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub device_type: wgpu::DeviceType,
    pub driver: String,
    pub supports_int64: bool,
    pub supports_passthrough: bool,
}

fn create_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
}

/// Enumerate all available GPU adapters.
pub fn list_gpus() -> Vec<GpuAdapterInfo> {
    let instance = create_instance();
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    adapters
        .into_iter()
        .enumerate()
        .map(|(index, a)| {
            let info = a.get_info();
            let features = a.features();
            GpuAdapterInfo {
                index,
                name: info.name,
                backend: format!("{:?}", info.backend),
                device_type: info.device_type,
                driver: format!("{} ({})", info.driver, info.driver_info),
                supports_int64: features.contains(wgpu::Features::SHADER_INT64),
                supports_passthrough: features.contains(wgpu::Features::PASSTHROUGH_SHADERS),
            }
        })
        .collect()
}

pub fn select_adapter(gpu_index: Option<usize>) -> Result<(wgpu::Adapter, GpuAdapterInfo), String> {
    let instance = create_instance();
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    if adapters.is_empty() {
        return Err("No wgpu adapters found on this system.".to_string());
    }

    let chosen_idx = if let Some(idx) = gpu_index {
        if idx >= adapters.len() {
            return Err(format!(
                "Requested GPU index {idx} out of range (found {} adapters; use --list-gpus)",
                adapters.len()
            ));
        }
        idx
    } else {
        adapters
            .iter()
            .enumerate()
            .max_by_key(|(_, a)| {
                let info = a.get_info();
                let type_score = match info.device_type {
                    wgpu::DeviceType::DiscreteGpu => 100,
                    wgpu::DeviceType::IntegratedGpu => 50,
                    wgpu::DeviceType::VirtualGpu => 25,
                    wgpu::DeviceType::Other => 10,
                    wgpu::DeviceType::Cpu => 1,
                };
                let backend_score = match info.backend {
                    wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12 => 10,
                    _ => 1,
                };
                type_score + backend_score
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    };

    let adapter = adapters.into_iter().nth(chosen_idx).unwrap();
    let info = adapter.get_info();
    let features = adapter.features();
    let summary = GpuAdapterInfo {
        index: chosen_idx,
        name: info.name,
        backend: format!("{:?}", info.backend),
        device_type: info.device_type,
        driver: format!("{} ({})", info.driver, info.driver_info),
        supports_int64: features.contains(wgpu::Features::SHADER_INT64),
        supports_passthrough: features.contains(wgpu::Features::PASSTHROUGH_SHADERS),
    };
    Ok((adapter, summary))
}

fn storage_bgl_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_bgl_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub struct VanityGpuEngine {
    pub adapter_info: GpuAdapterInfo,
    pub shader_backend: ShaderBackend,
    pub using_int64: bool,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub num_workgroups: u32,
    pub num_threads: u32,
    pub batch_index: u64,
    bech32_init: u32,
    num_patterns: u32,
    need_checksum: u32,
    patterns: [GpuPatternSpec; MAX_GPU_PATTERNS],
    search_pipeline: wgpu::ComputePipeline,
    search_bind_group: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    points_buf: wgpu::Buffer,
    result_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
}

impl VanityGpuEngine {
    pub fn new(
        gpu_index: Option<usize>,
        num_workgroups: u32,
        base_key: &SecretKey,
        bech32_init: u32,
        gpu_patterns: &[GpuPatternSpec],
    ) -> Result<Self, String> {
        Self::new_with_backend(
            gpu_index,
            num_workgroups,
            base_key,
            bech32_init,
            gpu_patterns,
            ShaderBackend::Wgsl,
        )
    }

    pub fn new_with_options(
        gpu_index: Option<usize>,
        num_workgroups: u32,
        base_key: &SecretKey,
        bech32_init: u32,
        gpu_patterns: &[GpuPatternSpec],
        force_u32: bool,
    ) -> Result<Self, String> {
        let backend = if force_u32 {
            ShaderBackend::WgslU32
        } else {
            ShaderBackend::Wgsl
        };
        Self::new_with_backend(
            gpu_index,
            num_workgroups,
            base_key,
            bech32_init,
            gpu_patterns,
            backend,
        )
    }

    pub fn new_with_backend(
        gpu_index: Option<usize>,
        num_workgroups: u32,
        base_key: &SecretKey,
        bech32_init: u32,
        gpu_patterns: &[GpuPatternSpec],
        shader_backend: ShaderBackend,
    ) -> Result<Self, String> {
        if num_workgroups == 0 {
            return Err("num_workgroups must be >= 1".to_string());
        }
        if gpu_patterns.is_empty() || gpu_patterns.len() > MAX_GPU_PATTERNS {
            return Err(format!(
                "Number of compiled GPU patterns ({}) must be in 1..={MAX_GPU_PATTERNS}",
                gpu_patterns.len()
            ));
        }

        let (adapter, adapter_info) = select_adapter(gpu_index)?;

        let (use_int64, required_features, experimental_features) = match shader_backend {
            ShaderBackend::Slang => {
                if !adapter_info.supports_passthrough {
                    return Err(format!(
                        "Adapter '{}' ({}) does not support PASSTHROUGH_SHADERS required by Slang SPIR-V backend.",
                        adapter_info.name, adapter_info.backend
                    ));
                }
                if !adapter_info.supports_int64 {
                    return Err(format!(
                        "Adapter '{}' does not support SHADER_INT64 required by Slang SPIR-V shader.",
                        adapter_info.name
                    ));
                }
                (
                    true,
                    wgpu::Features::PASSTHROUGH_SHADERS | wgpu::Features::SHADER_INT64,
                    unsafe { wgpu::ExperimentalFeatures::enabled() },
                )
            }
            ShaderBackend::Wgsl => {
                let int64 = adapter_info.supports_int64;
                let feats = if int64 {
                    wgpu::Features::SHADER_INT64
                } else {
                    wgpu::Features::empty()
                };
                (int64, feats, wgpu::ExperimentalFeatures::disabled())
            }
            ShaderBackend::WgslU32 => (
                false,
                wgpu::Features::empty(),
                wgpu::ExperimentalFeatures::disabled(),
            ),
        };

        let num_threads = num_workgroups
            .checked_mul(WORKGROUP_SIZE)
            .ok_or_else(|| "num_workgroups * WORKGROUP_SIZE overflow".to_string())?;
        if num_threads > (1u32 << STRIDE_BITS) {
            return Err(format!(
                "num_threads ({num_threads}) exceeds STRIDE_BITS capacity ({})",
                1u32 << STRIDE_BITS
            ));
        }
        let scratch_size = (num_threads as u64)
            * ((BATCH_M + 1) as u64)
            * (std::mem::size_of::<Fe>() as u64);

        let adapter_limits = adapter.limits();
        let mut required_limits = wgpu::Limits::default();
        if scratch_size > required_limits.max_storage_buffer_binding_size as u64 {
            if scratch_size > adapter_limits.max_storage_buffer_binding_size as u64 {
                return Err(format!(
                    "Requested {num_workgroups} workgroups needs {} MB scratch buffer, exceeding adapter max_storage_buffer_binding_size ({} MB)",
                    scratch_size / (1024 * 1024),
                    adapter_limits.max_storage_buffer_binding_size / (1024 * 1024)
                ));
            }
            required_limits.max_storage_buffer_binding_size =
                adapter_limits.max_storage_buffer_binding_size;
            required_limits.max_buffer_size = adapter_limits.max_buffer_size;
        }

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("p2wpkh-vanity-device"),
            required_features,
            required_limits,
            experimental_features,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("Failed to request GPU device: {e}"))?;

        // Explicit bind group & pipeline layouts (required for SPIR-V passthrough and identical for WGSL)
        let init_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("init_bgl"),
            entries: &[
                storage_bgl_entry(0, true),
                storage_bgl_entry(1, true),
                storage_bgl_entry(2, false),
            ],
        });
        let init_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("init_pl"),
            bind_group_layouts: &[Some(&init_bgl)],
            immediate_size: 0,
        });

        let search_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("search_bgl"),
            entries: &[
                uniform_bgl_entry(0),
                storage_bgl_entry(1, true),
                storage_bgl_entry(2, false),
                storage_bgl_entry(3, false),
                storage_bgl_entry(4, false),
            ],
        });
        let search_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("search_pl"),
            bind_group_layouts: &[Some(&search_bgl)],
            immediate_size: 0,
        });

        let (init_module, search_module) = match shader_backend {
            ShaderBackend::Slang => {
                let init_words = wgpu::util::make_spirv_raw(SLANG_INIT_SPV);
                let search_words = wgpu::util::make_spirv_raw(SLANG_SEARCH_SPV);
                let init_mod = unsafe {
                    device.create_shader_module_passthrough(
                        wgpu::ShaderModuleDescriptorPassthrough {
                            label: Some("init_points_slang_spv"),
                            num_workgroups: (WORKGROUP_SIZE, 1, 1),
                            spirv: Some(init_words),
                            dxil: None,
                            msl: None,
                            hlsl: None,
                            glsl: None,
                            wgsl: None,
                            metallib: None,
                        },
                    )
                };
                let search_mod = unsafe {
                    device.create_shader_module_passthrough(
                        wgpu::ShaderModuleDescriptorPassthrough {
                            label: Some("search_slang_spv"),
                            num_workgroups: (WORKGROUP_SIZE, 1, 1),
                            spirv: Some(search_words),
                            dxil: None,
                            msl: None,
                            hlsl: None,
                            glsl: None,
                            wgsl: None,
                            metallib: None,
                        },
                    )
                };
                (init_mod, search_mod)
            }
            ShaderBackend::Wgsl | ShaderBackend::WgslU32 => {
                let secp_wgsl = if use_int64 {
                    SECP256K1_U64_WGSL
                } else {
                    SECP256K1_U32_WGSL
                };
                let init_src = format!("{secp_wgsl}\n{INIT_POINTS_WGSL}");
                let init_mod = unsafe {
                    device.create_shader_module_trusted(
                        wgpu::ShaderModuleDescriptor {
                            label: Some("init_points_shader"),
                            source: wgpu::ShaderSource::Wgsl(init_src.into()),
                        },
                        wgpu::ShaderRuntimeChecks::unchecked(),
                    )
                };
                let search_src = format!("{secp_wgsl}\n{HASH_BECH32_WGSL}\n{SEARCH_WGSL}");
                let search_mod = unsafe {
                    device.create_shader_module_trusted(
                        wgpu::ShaderModuleDescriptor {
                            label: Some("search_shader"),
                            source: wgpu::ShaderSource::Wgsl(search_src.into()),
                        },
                        wgpu::ShaderRuntimeChecks::unchecked(),
                    )
                };
                (init_mod, search_mod)
            }
        };

        let init_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("init_points_pipeline"),
            layout: Some(&init_pl),
            module: &init_module,
            entry_point: Some("init_points"),
            compilation_options: Default::default(),
            cache: None,
        });
        let search_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("search_pipeline"),
            layout: Some(&search_pl),
            module: &search_module,
            entry_point: Some("search_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Allocate persistent points buffer & coalesced batch-inversion scratch buffer
        let points_size = (num_threads as u64) * (std::mem::size_of::<AffinePoint>() as u64);
        let points_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("points_buffer"),
            size: points_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scratch_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scratch_prods_buffer"),
            size: scratch_size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Initialize points on GPU using init_points shader
        let (p0, stride_table) = build_init_tables(base_key);
        let init_params = InitParams {
            p0,
            num_threads,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        let init_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("init_params_buf"),
            contents: bytemuck::bytes_of(&init_params),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let stride_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stride_table_buf"),
            contents: bytemuck::cast_slice(&stride_table),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let init_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("init_bind_group"),
            layout: &init_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: init_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: stride_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: points_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("init_points_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("init_points_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&init_pipeline);
            pass.set_bind_group(0, &init_bind_group, &[]);
            pass.dispatch_workgroups(num_workgroups, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        // Precompute G table and allocate search buffers
        let g_table = build_g_table();
        let g_table_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("g_table_buf"),
            contents: bytemuck::cast_slice(&g_table),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let mut patterns = [GpuPatternSpec::default(); MAX_GPU_PATTERNS];
        for (i, &p) in gpu_patterns.iter().enumerate() {
            patterns[i] = p;
        }
        let need_checksum = if gpu_patterns.iter().any(|p| p.max_end_sym >= 33) {
            1u32
        } else {
            0u32
        };

        let initial_params = SearchParams {
            batch_start_lo: 0,
            batch_start_hi: 0,
            num_threads,
            steps_per_dispatch: 1,
            bech32_init,
            num_patterns: gpu_patterns.len() as u32,
            need_checksum,
            _pad1: 0,
            patterns,
        };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("search_params_buf"),
            contents: bytemuck::bytes_of(&initial_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let empty_results = ResultBuffer::default();
        let result_size = std::mem::size_of::<ResultBuffer>() as u64;
        let result_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("result_buf"),
            contents: bytemuck::bytes_of(&empty_results),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_buf"),
            size: result_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let search_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("search_bind_group"),
            layout: &search_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: points_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: result_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scratch_buf.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            adapter_info,
            shader_backend,
            using_int64: use_int64,
            device,
            queue,
            num_workgroups,
            num_threads,
            batch_index: 0,
            bech32_init,
            num_patterns: gpu_patterns.len() as u32,
            need_checksum,
            patterns,
            search_pipeline,
            search_bind_group,
            params_buf,
            points_buf,
            result_buf,
            readback_buf,
        })
    }

    pub fn set_patterns(&mut self, bech32_init: u32, gpu_patterns: &[GpuPatternSpec]) -> Result<(), String> {
        if gpu_patterns.is_empty() || gpu_patterns.len() > MAX_GPU_PATTERNS {
            return Err("Invalid gpu_patterns count".to_string());
        }
        self.bech32_init = bech32_init;
        self.num_patterns = gpu_patterns.len() as u32;
        self.need_checksum = if gpu_patterns.iter().any(|p| p.max_end_sym >= 33) {
            1u32
        } else {
            0u32
        };
        self.patterns = [GpuPatternSpec::default(); MAX_GPU_PATTERNS];
        for (i, &p) in gpu_patterns.iter().enumerate() {
            self.patterns[i] = p;
        }
        Ok(())
    }

    pub fn keys_per_step(&self) -> u64 {
        (self.num_threads as u64) * KEYS_PER_BATCH_PER_THREAD
    }

    pub fn dispatch_steps(&mut self, steps_per_dispatch: u32) -> Result<(Vec<GpuHit>, u32), String> {
        let params = SearchParams {
            batch_start_lo: (self.batch_index & 0xFFFF_FFFF) as u32,
            batch_start_hi: (self.batch_index >> 32) as u32,
            num_threads: self.num_threads,
            steps_per_dispatch,
            bech32_init: self.bech32_init,
            num_patterns: self.num_patterns,
            need_checksum: self.need_checksum,
            _pad1: 0,
            patterns: self.patterns,
        };
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        let zero_count = 0u32;
        self.queue
            .write_buffer(&self.result_buf, 0, bytemuck::bytes_of(&zero_count));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("search_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("search_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.search_pipeline);
            pass.set_bind_group(0, &self.search_bind_group, &[]);
            pass.dispatch_workgroups(self.num_workgroups, 1, 1);
        }
        let result_size = std::mem::size_of::<ResultBuffer>() as u64;
        encoder.copy_buffer_to_buffer(&self.result_buf, 0, &self.readback_buf, 0, result_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("Readback channel closed: {e}"))?
            .map_err(|e| format!("Readback map failed: {e:?}"))?;

        let data = slice.get_mapped_range();
        let res_buf: &ResultBuffer = bytemuck::from_bytes(&data);
        let total_count = res_buf.count;
        let capped = (total_count as usize).min(MAX_HITS);
        let hits = res_buf.hits[..capped].to_vec();
        drop(data);
        self.readback_buf.unmap();

        self.batch_index += steps_per_dispatch as u64;
        Ok((hits, total_count))
    }

    pub fn read_points(&self, count: usize) -> Result<Vec<AffinePoint>, String> {
        let count = count.min(self.num_threads as usize);
        let byte_len = (count * std::mem::size_of::<AffinePoint>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("points_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("points_copy_encoder"),
            });
        encoder.copy_buffer_to_buffer(&self.points_buf, 0, &staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("Channel error: {e}"))?
            .map_err(|e| format!("Map error: {e:?}"))?;

        let data = slice.get_mapped_range();
        let pts: Vec<AffinePoint> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(pts)
    }
}
