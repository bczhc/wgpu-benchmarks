//! Optimized wgpu port of https://cznull.github.io/vsbm
//!
//! Improvements over `vsbm.rs`:
//! 1. Algebraic power-8 Mandelbulb kernel (no `atan2`/`acos`/`sin`/`cos`, ~84x more accurate than
//!    vkd3d's fast-trig approximation and ~2x faster than `GLSL.std.450 Atan2/Acos`).
//! 2. Optional `ShaderRuntimeChecks::unchecked()` to remove `naga`'s `force_loop_bounding`
//!    (`uint2` counter inside every raymarch & kernel iteration).
//! 3. Live mode switching via keys 1-4 (`orig`, `fast-trig`, `algebraic`, `algebraic-unchecked`).
//! 4. Exact HiDPI physical pixel sizing (`--size 1024` => exact 1024x1024 physical px on fractional
//!    Wayland scaling) with dynamic canvas resolution passed via immediates.
//! 5. Drives `Mailbox`/`Immediate` rendering in `about_to_wait` (avoiding winit's Wayland
//!    `wl_surface.frame` callback quantization) with `CompositeAlphaMode::Opaque`.

use bytemuck::{Pod, Zeroable, bytes_of};
use clap::{Parser, ValueEnum};
use std::sync::Arc;
use wgpu::{
    Backends, ColorTargetState, CommandEncoderDescriptor, CompositeAlphaMode,
    CurrentSurfaceTexture, DeviceDescriptor, Features, FragmentState, Instance, InstanceDescriptor,
    InstanceFlags, Limits, LoadOp, LoadOpDontCare, MultisampleState, Operations,
    PipelineLayoutDescriptor, PresentMode, PrimitiveState, RenderPassColorAttachment,
    RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor, RequestAdapterOptions,
    ShaderModuleDescriptor, ShaderRuntimeChecks, ShaderSource, StoreOp, Surface,
    SurfaceConfiguration, TextureFormat, TextureUsages, TextureViewDescriptor, VertexState,
};
use wgpu_benchmarks::FpsStat;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalSize};
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const BASE_WGSL: &str = include_str!("../vsbm.wgsl");

const FAST_TRIG_HELPERS: &str = r#"
fn fast_atan2(y: f32, x: f32) -> f32 {
    let ax = abs(x);
    let ay = abs(y);
    let t0 = min(ax, ay) / max(ax, ay);
    let t1 = t0 * t0;
    var r = 0.0208351;
    r = r * t1 - 0.085133;
    r = r * t1 + 0.180141;
    r = r * t1 - 0.3302995;
    r = r * t1 + 0.999866;
    r = r * t0;
    r = select(r, 1.5707963 - r, ay > ax);
    r = select(r, r - 3.1415927, x < 0.0);
    r = select(r, -r, (min(x, y) < 0.0) && (max(x, y) >= 0.0));
    return r;
}

fn fast_acos(x: f32) -> f32 {
    let ax = abs(x);
    var r = -0.0187293;
    r = r * ax + 0.0742610;
    r = r * ax - 0.2121144;
    r = r * ax + 1.5707288;
    r = r * sqrt(1.0 - ax);
    return select(r, 3.1415927 - r, x < 0.0);
}
"#;

const ALGEBRAIC_KERNEL: &str = r#"fn kernel(ver: vec3f) -> f32 {
    var a = ver;
    for (var i: i32 = 0; i < KERNEL_ITERATIONS; i++) {
        let x2 = a.x * a.x;
        let y2 = a.y * a.y;
        let z2 = a.z * a.z;
        let rho2 = x2 + y2;
        let r2 = rho2 + z2;
        let r4 = r2 * r2;
        let b = r4 * r4;

        let zm = z2 - rho2;
        let z4_re = zm * zm - 4.0 * z2 * rho2;
        let z4_im_over_rho = 4.0 * a.z * zm;
        let z8_re = z4_re * z4_re - z4_im_over_rho * z4_im_over_rho * rho2;
        let z8_im_over_rho = 2.0 * z4_re * z4_im_over_rho;

        let p2_re = x2 - y2;
        let p2_im = 2.0 * a.x * a.y;
        let p4_re = p2_re * p2_re - p2_im * p2_im;
        let p4_im = 2.0 * p2_re * p2_im;
        let p8_re = p4_re * p4_re - p4_im * p4_im;
        let p8_im = 2.0 * p4_re * p4_im;

        let rho6 = rho2 * rho2 * rho2;
        let scale = select(z8_im_over_rho * inverseSqrt(rho2) / rho6, 0.0, rho2 == 0.0);

        a = vec3f(scale * p8_re, scale * p8_im, z8_re) + ver;
        if (b > 6.0) { break; }
    }
    return 4.0 - dot(a, a);
}"#;

fn make_dynamic_canvas(wgsl: &str) -> String {
    wgsl.replace("const CANVAS_SIZE = vec2f(1024, 1024);", "")
        .replace("pos / CANVAS_SIZE", "pos / vec2f(ui._p1, ui._p2)")
}

fn build_fast_trig_wgsl() -> String {
    let base = make_dynamic_canvas(BASE_WGSL);
    base.replace(
        "fn kernel(ver: vec3f) -> f32 {",
        &format!("{FAST_TRIG_HELPERS}\nfn kernel(ver: vec3f) -> f32 {{"),
    )
    .replace("atan2(a.y, a.x)", "fast_atan2(a.y, a.x)")
    .replace("acos(a.z / b)", "fast_acos(a.z / b)")
}

fn build_algebraic_wgsl() -> String {
    let base = make_dynamic_canvas(BASE_WGSL);
    let i0 = base
        .find("fn kernel(ver: vec3f) -> f32 {")
        .expect("kernel fn not found in vsbm.wgsl");
    let i1 = base
        .find("@fragment")
        .expect("@fragment not found in vsbm.wgsl");
    format!("{}{ALGEBRAIC_KERNEL}\n\n{}", &base[..i0], &base[i1..])
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum Mode {
    Orig,
    FastTrigUnchecked,
    Algebraic,
    AlgebraicUnchecked,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Mode::Orig => "1: orig (checked)",
            Mode::FastTrigUnchecked => "2: fast-trig (unchecked)",
            Mode::Algebraic => "3: algebraic (checked)",
            Mode::AlgebraicUnchecked => "4: algebraic (unchecked)",
        }
    }

    fn index(self) -> usize {
        match self {
            Mode::Orig => 0,
            Mode::FastTrigUnchecked => 1,
            Mode::Algebraic => 2,
            Mode::AlgebraicUnchecked => 3,
        }
    }
}

#[derive(Parser, Debug)]
#[command(about = "Optimized VSBM Mandelbulb Benchmark (wgpu)")]
struct Args {
    /// Initial shader mode (keys 1-4 switch live in the window)
    #[arg(short, long, value_enum, default_value_t = Mode::AlgebraicUnchecked)]
    mode: Mode,

    /// Target physical pixel side length
    #[arg(short, long, default_value_t = 1024)]
    size: u32,

    /// Present mode: auto (Immediate -> Mailbox -> Fifo), immediate, mailbox, fifo
    #[arg(long, default_value = "auto")]
    present_mode: String,

    /// Drive rendering in about_to_wait instead of RedrawRequested (avoids Wayland wl_surface.frame quantization)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    no_frame_callback: bool,

    /// Swapchain desired_maximum_frame_latency
    #[arg(long, default_value_t = 4)]
    frame_latency: u32,

    /// Optional frame limit before exiting
    #[arg(long)]
    max_frames: Option<u64>,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Immediates {
    origin: [f32; 3],
    canvas_w: f32,
    right: [f32; 3],
    canvas_h: f32,
    up: [f32; 3],
    padding3: f32,
    forward: [f32; 3],
    padding4: f32,
    screen_size: [f32; 2],
    len: f32,
    padding5: f32,
}

struct State {
    surface: Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    size: (u32, u32),
    pipelines: [RenderPipeline; 4],
    mode: Mode,
    elapsed: f32,
    texture_format: TextureFormat,
    present_mode: PresentMode,
    alpha_mode: CompositeAlphaMode,
    frame_latency: u32,
    immediates: Immediates,
}

impl State {
    async fn new(
        instance: Instance,
        surface: Surface<'static>,
        size: (u32, u32),
        initial_mode: Mode,
        present_mode_pref: &str,
        frame_latency: u32,
    ) -> Self {
        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .expect("No suitable GPU adapter found");

        let info = adapter.get_info();
        println!(
            "Adapter: {} ({}, {:?})",
            info.name, info.driver_info, info.backend
        );

        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                label: None,
                required_features: Features::IMMEDIATES,
                required_limits: Limits {
                    max_immediate_size: 80,
                    ..Default::default()
                },
                experimental_features: Default::default(),
                memory_hints: Default::default(),
                trace: Default::default(),
            })
            .await
            .expect("Failed to create wgpu device");

        let caps = surface.get_capabilities(&adapter);
        let mut texture_format = TextureFormat::Bgra8Unorm;
        if !caps.formats.contains(&texture_format) {
            texture_format = caps.formats[0].remove_srgb_suffix();
        }

        let pick = |m: PresentMode| caps.present_modes.contains(&m).then_some(m);
        let present_mode = match present_mode_pref {
            "immediate" => pick(PresentMode::Immediate).unwrap_or(PresentMode::Fifo),
            "mailbox" => pick(PresentMode::Mailbox).unwrap_or(PresentMode::Fifo),
            "fifo" => PresentMode::Fifo,
            _ => pick(PresentMode::Immediate)
                .or_else(|| pick(PresentMode::Mailbox))
                .unwrap_or(PresentMode::Fifo),
        };
        let alpha_mode = if caps.alpha_modes.contains(&CompositeAlphaMode::Opaque) {
            CompositeAlphaMode::Opaque
        } else {
            CompositeAlphaMode::Auto
        };
        println!(
            "Surface format: {:?} | PresentMode: {:?} (available: {:?}) | Alpha: {:?} (available: {:?})",
            texture_format, present_mode, caps.present_modes, alpha_mode, caps.alpha_modes
        );

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("VSBM Pipeline Layout"),
            bind_group_layouts: &[],
            immediate_size: 80,
        });

        let build_pipeline = |wgsl: String, unchecked: bool, label: &str| {
            let shader = if unchecked {
                unsafe {
                    device.create_shader_module_trusted(
                        ShaderModuleDescriptor {
                            label: Some(label),
                            source: ShaderSource::Wgsl(wgsl.into()),
                        },
                        ShaderRuntimeChecks::unchecked(),
                    )
                }
            } else {
                device.create_shader_module(ShaderModuleDescriptor {
                    label: Some(label),
                    source: ShaderSource::Wgsl(wgsl.into()),
                })
            };
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(ColorTargetState {
                        format: texture_format,
                        blend: None,
                        write_mask: Default::default(),
                    })],
                }),
                primitive: PrimitiveState::default(),
                depth_stencil: None,
                multisample: MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let wgsl_orig = make_dynamic_canvas(BASE_WGSL);
        let wgsl_fast_trig = build_fast_trig_wgsl();
        let wgsl_algebraic = build_algebraic_wgsl();

        let pipelines = [
            build_pipeline(wgsl_orig, false, "orig-checked"),
            build_pipeline(wgsl_fast_trig, true, "fast-trig-unchecked"),
            build_pipeline(wgsl_algebraic.clone(), false, "algebraic-checked"),
            build_pipeline(wgsl_algebraic, true, "algebraic-unchecked"),
        ];

        println!(
            "Mode: {} (press keys 1-4 to switch live, Q/Esc to quit)",
            initial_mode.label()
        );

        let state = Self {
            surface,
            device,
            queue,
            size,
            pipelines,
            mode: initial_mode,
            elapsed: 0.0,
            texture_format,
            present_mode,
            alpha_mode,
            frame_latency,
            immediates: Zeroable::zeroed(),
        };
        state.configure_surface();
        state
    }

    fn configure_surface(&self) {
        let config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format: self.texture_format,
            view_formats: vec![self.texture_format],
            alpha_mode: self.alpha_mode,
            width: self.size.0,
            height: self.size.1,
            desired_maximum_frame_latency: self.frame_latency,
            present_mode: self.present_mode,
        };
        self.surface.configure(&self.device, &config);
    }

    fn resize(&mut self, new_size: (u32, u32)) {
        if new_size.0 > 0 && new_size.1 > 0 && new_size != self.size {
            self.size = new_size;
            self.configure_surface();
        }
    }

    fn update(&mut self) {
        self.elapsed += 0.012;
        let ang1 = 2.8 + self.elapsed * 0.5;
        let ang2: f32 = 0.4;
        let len = 1.6;
        let w = self.size.0 as f32;
        let h = self.size.1 as f32;
        let aspect = w / h;

        self.immediates = Immediates {
            origin: [
                len * ang1.cos() * ang2.cos(),
                len * ang2.sin(),
                len * ang1.sin() * ang2.cos(),
            ],
            canvas_w: w,
            right: [ang1.sin(), 0.0, -ang1.cos()],
            canvas_h: h,
            up: [
                -ang2.sin() * ang1.cos(),
                ang2.cos(),
                -ang2.sin() * ang1.sin(),
            ],
            padding3: 0.0,
            forward: [
                -ang1.cos() * ang2.cos(),
                -ang2.sin(),
                -ang1.sin() * ang2.cos(),
            ],
            padding4: 0.0,
            screen_size: [aspect, 1.0],
            len,
            padding5: 0.0,
        };
    }

    fn frame(&mut self, before_submit: impl FnOnce()) -> bool {
        self.update();

        let surface_texture = match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(x) | CurrentSurfaceTexture::Suboptimal(x) => x,
            _ => return false,
        };

        let view = surface_texture.texture.create_view(&TextureViewDescriptor {
            format: Some(self.texture_format),
            ..Default::default()
        });

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Render Encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::DontCare(LoadOpDontCare::default()),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipelines[self.mode.index()]);
            pass.set_immediates(0, bytes_of(&self.immediates));
            pass.draw(0..6, 0..1);
        }

        let cmd = encoder.finish();
        before_submit();
        self.queue.submit([cmd]);
        surface_texture.present();
        true
    }
}

struct App {
    args: Args,
    state: Option<State>,
    window: Option<Arc<Window>>,
    fps: FpsStat,
    total_frames: u64,
}

impl App {
    fn render_one_frame(&mut self, event_loop: &ActiveEventLoop, pre_present: bool) {
        let (Some(state), Some(w)) = (self.state.as_mut(), self.window.as_ref()) else {
            return;
        };
        let ok = if pre_present {
            state.frame(|| w.pre_present_notify())
        } else {
            state.frame(|| {})
        };
        if !ok {
            state.configure_surface();
        }

        self.total_frames += 1;
        if let Some(max) = self.args.max_frames
            && self.total_frames >= max
        {
            event_loop.exit();
            return;
        }

        let (d, fps) = self.fps.hint_and_get();
        if d.as_secs_f64() >= 1.0 {
            println!(
                "[{}] FPS: {:.2} ({:.2} ms)",
                state.mode.label(),
                fps,
                1000.0 / fps
            );
            w.set_title(&format!("VSBM | {} | {:.1} FPS", state.mode.label(), fps));
            self.fps = FpsStat::new();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let target_px = self.args.size;
        let guess_scale = event_loop
            .primary_monitor()
            .or_else(|| event_loop.available_monitors().next())
            .map(|m| m.scale_factor())
            .unwrap_or(1.0);
        let init_logical = LogicalSize::new(
            (target_px as f64 / guess_scale).round(),
            (target_px as f64 / guess_scale).round(),
        );
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title(format!("VSBM | {}", self.args.mode.label()))
                        .with_resizable(false)
                        .with_inner_size(init_logical),
                )
                .unwrap(),
        );
        let init_scale = window.scale_factor();
        let exact_logical = LogicalSize::new(
            (target_px as f64 / init_scale).round(),
            (target_px as f64 / init_scale).round(),
        );
        window.set_min_inner_size(Some(exact_logical));
        window.set_max_inner_size(Some(exact_logical));
        let _ = window.request_inner_size(exact_logical);
        let phys = window.inner_size();
        let init_size = (phys.width.max(1), phys.height.max(1));
        println!(
            "Initial window size: {}x{} physical px (scale_factor={:.4}, logical={}x{}, target={}x{})",
            init_size.0,
            init_size.1,
            init_scale,
            exact_logical.width,
            exact_logical.height,
            target_px,
            target_px
        );

        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::from_env().unwrap_or(Backends::VULKAN),
            flags: InstanceFlags::from_env_or_default(),
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        });

        let surface = instance.create_surface(Arc::clone(&window)).unwrap();
        let state = pollster::block_on(State::new(
            instance,
            surface,
            init_size,
            self.args.mode,
            &self.args.present_mode,
            self.args.frame_latency,
        ));
        self.state = Some(state);
        self.fps = FpsStat::new();

        if !self.args.no_frame_callback {
            window.request_redraw();
        }
        self.window = Some(window);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.args.no_frame_callback {
            self.render_one_frame(event_loop, false);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::ScaleFactorChanged {
                scale_factor,
                mut inner_size_writer,
            } => {
                let target_px = self.args.size;
                let exact_logical = LogicalSize::new(
                    (target_px as f64 / scale_factor).round(),
                    (target_px as f64 / scale_factor).round(),
                );
                if let Some(w) = &self.window {
                    w.set_min_inner_size(Some(exact_logical));
                    w.set_max_inner_size(Some(exact_logical));
                }
                let _ = inner_size_writer
                    .request_inner_size(PhysicalSize::new(target_px, target_px));
                println!(
                    "ScaleFactorChanged -> {:.4}, setting logical {}x{} => {}x{} physical px",
                    scale_factor, exact_logical.width, exact_logical.height, target_px, target_px
                );
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    println!(
                        "Resized -> {}x{} physical px",
                        new_size.width, new_size.height
                    );
                    state.resize((new_size.width, new_size.height));
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                let new_mode = match code {
                    KeyCode::Digit1 => Some(Mode::Orig),
                    KeyCode::Digit2 => Some(Mode::FastTrigUnchecked),
                    KeyCode::Digit3 => Some(Mode::Algebraic),
                    KeyCode::Digit4 => Some(Mode::AlgebraicUnchecked),
                    KeyCode::Escape | KeyCode::KeyQ => {
                        event_loop.exit();
                        None
                    }
                    _ => None,
                };
                if let Some(m) = new_mode {
                    state.mode = m;
                    self.fps = FpsStat::new();
                    println!("Switched mode -> {}", m.label());
                    if let Some(w) = &self.window {
                        w.set_title(&format!("VSBM | {}", m.label()));
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if self.args.no_frame_callback {
                    return;
                }
                self.render_one_frame(event_loop, true);
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    let args = Args::parse();
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App {
        args,
        state: None,
        window: None,
        fps: FpsStat::new(),
        total_frames: 0,
    };
    event_loop.run_app(&mut app).unwrap();
}
