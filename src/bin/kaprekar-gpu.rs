use clap::{Parser, ValueEnum};
use std::time::Instant;
use wgpu_benchmarks::kaprekar::{KaprekarGpuEngine, ShaderBackend, list_gpus};

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum ShaderArg {
    Slang,
    Wgsl,
}

#[derive(Parser, Debug)]
#[command(about = "GPU-accelerated Kaprekar number finder (Slang SPIR-V & WGSL via wgpu)")]
struct Args {
    #[arg(default_value = "0", short, long)]
    start: u128,

    #[arg(default_value = "340282366920938463463374607431768211455", short, long)]
    end: u128,

    /// Shader backend: slang (SPIR-V passthrough) or wgsl (naga)
    #[arg(long, value_enum, default_value_t = ShaderArg::Slang)]
    shader: ShaderArg,

    /// Enable benchmark stopwatch timer and throughput stats
    #[arg(short, long)]
    benchmark: bool,

    /// Disable stdout printing of found Kaprekar numbers
    #[arg(short, long)]
    no_print: bool,

    /// Force the 128-bit GPU kernel even when x < 2^32
    #[arg(long)]
    force_u128: bool,

    /// Number of GPU workgroups per dispatch (256 threads/workgroup)
    #[arg(short, long, default_value_t = 1024)]
    workgroups: u32,

    /// Mod-9 k-pairs (9 integers each) scanned per thread per dispatch
    #[arg(short, long, default_value_t = 512)]
    iters: u32,

    /// Select GPU adapter index (see --list-gpus)
    #[arg(long)]
    gpu: Option<usize>,

    /// List available GPU adapters and exit
    #[arg(long)]
    list_gpus: bool,
}

fn main() {
    let args = Args::parse();

    if args.list_gpus {
        for g in list_gpus() {
            println!(
                "[{}] {} | {} | {} | int64={} passthrough={}",
                g.index, g.name, g.backend, g.driver, g.supports_int64, g.supports_passthrough
            );
        }
        return;
    }

    let backend = match args.shader {
        ShaderArg::Slang => ShaderBackend::Slang,
        ShaderArg::Wgsl => ShaderBackend::Wgsl,
    };

    let init_t0 = Instant::now();
    let engine = KaprekarGpuEngine::new(args.gpu, backend, args.workgroups, args.iters)
        .unwrap_or_else(|e| {
            eprintln!("Error initializing GPU engine: {e}");
            std::process::exit(1);
        });
    let init_dt = init_t0.elapsed();

    let t0 = Instant::now();
    let mut found = 0u64;
    let stats = engine
        .search_range(args.start, args.end, args.force_u128, |hit| {
            found += 1;
            if !args.no_print {
                println!("{}: {}|{}", hit.n, hit.part1, hit.part2);
            }
        })
        .unwrap_or_else(|e| {
            eprintln!("GPU search failed: {e}");
            std::process::exit(1);
        });
    let dt = t0.elapsed();

    if args.benchmark {
        let secs = dt.as_secs_f64();
        let rate_gbases = if secs > 0.0 {
            (stats.bases_scanned as f64) / secs / 1e9
        } else {
            0.0
        };
        println!(
            "GPU: {} ({}) | Backend: {:?} | Init: {:.3}s",
            engine.adapter_info.name,
            engine.adapter_info.backend,
            engine.backend,
            init_dt.as_secs_f64()
        );
        println!(
            "Found: {} | Bases scanned: {} | Dispatches: u64={}, u128={} | Raw GPU hits: {}",
            found,
            stats.bases_scanned,
            stats.dispatches_u64,
            stats.dispatches_u128,
            stats.raw_gpu_hits
        );
        println!(
            "Runtime (search): {:?} ({:.3} G bases/s)",
            dt, rate_gbases
        );
    }
}
