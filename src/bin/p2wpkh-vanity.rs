use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bitcoin::Network;
use clap::{Parser, ValueEnum};

use wgpu_benchmarks::p2wpkh_vanity::crypto::{
    bech32_init_state, network_hrp, random_secret_key, reconstruct_and_verify,
    secret_key_from_hex, VerifiedMatch,
};
use wgpu_benchmarks::p2wpkh_vanity::gpu::{ShaderBackend, VanityGpuEngine, list_gpus, WORKGROUP_SIZE};
use wgpu_benchmarks::p2wpkh_vanity::pattern::{CompiledPattern, GpuPatternSpec, MAX_GPU_PATTERNS, MatchMode};

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliShaderBackend {
    Wgsl,
    Slang,
    WgslU32,
}

impl From<CliShaderBackend> for ShaderBackend {
    fn from(b: CliShaderBackend) -> Self {
        match b {
            CliShaderBackend::Wgsl => ShaderBackend::Wgsl,
            CliShaderBackend::Slang => ShaderBackend::Slang,
            CliShaderBackend::WgslU32 => ShaderBackend::WgslU32,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliNetwork {
    Mainnet,
    Testnet,
    Signet,
    Regtest,
}

impl From<CliNetwork> for Network {
    fn from(n: CliNetwork) -> Self {
        match n {
            CliNetwork::Mainnet => Network::Bitcoin,
            CliNetwork::Testnet => Network::Testnet,
            CliNetwork::Signet => Network::Signet,
            CliNetwork::Regtest => Network::Regtest,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "p2wpkh-vanity",
    version,
    about = "GPU-accelerated Bitcoin P2WPKH (bc1q...) vanity address generator using wgpu",
    long_about = "Generates Bitcoin SegWit v0 (P2WPKH, bc1q...) vanity addresses on the GPU via wgpu compute shaders.\n\
                  Default mode is substring matching anywhere in the full 42-character Bech32 address\n\
                  (e.g. matching '0000000' in bc1q9m040000000txdgzc6v77wxnl7vm4gelyg94hn).\n\
                  Supports '?' wildcards, multiple patterns, prefix/suffix modes, and full CPU verification."
)]
struct Cli {
    /// One or more Bech32 patterns to search for (e.g. 0000000, deadbeef, bc1q0000, 000?000)
    #[arg(required_unless_present_any = ["list_gpus", "benchmark"])]
    patterns: Vec<String>,

    /// Match pattern only at the start (right after bc1q, or from index 0 if pattern starts with bc1)
    #[arg(long, conflicts_with = "suffix")]
    prefix: bool,

    /// Match pattern only at the end (checksum suffix) of the address
    #[arg(long, conflicts_with = "prefix")]
    suffix: bool,

    /// Number of matching addresses to find (0 = run forever until Ctrl-C)
    #[arg(short = 'n', long, default_value_t = 1)]
    count: usize,

    /// Bitcoin network (mainnet=bc1q, testnet/signet=tb1q, regtest=bcrt1q)
    #[arg(long, value_enum, default_value_t = CliNetwork::Mainnet)]
    network: CliNetwork,

    /// List available wgpu GPU adapters and exit
    #[arg(long)]
    list_gpus: bool,

    /// Select a specific GPU adapter index (see --list-gpus)
    #[arg(long)]
    gpu: Option<usize>,

    /// Select shader backend: wgsl (naga), slang (SPIR-V passthrough), or wgsl-u32
    #[arg(long, value_enum, default_value_t = CliShaderBackend::Wgsl)]
    shader: CliShaderBackend,

    /// Number of GPU compute workgroups (each workgroup has 128 threads)
    #[arg(short = 'w', long, default_value_t = 512)]
    workgroups: u32,

    /// Batch-inversion steps per GPU dispatch (258 keys per thread per step)
    #[arg(short = 's', long, default_value_t = 4)]
    steps: u32,

    /// Run a GPU throughput benchmark for the given number of seconds and exit
    #[arg(long)]
    benchmark: Option<u64>,

    /// Optional deterministic 32-byte hex starting private key (for testing/reproducibility only!)
    #[arg(long)]
    seed: Option<String>,

    /// Append verified matches to a text file
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,
}

fn format_rate(keys_per_sec: f64) -> String {
    if keys_per_sec >= 1e9 {
        format!("{:.2} GH/s", keys_per_sec / 1e9)
    } else if keys_per_sec >= 1e6 {
        format!("{:.2} MH/s", keys_per_sec / 1e6)
    } else if keys_per_sec >= 1e3 {
        format!("{:.2} kH/s", keys_per_sec / 1e3)
    } else {
        format!("{:.0} H/s", keys_per_sec)
    }
}

fn format_count(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2}B", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.2}K", n as f64 / 1e3)
    } else {
        format!("{n}")
    }
}

fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "?".to_string();
    }
    if secs < 1.0 {
        format!("{:.0}ms", secs * 1000.0)
    } else if secs < 60.0 {
        format!("{:.1}s", secs)
    } else if secs < 3600.0 {
        let m = (secs / 60.0).floor() as u64;
        let s = secs - (m as f64 * 60.0);
        format!("{m}m {s:.0}s")
    } else if secs < 86400.0 {
        let h = (secs / 3600.0).floor() as u64;
        let m = ((secs - h as f64 * 3600.0) / 60.0).floor() as u64;
        format!("{h}h {m}m")
    } else {
        format!("{:.1}d", secs / 86400.0)
    }
}

fn highlight_match(addr: &str, pat: &CompiledPattern) -> String {
    let addr_chars: Vec<char> = addr.chars().collect();
    let pat_chars: Vec<char> = pat.normalized.chars().collect();
    for &start in &pat.valid_starts {
        if start + pat_chars.len() <= addr_chars.len()
            && pat_chars
                .iter()
                .enumerate()
                .all(|(k, &pc)| pc == '?' || addr_chars[start + k] == pc)
        {
            let before: String = addr_chars[..start].iter().collect();
            let mid: String = addr_chars[start..start + pat_chars.len()].iter().collect();
            let after: String = addr_chars[start + pat_chars.len()..].iter().collect();
            return format!("{before}[{mid}]{after}");
        }
    }
    addr.to_string()
}

fn write_match_file(path: &PathBuf, m: &VerifiedMatch, pat: &str) -> Result<(), String> {
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    writeln!(f, "pattern: {pat}")
        .and_then(|_| writeln!(f, "address: {}", m.address))
        .and_then(|_| writeln!(f, "wif:     {}", m.wif))
        .and_then(|_| writeln!(f, "privhex: {}", m.privkey_hex))
        .and_then(|_| writeln!(f, "pubkey:  {}", m.pubkey_hex))
        .and_then(|_| writeln!(f, "---"))
        .map_err(|e| format!("Failed writing {}: {e}", path.display()))
}

fn main() {
    let cli = Cli::parse();

    if cli.list_gpus {
        let gpus = list_gpus();
        if gpus.is_empty() {
            println!("No wgpu GPU adapters found.");
        } else {
            println!("Available wgpu GPU adapters:");
            for g in gpus {
                println!(
                    "  [{}] {} | {:?} | {} | int64={} | passthrough={} | {}",
                    g.index, g.name, g.device_type, g.backend, g.supports_int64, g.supports_passthrough, g.driver
                );
            }
        }
        return;
    }

    let network: Network = cli.network.into();
    let hrp = network_hrp(network);
    let bech32_init = bech32_init_state(hrp);
    let mode = if cli.prefix {
        MatchMode::Prefix
    } else if cli.suffix {
        MatchMode::Suffix
    } else {
        MatchMode::Substring
    };

    let raw_patterns = if cli.benchmark.is_some() && cli.patterns.is_empty() {
        // Hard 12-char pattern that won't flood hits during benchmark
        vec!["000000000000".to_string()]
    } else {
        cli.patterns.clone()
    };

    let mut compiled_patterns = Vec::new();
    let mut gpu_specs: Vec<GpuPatternSpec> = Vec::new();
    for (idx, raw) in raw_patterns.iter().enumerate() {
        match CompiledPattern::compile(raw, mode, hrp, idx as u32) {
            Ok(cp) => {
                gpu_specs.extend_from_slice(&cp.gpu_specs);
                compiled_patterns.push(cp);
            }
            Err(e) => {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
    }

    if gpu_specs.len() > MAX_GPU_PATTERNS {
        eprintln!(
            "Error: Too many compiled GPU pattern specs ({} > max {MAX_GPU_PATTERNS}). Use fewer patterns.",
            gpu_specs.len()
        );
        std::process::exit(1);
    }

    let combined_prob: f64 = compiled_patterns
        .iter()
        .map(|p| 1.0 / p.expected_keys)
        .sum();
    let combined_expected_keys = if combined_prob >= 1.0 {
        1.0
    } else {
        1.0 / combined_prob
    };

    let base_key = match &cli.seed {
        Some(hex_str) => match secret_key_from_hex(hex_str) {
            Ok(sk) => {
                eprintln!("WARNING: Using deterministic --seed! Do NOT use generated keys for real funds.");
                sk
            }
            Err(e) => {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        },
        None => random_secret_key(),
    };

    let init_t0 = Instant::now();
    let mut engine = match VanityGpuEngine::new_with_backend(
        cli.gpu,
        cli.workgroups,
        &base_key,
        bech32_init,
        &gpu_specs,
        cli.shader.into(),
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("GPU initialization error: {e}");
            std::process::exit(1);
        }
    };
    let init_ms = init_t0.elapsed().as_secs_f64() * 1000.0;

    let shader_label = match engine.shader_backend {
        ShaderBackend::Slang => "slang-spv",
        ShaderBackend::Wgsl if engine.using_int64 => "wgsl-u64",
        ShaderBackend::Wgsl | ShaderBackend::WgslU32 => "wgsl-u32",
    };

    println!(
        "GPU: [{}] {} ({:?}, {}, {}) | initialized in {:.1}ms",
        engine.adapter_info.index,
        engine.adapter_info.name,
        engine.adapter_info.device_type,
        engine.adapter_info.backend,
        shader_label,
        init_ms
    );
    println!(
        "Config: {} workgroups x {} threads = {} GPU threads | steps/dispatch={} ({} keys/dispatch)",
        cli.workgroups,
        WORKGROUP_SIZE,
        engine.num_threads,
        cli.steps,
        format_count(engine.keys_per_step() * cli.steps as u64)
    );

    if let Some(bench_secs) = cli.benchmark {
        println!("Benchmarking for {bench_secs}s...");
        // Warmup 1 dispatch so shader/clock boost settles
        if let Err(e) = engine.dispatch_steps(cli.steps) {
            eprintln!("Warmup dispatch failed: {e}");
            std::process::exit(1);
        }
        let start = Instant::now();
        let target_dur = Duration::from_secs(bench_secs.max(1));
        let mut total_keys = 0u64;
        let mut dispatches = 0u64;
        while start.elapsed() < target_dur {
            if let Err(e) = engine.dispatch_steps(cli.steps) {
                eprintln!("Dispatch error: {e}");
                std::process::exit(1);
            }
            total_keys += engine.keys_per_step() * cli.steps as u64;
            dispatches += 1;
        }
        let elapsed = start.elapsed().as_secs_f64();
        let rate = total_keys as f64 / elapsed;
        println!(
            "Benchmark result: {} keys in {:.2}s ({} dispatches) => {}",
            format_count(total_keys),
            elapsed,
            dispatches,
            format_rate(rate)
        );
        return;
    }

    println!(
        "Network: {:?} ({}1q...) | Mode: {:?} | Target count: {}",
        network,
        hrp,
        mode,
        if cli.count == 0 {
            "unlimited".to_string()
        } else {
            cli.count.to_string()
        }
    );
    for (i, p) in compiled_patterns.iter().enumerate() {
        println!(
            "  Pattern #{}: '{}' (valid positions: {}, avg difficulty: ~{} keys)",
            i + 1,
            p.normalized,
            p.valid_starts.len(),
            format_count(p.expected_keys as u64)
        );
    }

    let running = Arc::new(AtomicBool::new(true));
    {
        let r = Arc::clone(&running);
        let _ = ctrlc::set_handler(move || {
            r.store(false, Ordering::SeqCst);
        });
    }

    let start = Instant::now();
    let mut last_status = Instant::now();
    let mut total_keys: u64 = 0;
    let mut found: usize = 0;
    let mut seen_addresses: HashSet<String> = HashSet::new();

    while running.load(Ordering::SeqCst) {
        let (hits, _raw_count) = match engine.dispatch_steps(cli.steps) {
            Ok(res) => res,
            Err(e) => {
                eprintln!("\nGPU dispatch error: {e}");
                std::process::exit(1);
            }
        };
        total_keys += engine.keys_per_step() * cli.steps as u64;

        for hit in hits {
            let pat_idx = hit.pattern_idx as usize;
            if pat_idx >= compiled_patterns.len() {
                continue;
            }
            match reconstruct_and_verify(
                &base_key,
                network,
                hit.tid,
                hit.batch_step(),
                hit.j_offset,
                hit.parity as u8,
                pat_idx,
            ) {
                Ok(verified) => {
                    let cp = &compiled_patterns[pat_idx];
                    if !cp.matches_address(&verified.address) {
                        // Expected only for >12 char patterns where GPU ran a 12-char pre-filter
                        continue;
                    }
                    if !seen_addresses.insert(verified.address.clone()) {
                        // Same address matched at multiple overlapping positions (e.g. "00000000" for "0000000")
                        continue;
                    }
                    found += 1;
                    let elapsed = start.elapsed().as_secs_f64();
                    let rate = total_keys as f64 / elapsed.max(1e-6);
                    eprintln!();
                    println!("============================================================");
                    println!(
                        "MATCH #{found} (pattern '{}' | {:.2}s | {} checked | {})",
                        cp.normalized,
                        elapsed,
                        format_count(total_keys),
                        format_rate(rate)
                    );
                    println!("  Address:   {}", verified.address);
                    println!("  Highlight: {}", highlight_match(&verified.address, cp));
                    println!("  WIF:       {}", verified.wif);
                    println!("  PrivHex:   {}", verified.privkey_hex);
                    println!("  PubKey:    {}", verified.pubkey_hex);
                    println!("============================================================");

                    if let Some(out_path) = &cli.output {
                        if let Err(e) = write_match_file(out_path, &verified, &cp.normalized) {
                            eprintln!("Warning: {e}");
                        }
                    }

                    if cli.count > 0 && found >= cli.count {
                        running.store(false, Ordering::SeqCst);
                        break;
                    }
                }
                Err(e) => {
                    eprintln!("\nWarning: GPU hit verification failed: {e}");
                }
            }
        }

        if running.load(Ordering::SeqCst) && last_status.elapsed() >= Duration::from_millis(400) {
            let elapsed = start.elapsed().as_secs_f64();
            let rate = total_keys as f64 / elapsed.max(1e-6);
            let eta = combined_expected_keys / rate.max(1.0);
            let prob_50 = 1.0 - (-(total_keys as f64) / combined_expected_keys).exp();
            eprint!(
                "\r[{}] {} checked | {} | P={:.1}% | avg/match ~{} | found: {}   ",
                format_duration(elapsed),
                format_count(total_keys),
                format_rate(rate),
                prob_50 * 100.0,
                format_duration(eta),
                found
            );
            let _ = std::io::stderr().flush();
            last_status = Instant::now();
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    let rate = total_keys as f64 / elapsed.max(1e-6);
    eprintln!(
        "\nDone: found {found} match(es) in {:.2}s ({} keys, avg {}).",
        elapsed,
        format_count(total_keys),
        format_rate(rate)
    );
}
