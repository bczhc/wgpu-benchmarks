# wgpu-benchmarks

A collection of GPU graphics and GPGPU compute benchmarks written in Rust on top of [`wgpu`](https://github.com/gfx-rs/wgpu) 29, comparing **WGSL (via Naga)** and **Slang → Vulkan SPIR-V passthrough** (`Features::PASSTHROUGH_SHADERS`), alongside CPU baselines.

## Workloads

| Binary | Category | Shader Backends | Highlights | Detailed Docs |
|---|---|---|---|---|
| `vsbm` / `vsbm-opt` | Graphics (Fragment Raymarcher) | WGSL (checked / unchecked), **Slang SPIR-V** | Mandelbulb 3D raymarcher (`cznull.github.io/vsbm` port); algebraic & division-free power-8 kernels; live key switching (`1–8`) + `--headless` deterministic benchmark & pixel verification | [docs/vsbm.md](docs/vsbm.md) |
| `p2wpkh-vanity` | Compute (Elliptic Curve + Hashing) | WGSL (`u32` / `u64`), **Slang SPIR-V** | Bitcoin SegWit v0 (`bc1q...`) vanity address generator with full-address substring matching, `?` wildcards, multi-pattern, Montgomery batch inversion (`BATCH_M=64`), SoA scratch, CPU `bitcoin` crate verification | [docs/p2wpkh-vanity.md](docs/p2wpkh-vanity.md) |
| `kaprekar-gpu` | Compute (64/128-bit Number Theory) | WGSL (`u64` / `u128`), **Slang SPIR-V** (`OpIAddCarry`) | Exact Kaprekar number finder up to `u128::MAX` (`x <= u64::MAX`); mod-9 filter + Granlund-Montgomery exact divisibility + multiplication-free quadratic finite-difference recurrence + inline SPIR-V `OpIAddCarry` | [docs/kaprekar.md](docs/kaprekar.md) |
| `sha256-miner` / `sha256-miner-opt` | Compute (SHA-256) | WGSL (naive / opt), **Slang SPIR-V** | GPU SHA-256 PoW simulator; Slang midstate skips Rounds 0..6, collapses Round 7 to 3 adds, and precomputes `W16..W36` partial sums (**3.33 GH/s**, **13×** over naive) | [docs/sha256-miner.md](docs/sha256-miner.md) |

Also see **[docs/slang-and-wgpu-pitfalls.md](docs/slang-and-wgpu-pitfalls.md)** for engineering notes on `wgpu`/Naga compute performance pitfalls (`gfx-rs/wgpu` Discussion #9020) and Slang → SPIR-V passthrough compilation guidelines.

---

## Summary Benchmark Results

All numbers measured on:
- **GPU**: NVIDIA GeForce RTX 3060 Laptop GPU (Vulkan 1.4, driver `620.85.02`, `SHADER_INT64=true`, `PASSTHROUGH_SHADERS=true`)
- **CPU**: Intel Core i7-11800H (8C / 16T)
- **Toolchain**: Rust (`wgpu = "29"`), `slangc v2026.18.2`, `spirv-opt` / `spirv-val`

### 1. VSBM (1024×1024 headless, 200 identical frames)

| Mode | FPS | ms/frame | Speedup vs Orig WGSL |
|---|---:|---:|---:|
| `orig (wgsl checked)` | 30.30 | 33.01 ms | 1.00× |
| `slang-orig (spirv)` | 35.52 | 28.15 ms | 1.17× (+17.2% vs WGSL orig) |
| `algebraic (wgsl checked)` | 49.07 | 20.38 ms | 1.62× |
| `algebraic (wgsl unchecked)` | 64.99 | 15.39 ms | 2.14× |
| `slang-algebraic (spirv)` | 70.15 | 14.26 ms | 2.32× (+7.9% vs WGSL unchecked) |
| **`slang-algebraic-opt (spirv)`** | **74.91** | **13.35 ms** | **2.47× (+15.3% vs WGSL unchecked)** |

### 2. Bitcoin P2WPKH Vanity (`bc1q...`, `w=1024, s=4`)

| Backend & Optimization Stage | Substring Mode | Prefix Mode |
|---|---:|---:|
| WGSL `u32` + `BATCH_M=32` (initial) | 211.43 MH/s | — |
| WGSL `u64` + `BATCH_M=64` + SoA scratch | 541.03 MH/s | — |
| WGSL `u64` + unrolled limbs / branchless polymod / unchecked | 737.98 MH/s | 874.73 MH/s |
| **Slang SPIR-V passthrough (`--shader slang`)** | **816.75 MH/s (+10.7%)** | **978.32 MH/s (+11.8%)** |

### 3. Kaprekar Number Finder (vs Original 16-Thread Rayon CPU)

| Search Range | Bases Scanned | Original Rayon (16T CPU) | WGSL GPU | Slang GPU | Slang vs Rayon | Slang vs WGSL |
|---|---:|---:|---:|---:|---:|---:|
| `0..=10^18` (`u64` path) | 1 B | 14,913.6 ms (0.067 G/s) | 6.03 ms (165.89 G/s) | **4.62 ms (216.67 G/s)** | **3,231×** | **+30.6%** |
| `0..=(2^32-1)^2` (full `u32`) | 4.295 B | ~64 s (est.) | 23.97 ms (179.16 G/s) | **16.91 ms (254.00 G/s)** | **~3,780×** | **+41.8%** |
| `0..=10^20` (mixed `u64`+`u128`) | 10 B | ~160 s (est.) | 104.24 ms (95.93 G/s) | **63.64 ms (157.13 G/s)** | **~2,500×** | **+63.8%** |
| `0..=10^22` (95.7% `u128`) | 100 B | ~30 min (est.) | 1,098.19 ms (91.06 G/s) | **961.22 ms (104.04 G/s)** | **~1,900×** | **+14.3%** |
| `10^15` range (100 M, 30 digits) | 100 M | 3,542.3 ms (0.028 G/s) | 3.45 ms (29.02 G/s) | **3.34 ms (29.98 G/s)** | **1,062×** | +3.3% |
| `10^15` range (10 B, 30 digits) | 10 B | ~354 s (est.) | 157.32 ms (63.57 G/s) | **134.11 ms (74.57 G/s)** | **~2,640×** | **+17.3%** |

### 4. SHA-256 Miner (`dx=2048, wg=256`, 5s sustained)

| Backend | `iter=64` | `iter=1024` | `iter=2048` | vs Naive |
|---|---:|---:|---:|---:|
| Naive `sha256-miner` (WGSL) | 0.256 GH/s | — | — | 1.00× |
| `sha256-miner-opt` WGSL (`--unchecked`) | 2.488 GH/s | 2.773 GH/s | 2.833 GH/s | 9.72× – 11.07× |
| **`sha256-miner-opt` Slang SPIR-V** | **2.973 GH/s (+19.5%)** | **3.258 GH/s (+17.5%)** | **3.329 GH/s (+17.5%)** | **11.61× – 13.00×** |

---

## Building & Testing

Pre-compiled `.spv` binaries are checked into the repository, so building and running requires only Rust (`cargo`):

```bash
# Build all binaries in release mode
cargo build --release

# Run all unit tests + GPU-vs-CPU verification suites
cargo test --release
```

### Quick Usage

```bash
# 1. VSBM: headless verification + full 8-mode benchmark
cargo run --release --bin vsbm-opt -- --headless --bench-all --verify --frames 200
#    VSBM: interactive window (press keys 1-8 to switch shader live)
cargo run --release --bin vsbm-opt -- --mode slang-algebraic-opt

# 2. Bitcoin P2WPKH vanity generator (substring search by default)
cargo run --release --bin p2wpkh-vanity -- --shader slang 0000000
cargo run --release --bin p2wpkh-vanity -- --shader slang --benchmark 10 -w 1024 -s 4

# 3. Kaprekar GPU finder
cargo run --release --bin kaprekar-gpu -- --shader slang -s 0 -e 100000000000000000000 -b

# 4. SHA-256 miner benchmark (Slang default, or --shader wgsl --unchecked)
cargo run --release --bin sha256-miner-opt -- --shader slang --benchmark 5 -i 2048 -q
cargo run --release --bin sha256-miner-opt -- --shader slang -d 32 --start 00
```

### Recompiling Slang Shaders (Optional)

Only needed if you modify `.slang` sources. Requires `slangc` (e.g. `shader-slang`) and optionally `spirv-opt` / `spirv-val` (`spirv-tools`):

```bash
./src/vsbm/shaders/compile-slang.sh
./src/p2wpkh_vanity/shaders/compile-slang.sh
./src/kaprekar/shaders/compile-slang.sh
./src/sha256_miner/shaders/compile-slang.sh
```

---

## Repository Layout

```text
src/
├── lib.rs
├── vsbm/
│   └── shaders/
│       ├── vsbm.wgsl               # Original WGSL VSBM shader
│       ├── vsbm.slang              # Slang VSBM shaders (4 fragment kernels + vertex)
│       ├── compile-slang.sh
│       └── vsbm_*.spv              # Precompiled Vulkan SPIR-V 1.5
├── p2wpkh_vanity/
│   ├── mod.rs, crypto.rs, pattern.rs, gpu.rs
│   └── shaders/
│       ├── secp256k1.wgsl          # Pure u32 WGSL fallback
│       ├── secp256k1_u64.wgsl      # SHADER_INT64 WGSL fast path
│       ├── hash_bech32.wgsl, init_points.wgsl, search.wgsl
│       ├── p2wpkh_vanity.slang     # Slang secp256k1 + SHA-256 + RIPEMD-160 + Bech32
│       ├── compile-slang.sh
│       └── init_points.spv, search.spv
├── kaprekar/
│   ├── mod.rs                      # Tables, decade-splitting batch scheduler, wgpu engine
│   └── shaders/
│       ├── kaprekar.slang          # Slang u64 & u128 (with inline OpIAddCarry)
│       ├── kaprekar_u64.wgsl, kaprekar_u128.wgsl
│       ├── compile-slang.sh
│       └── kaprekar_u64.spv, kaprekar_u128.spv
├── sha256_miner/
│   └── shaders/
│       ├── sha256-miner.wgsl
│       ├── sha256-miner-d32.wgsl
│       ├── sha256_miner.slang      # Slang midstate + W16..W36 constant-folded SHA-256
│       ├── compile-slang.sh
│       └── sha256_miner.spv
└── bin/
    ├── vsbm.rs, vsbm-opt.rs
    ├── p2wpkh-vanity.rs
    ├── kaprekar-gpu.rs
    └── sha256-miner.rs, sha256-miner-opt.rs
tests/
├── p2wpkh_vanity_verify.rs         # Exhaustive GPU-vs-CPU Bitcoin address verification
└── kaprekar_verify.rs              # Exact GPU-vs-CPU Kaprekar verification up to u128::MAX
docs/
├── slang-and-wgpu-pitfalls.md
├── vsbm.md
├── p2wpkh-vanity.md
├── kaprekar.md
└── sha256-miner.md
```
