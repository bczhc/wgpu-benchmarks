# GPU SHA-256 Miner (`sha256-miner` & `sha256-miner-opt`)

GPU SHA-256 proof-of-work simulator benchmarking three generations of shaders on `wgpu` 29 + Vulkan:

- **Original naive WGSL baseline**: [src/bin/sha256-miner.rs](../src/bin/sha256-miner.rs) + [src/sha256_miner/shaders/sha256-miner-d32.wgsl](../src/sha256_miner/shaders/sha256-miner-d32.wgsl)
- **Optimized WGSL + Slang benchmark**: [src/bin/sha256-miner-opt.rs](../src/bin/sha256-miner-opt.rs)
- **Slang midstate shader & build script**: [src/sha256_miner/shaders/sha256_miner.slang](../src/sha256_miner/shaders/sha256_miner.slang), [src/sha256_miner/shaders/compile-slang.sh](../src/sha256_miner/shaders/compile-slang.sh)

---

## Optimization Evolution

1. **Original `sha256-miner` (`0.256 GH/s`)**:
   - Ported directly from a C-style `SHA256_CTX` with local arrays `data[64]`, `m[64]`, `this_input[32]`, `buf[32]`, and runtime-indexed `k[64]`.
   - Under Naga + Vulkan, dynamic local-array indexing causes severe GPU local-memory spilling (~10× throughput loss).
2. **WGSL `sha256-miner-opt --shader wgsl` (`2.49–2.83 GH/s`, ~10× faster)**:
   - Eliminates all local arrays: keeps the 32-byte input in 8 scalar `u32` registers, uses a 16-word rolling register schedule (`w0..w15`) with 64 unrolled rounds and inlined `K` constants.
   - Checks target leading-zero difficulty directly on big-endian digest words without unpacking bytes.
3. **Slang SPIR-V `sha256-miner-opt --shader slang` (`2.97–3.33 GH/s`, ~13× faster than naive, +17.5%–19.5% over tuned WGSL)**:
   - **Midstate sweeping**: keeps the first 28 bytes (`w0..w6`) fixed per dispatch and sweeps the final 32-bit big-endian word `w7` (up to $2^{32}$ nonces per prefix, carrying into the 28-byte prefix on rollover).
   - **8 rounds eliminated**: Rounds `0..6` are precomputed on CPU into `(a7..g7, r7_c1, r7_c2)`, collapsing Round `7` into 3 additions.
   - **Constant padding & message schedule hoisting**: fixed 32-byte SHA-256 padding (`0x80000000`, `0..0`, `256`) is folded into `K[8..15]`; `W16..W21` (and `K+W`), partial sums for `W22..W24` / `W31`, and `sig0(W17..W21) + W16..W20` for `W32..W36` (eliminating 5 more `sig0` evaluations) are all precomputed on CPU and read directly from GPU constant cache.
   - **Zero `bswap32` and zero 256-bit carry in the hot loop**; only `OpCapability Shader` required (61 KB SPIR-V).
   - **Single `.spv` for any `--difficulty 0..=256`**: hot loop checks word 0 with a single mask (`((H0 + a) & mask0) == 0`); words `1..7` are checked only inside the rare branch when `difficulty > 32`. Every hit is verified on CPU with `sha2::Sha256`.

---

## Performance Benchmarks (RTX 3060 Laptop, Vulkan 620.85.02)

Sustained 5-second throughput benchmarks (`dispatch_x=2048`, `workgroup_size=256`, 524,288 threads):

| Implementation | `iter=64` | `iter=1024` | `iter=2048` | Speedup vs Naive (`0.256 GH/s`) |
|---|---:|---:|---:|---:|
| Naive `sha256-miner` (WGSL) | 0.256 GH/s | — | — | 1.00× |
| `sha256-miner-opt` WGSL (checked) | 2.477 GH/s | — | — | 9.68× |
| `sha256-miner-opt` WGSL (`--unchecked`) | 2.488 GH/s | 2.773 GH/s | 2.833 GH/s | 9.72× – 11.07× |
| **`sha256-miner-opt` Slang SPIR-V** | **2.973 GH/s (+19.5%)** | **3.258 GH/s (+17.5%)** | **3.329 GH/s (+17.5%)** | **11.61× – 13.00×** |

---

## CLI Usage

```bash
# Mine a real 32-bit leading-zero SHA-256 hash using Slang (default)
cargo run --release --bin sha256-miner-opt -- --shader slang -d 32 --start 00

# Mine difficulty 33 (tests multi-word >32-bit mask path)
cargo run --release --bin sha256-miner-opt -- --shader slang -d 33 --start 00 -q

# Fixed-duration 5s throughput benchmarks (Slang vs WGSL)
cargo run --release --bin sha256-miner-opt -- --shader slang --benchmark 5 -i 2048 -q
cargo run --release --bin sha256-miner-opt -- --shader wgsl --unchecked --benchmark 5 -i 2048 -q
```
