# Bitcoin P2WPKH (`bc1q...`) GPU Vanity Address Generator (`p2wpkh-vanity`)

GPU-accelerated Bitcoin SegWit v0 (**P2WPKH**, Bech32 `bc1q...` / `tb1q...` / `bcrt1q...`) vanity address generator supporting **substring matching anywhere in the full 42-character Bech32 address** (e.g. finding `0000000` in `bc1q9m040000000txdgzc6v77wxnl7vm4gelyg94hn`), as well as prefix/suffix modes, `?` wildcards, and simultaneous multi-pattern search.

- **CLI**: [src/bin/p2wpkh-vanity.rs](../src/bin/p2wpkh-vanity.rs)
- **Rust core & GPU engine**: [src/p2wpkh_vanity/](../src/p2wpkh_vanity/)
- **WGSL shaders**: `secp256k1_u64.wgsl`, `secp256k1.wgsl`, `hash_bech32.wgsl`, `init_points.wgsl`, `search.wgsl`
- **Slang shader & build script**: [p2wpkh_vanity.slang](../src/p2wpkh_vanity/shaders/p2wpkh_vanity.slang), [compile-slang.sh](../src/p2wpkh_vanity/shaders/compile-slang.sh)
- **Verification suite**: [tests/p2wpkh_vanity_verify.rs](../tests/p2wpkh_vanity_verify.rs)

---

## Cryptographic & GPU Architecture

1. **Key Space Partitioning**:
   - Each GPU thread $t$ starts at $P_t = (k_0 + t \cdot 2^{64}) \cdot G$, computed on GPU in a one-time `init_points` dispatch using precomputed `2^b * G` tables.
   - Each batch step advances $P_t \leftarrow P_t + 129 G$ (`STEP_SCALAR = 2 * BATCH_M + 1 = 129`).
2. **Montgomery Batch Modular Inversion (`BATCH_M = 64`)**:
   - For each thread, 65 denominators ($dx_j = x(jG) - x(P)$ for $j = 1 \dots 64$, plus $x(129G) - x(P)$) are inverted with **one** `fe_inv` (`Fermat` chain in $\mathbb{F}_p$) using a coalesced Structure-of-Arrays (SoA) GPU scratch buffer `scratch_prods[i * num_threads + tid]`.
3. **4 Public Keys per Denominator Without Computing $y$ on GPU**:
   - $P + jG$ and $P - jG$ share the same $dx_j$ (and thus the same $dx_j^{-1}$).
   - Testing both compressed pubkey parities (`02 || x` and `03 || x`, corresponding to $k$ and $n - k$) checks **4 candidate keys per denominator** without evaluating $y$, yielding **258 keys per thread per batch step** (`2 * (2*64 + 1)`).
4. **Unrolled Hash160 + Branchless Bech32 Rolling Matcher**:
   - Fixed-length 33-byte SHA-256 and 32-byte RIPEMD-160 with all loops unrolled and zero local arrays.
   - Branchless `polymod_step` (no runtime-indexed `const` LUT).
   - 60-bit (`win_lo`, `win_hi`) rolling-window matcher across all 39 5-bit Bech32 symbols (`q` + 32 data symbols + 6 checksum symbols). When all patterns end at or before symbol 32 (e.g. `--prefix`), `need_checksum = 0` skips checksum evaluation entirely.
5. **100% CPU Verification**:
   - Every GPU hit is reconstructed on CPU using `bitcoin` (`libsecp256k1`) and independently verified via `bitcoin::Address::p2wpkh` before printing or saving WIF private keys.

---

## Performance Benchmarks (RTX 3060 Laptop, `w=1024, s=4`)

| Version / Backend | Substring (`0000000`) | Prefix (`--prefix 0000000`) | Notes |
|---|---:|---:|---|
| WGSL `u32` + `BATCH_M=32` | 211.43 MH/s | — | Initial pure 32-bit prototype |
| WGSL `u64` + `BATCH_M=64` + SoA | 541.03 MH/s | — | `SHADER_INT64` + coalesced scratch |
| WGSL `u64` + #9020 fixes (`--shader wgsl`) | 737.98 MH/s | 874.73 MH/s | Unrolled limbs + branchless polymod + `unchecked()` |
| **Slang SPIR-V (`--shader slang`)** | **816.75 MH/s (+10.7%)** | **978.32 MH/s (+11.8%)** | Precompiled `slangc -O3` via `PASSTHROUGH_SHADERS` |

Example live run: found a real mainnet `0000000` substring P2WPKH address in **0.84s** (`805.13 MH/s`), independently verified by both Rust `bitcoin` and Python.

---

## CLI Usage & Tests

```bash
# List available GPUs (shows int64 & passthrough capability)
cargo run --release --bin p2wpkh-vanity -- --list-gpus

# Substring search (default) with Slang SPIR-V backend
cargo run --release --bin p2wpkh-vanity -- --shader slang 0000000

# Prefix / suffix / wildcard / multi-pattern / save to file
cargo run --release --bin p2wpkh-vanity -- --shader slang --prefix 000000 -n 3 -o hits.txt
cargo run --release --bin p2wpkh-vanity -- --shader slang "000?000" deadbeef

# Throughput benchmark (seconds)
cargo run --release --bin p2wpkh-vanity -- --shader slang --benchmark 10 -w 1024 -s 4
cargo run --release --bin p2wpkh-vanity -- --shader wgsl  --benchmark 10 -w 1024 -s 4

# Run all 7 exhaustive GPU-vs-CPU verification tests (WGSL u64, WGSL u32, Slang SPIR-V)
cargo test --release --test p2wpkh_vanity_verify
```
