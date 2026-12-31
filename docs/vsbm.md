# VSBM — Mandelbulb Raymarcher (`vsbm` & `vsbm-opt`)

GPU fragment-shader benchmark ported from [cznull.github.io/vsbm](https://cznull.github.io/vsbm), raymarching a power-8 Mandelbulb fractal across 1,000 steps per pixel with bisection and golden-section root refinement plus finite-difference surface normals.

- **Original baseline**: [src/bin/vsbm.rs](../src/bin/vsbm.rs) + [src/vsbm/shaders/vsbm.wgsl](../src/vsbm/shaders/vsbm.wgsl)
- **Optimized WGSL + Slang benchmark**: [src/bin/vsbm-opt.rs](../src/bin/vsbm-opt.rs) + [src/vsbm/shaders/vsbm.slang](../src/vsbm/shaders/vsbm.slang)
- **Slang build script**: [src/vsbm/shaders/compile-slang.sh](../src/vsbm/shaders/compile-slang.sh)

---

## Shader Modes (Keys `1–8` in Window Mode)

| Key | CLI `--mode` | Backend | Kernel & Optimization |
|---:|---|---|---|
| `1` | `orig` | WGSL (checked) | Original `atan2`/`acos`/`sin`/`cos` Mandelbulb kernel |
| `2` | `fast-trig-unchecked` | WGSL (unchecked) | Polynomial `fast_atan2`/`fast_acos` + `ShaderRuntimeChecks::unchecked()` |
| `3` | `algebraic` | WGSL (checked) | Algebraic power-8 kernel (no trig) with default Naga checks |
| `4` | `algebraic-unchecked` | WGSL (unchecked) | Algebraic power-8 kernel + `ShaderRuntimeChecks::unchecked()` |
| `5` | `slang-orig` | Slang SPIR-V | Exact port of original trig kernel via `slangc -O3 -fp-mode fast` + `spirv-opt -O` |
| `6` | `slang-fast-trig` | Slang SPIR-V | Polynomial fast-trig kernel compiled via Slang |
| `7` | `slang-algebraic` | Slang SPIR-V | Exact port of algebraic power-8 kernel compiled via Slang |
| `8` | `slang-algebraic-opt` | Slang SPIR-V | Division-free normalized-$\rho$ algebraic kernel (default) |

### How `slang-algebraic-opt` Works

In spherical coordinates with $\rho = \sqrt{x^2 + y^2}$, $r = \sqrt{\rho^2 + z^2}$:
- The standard algebraic kernel computes $(x + iy)^8 = \rho^8(\cos 8\phi + i\sin 8\phi)$ and then divides by $\rho^6$ (`rsqrt(rho2) / rho6`) to cancel $\rho^7$, paying for an expensive FP32 division inside the hottest inner loop.
- `slang-algebraic-opt` instead computes `inv_rho = (rho2 > 0.0) ? rsqrt(rho2) : 0.0` once and works directly on the unit circle:
  - $c_2 = (x^2 - y^2) \cdot \text{inv\_rho}^2$, $s_2 = 2xy \cdot \text{inv\_rho}^2$
  - $c_4 = 2c_2^2 - 1$, $s_4 = 2c_2 s_2$
  - $c_8 = 2c_4^2 - 1$, $s_8 = 2c_4 s_4$
  - $r^8 \sin(8\theta) = z_{8,\text{im}/\rho} \cdot (\rho^2 \cdot \text{inv\_rho})$
- Replaces $r^8 > 6$ (`r2 -> r4 -> b`) with the algebraically identical threshold $r^2 > 6^{1/4} \approx 1.56508458$.
- Preserves the exact 1,000-step raymarch loop (no bounding-sphere shortcutting) so benchmark workload remains apples-to-apples.

---

## Headless Benchmark & Pixel Verification

Measured on **NVIDIA GeForce RTX 3060 Laptop GPU (Vulkan 620.85.02)** at `1024×1024` offscreen (`--headless --bench-all --verify --warmup 20 --frames 200`):

### Throughput (200 identical camera frames)

| Mode | FPS | ms/frame | Speedup vs `orig` |
|---|---:|---:|---:|
| `1: orig (wgsl checked)` | 30.30 | 33.005 | 1.00× |
| `2: fast-trig (wgsl unchecked)` | 51.80 | 19.304 | 1.71× |
| `3: algebraic (wgsl checked)` | 49.07 | 20.378 | 1.62× |
| `4: algebraic (wgsl unchecked)` | 64.99 | 15.388 | 2.14× |
| **`5: slang-orig (spirv)`** | **35.52** | **28.154** | **1.17×** |
| **`6: slang-fast-trig (spirv)`** | **52.18** | **19.165** | **1.72×** |
| **`7: slang-algebraic (spirv)`** | **70.15** | **14.256** | **2.32×** |
| **`8: slang-algebraic-opt (spirv)`** | **74.91** | **13.350** | **2.47×** |

### Pixel-Level Verification (`1024×1024 = 1,048,576 px`, `elapsed = 1.20`)

| Comparison | MAE (out of 255) | Pixels differing `> 1` | Fraction |
|---|---:|---:|---:|
| `slang-orig` vs `orig (wgsl)` | 0.00010 | 8 | 0.0008% |
| `slang-fast-trig` vs `fast-trig (wgsl)` | 0.00005 | 3 | 0.0003% |
| `slang-algebraic` vs `algebraic (wgsl)` | 0.00012 | 6 | 0.0006% |
| `slang-algebraic-opt` vs `algebraic (wgsl)` | 0.00246 | 196 | 0.0187% |
| `slang-algebraic-opt` vs `orig (wgsl)` | 0.00744 | 696 | 0.0664% |
| `algebraic (wgsl)` vs `orig (wgsl)` (ref) | 0.00677 | 649 | 0.0619% |

---

## CLI Usage

```bash
# Headless benchmark of all 8 modes + pixel verification
cargo run --release --bin vsbm-opt -- --headless --bench-all --verify --frames 200

# Benchmark a single mode offscreen at custom resolution
cargo run --release --bin vsbm-opt -- --headless --mode slang-algebraic-opt --size 1024 --frames 300

# Interactive window mode (keys 1-8 switch shader live, Q/Esc quits)
cargo run --release --bin vsbm-opt -- --mode slang-algebraic-opt --size 1024
```
