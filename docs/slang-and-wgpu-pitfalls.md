# wgpu / Naga Performance Pitfalls & Slang SPIR-V Passthrough Notes

This document summarizes the empirical lessons discovered while building and tuning `vsbm-opt`, `sha256-miner-opt`, `p2wpkh-vanity`, and `kaprekar-gpu` on `wgpu` 29 + Vulkan (NVIDIA RTX 3060 Laptop).

---

## 1. wgpu / Naga Performance Pitfalls (`gfx-rs/wgpu` Discussion #9020)

When compiling WGSL through Naga to SPIR-V on Vulkan, several default behaviors and WGSL idioms can silently cost **20%–90%** of GPU throughput:

1. **Naga `force_loop_bounding` (`ShaderRuntimeChecks`)**
   - By default, `device.create_shader_module` injects a 64-bit (`uint2`) loop-iteration counter and branch into **every** loop to guard against infinite loops.
   - Inside tight GPU loops (e.g. VSBM's 1000-step raymarcher × 5-step Mandelbulb kernel, or `p2wpkh-vanity`'s modular arithmetic loops), this adds measurable register pressure and ALU overhead.
   - **Fix**: For trusted compute/fragment shaders whose loop bounds are statically proven safe, use `unsafe { device.create_shader_module_trusted(desc, ShaderRuntimeChecks::unchecked()) }`.
   - Observed impact:
     - `vsbm-opt` (`algebraic`): `49.07 FPS` → `64.99 FPS` (**+32.4%**)
     - `p2wpkh-vanity` (together with unrolling & branchless polymod): `541 MH/s` → `738 MH/s` (**+36.4%**)

2. **Dynamic Indexing into Local Arrays Causes Local-Memory Spilling**
   - Under Naga → SPIR-V → Vulkan drivers, any `var arr = array<u32, N>(...)` indexed with a runtime variable (`arr[i]`) often prevents scalar replacement (SROA) and spills the entire array to GPU local memory (DRAM/L1).
   - **Fix**: Keep hot state in explicit scalar variables or unroll short loops (`i = 0..8` for 256-bit limbs, 16-word rolling SHA-256 schedule, unrolled 39-symbol Bech32 window).
   - Observed impact:
     - `sha256-miner` → `sha256-miner-opt`: ~8–10× faster.
     - `p2wpkh-vanity`: replacing dynamic chunk indexing with unrolled scalar register window recovered `160 MH/s` → `211 MH/s` (in `u32` mode), and unrolling `fe_add`/`fe_sub` loops eliminated remaining limb spills.

3. **Runtime-Indexed `const` Lookup Tables Emit `OpStore` Copies**
   - Indexing a WGSL `const LUT = array<u32, 32>(...)` with a dynamic index can make Naga materialize a full function-local array copy (`OpStore`) on every call.
   - **Fix**: Replace small bitmask LUTs with branchless arithmetic. For Bech32 `polymod_step(chk, v)`, replacing the 32-entry `POLYMOD_LUT[chk >> 25u]` with 5 branchless `select(0u, GEN_k, (b & (1u << k)) != 0u)` XORs eliminated the copy completely.

4. **WGSL `var<uniform>` Array Stride Constraints**
   - WGSL uniform buffers require array element stride to be a multiple of 16 bytes; structs containing `array<u32, 8>` (stride 4) must either be placed in `var<storage, read>` or packed as `vec4<u32>` / explicit scalar fields.

---

## 2. Why Slang → SPIR-V Passthrough Outperforms Even Tuned WGSL

`wgpu` 29 supports loading precompiled SPIR-V directly on Vulkan via:
- `wgpu::Features::PASSTHROUGH_SHADERS` (with `unsafe { ExperimentalFeatures::enabled() }`)
- `unsafe { device.create_shader_module_passthrough(ShaderModuleDescriptorPassthrough { spirv: Some(make_spirv_raw(bytes)), ... }) }`

Across all three Slang-enabled benchmarks, Slang SPIR-V consistently beat even `ShaderRuntimeChecks::unchecked()` WGSL:

| Benchmark | Tuned WGSL (unchecked) | Slang SPIR-V | Slang Advantage |
|---|---:|---:|---:|
| `vsbm-opt` (`orig` kernel) | 30.30 FPS (checked) | 35.52 FPS | **+17.2%** |
| `vsbm-opt` (`algebraic` kernel) | 64.99 FPS | 70.15 FPS (exact) / **74.91 FPS** (opt) | **+7.9% / +15.3%** |
| `p2wpkh-vanity` (substring / prefix) | 737.98 / 874.73 MH/s | **816.75 / 978.32 MH/s** | **+10.7% / +11.8%** |
| `kaprekar-gpu` (`0..=10^18`, `u64`) | 165.89 G bases/s | **216.67 G bases/s** | **+30.6%** |
| `kaprekar-gpu` (`0..=10^22`, `u128`) | 91.06 G bases/s | **104.04 G bases/s** | **+14.3%** |
| `kaprekar-gpu` (`10^15`, 10B `u128`) | 63.57 G bases/s | **74.57 G bases/s** | **+17.3%** |
| `sha256-miner-opt` (`iter=64 / 2048`) | 2.488 / 2.833 GH/s | **2.973 / 3.329 GH/s** | **+19.5% / +17.5%** |

Key reasons Slang wins:
1. **Mature IR & optimization pipeline (`slangc -O3`)**: Clean SSA emission without Naga's bounds/loop instrumentation, better CSE/LICM/register allocation, and optional `-fp-mode fast`.
2. **Direct access to hardware SPIR-V instructions (`spirv_asm`)**: In `kaprekar.slang`, inline `OpIAddCarry` on 64-bit integers emits a hardware carry chain for 128-bit addition — something WGSL cannot express.
3. **Full native `uint64_t` ergonomics**: Clean 64-bit integer support, structs, generics/macros, and explicit `[loop]` / `[unroll]` control.
4. **Works for both Graphics AND Compute**: `vsbm.slang` compiles both `[shader("vertex")]` and `[shader("fragment")]` stages with Vulkan push constants (`[[vk::push_constant]] ConstantBuffer<Uniforms>`).

---

## 3. Practical Slang → wgpu Integration Checklist

1. **Explicit `BindGroupLayout` and `PipelineLayout`**: Passthrough shaders cannot use `layout: None` (auto-layout reflection is skipped). Define explicit `BindGroupLayout` matching `[[vk::binding(b, s)]]` and match `immediate_size` to `[[vk::push_constant]]` byte size.
2. **Preserve Entry-Point Names**: Always pass `-fvk-use-entrypoint-name` to `slangc` (otherwise SPIR-V names the entry point `"main"`).
3. **Separate Entry Points with Shared Bindings**: If two compute entry points share binding numbers `0..2` with different types in one `.slang` file, gate them with `#ifdef` (avoids Slang `E39001` binding overlap errors).
4. **Vertex Shaders Without `DrawParameters`**: Use `uint idx : SV_VulkanVertexID` instead of `SV_VertexID` so `slangc` does not emit `OpCapability DrawParameters` + `BaseVertex` subtraction.
5. **Memory & Layout Alignment**: Pass `-fvk-use-scalar-layout` and verify struct member offsets with `spirv-dis` against Rust `#[repr(C)]` `bytemuck::Pod` structs.
6. **CRITICAL — Guard Outer Loops Against Unroll Blowup**:
   - Always annotate outer constant-bound loops (e.g., `k = 2..1002`, `BATCH_M = 64`, `fe_sqr_n(..., 88)`) with **`[loop]`** (`DontUnroll` in SPIR-V).
   - **Never** run `spirv-opt --loop-unroll` blindly on large cryptographic shaders: without `DontUnroll`, unrolling nested constant-bound loops can explode SPIR-V IR and exhaust system RAM.
   - Always validate every compiled module with `spirv-val` and bound compiler passes with `timeout`.
