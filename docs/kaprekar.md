# Kaprekar Number GPU Finder (`kaprekar-gpu`)

GPU-accelerated search for generalized Kaprekar squares $n = x^2$ across any subrange of `0..=u128::MAX` ($x \in [0, 2^{64}-1]$) where splitting $n$ at some decimal power $10^i$ ($i \ge 1$, $\text{part1} = \lfloor n / 10^i \rfloor$, $\text{part2} = n \bmod 10^i$) satisfies $(\text{part1} + \text{part2})^2 = n$ (equivalently $\text{part1} + \text{part2} = x$).

Designed as an exact drop-in GPU counterpart to the CPU Rayon implementation (verified bit-for-bit identical across `0..=10^18`, `2^32` crossover, `10^15` high-128-bit ranges, and `u64::MAX`).

- **CLI**: [src/bin/kaprekar-gpu.rs](../src/bin/kaprekar-gpu.rs)
- **Engine & tables**: [src/kaprekar/mod.rs](../src/kaprekar/mod.rs)
- **Slang shader & build script**: [kaprekar.slang](../src/kaprekar/shaders/kaprekar.slang), [compile-slang.sh](../src/kaprekar/shaders/compile-slang.sh)
- **WGSL reference shaders**: [kaprekar_u64.wgsl](../src/kaprekar/shaders/kaprekar_u64.wgsl), [kaprekar_u128.wgsl](../src/kaprekar/shaders/kaprekar_u128.wgsl)
- **Verification suite**: [tests/kaprekar_verify.rs](../tests/kaprekar_verify.rs)

---

## Algorithm & GPU Optimization

The original CPU implementation computes `n / 10^i` and `n % 10^i` via software 128-bit division (`__udivti3`) for every integer `x`. On GPU we eliminate **all divisions and all inner-loop multiplications** while staying 100% exact:

1. **Mod-9 Pre-Filter (4.5× fewer candidates)**:
   - Since $10^i \equiv 1 \pmod 9$, any solution satisfies $x^2 \equiv x \pmod 9 \iff x \equiv 0 \text{ or } 1 \pmod 9$.
   - Threads iterate over $k \ge 1$ and check only the pairs $x_0 = 9k$, $x_1 = 9k + 1$.
2. **Exact Divisibility Equivalence**:
   - For $x \ge 2$, splitting $x^2$ at $10^i$ with $\text{part1} + \text{part2} = x$ is equivalent to:
     $$(10^i - 1) \mid x(x - 1), \quad x \le 10^i, \quad 10^i - 1 \le x(x - 1)$$
3. **Granlund-Montgomery Modular-Inverse Divisibility Test**:
   - Since $M_i = 10^i - 1$ is always odd ($\gcd(M_i, 2^W) = 1$), let $I_i = M_i^{-1} \bmod 2^W$ and $B_i = \lfloor (2^W - 1) / M_i \rfloor$.
   - Then $M_i \mid N \iff (N \cdot I_i \bmod 2^W) \le B_i$ ($W = 64$ when $x < 2^{32}$, $W = 128$ when $x \ge 2^{32}$).
4. **Multiplication-Free Quadratic Finite-Difference Inner Loop**:
   - $N_0(k) = 9k(9k-1) = 81k^2 - 9k$ has first difference $\Delta_1(k) = 162k + 72$ and constant second difference $\Delta_2 = 162$.
   - $N_1(k) = (9k+1)(9k) = 81k^2 + 9k$ has $\Delta_1(k) = 162k + 90$ and $\Delta_2 = 162$.
   - Multiplying the entire recurrence by $I_i \bmod 2^W$ once per outer $i$ turns every inner step into pure additions:
     `q0 += dq0; dq0 += ddq; q1 += dq1; dq1 += ddq;`
5. **Decimal-Decade Batch Splitting**:
   - Small $x \le 10\,000$ are handled on CPU in $< 0.05\text{ ms}$, and GPU batches are split at $k_p = (10^d - 1)/9$ ($d = 4 \dots 19$) and $K_{\max,\text{u64}} = \lfloor (2^{32}-2)/9 \rfloor$.
   - Every GPU dispatch has tight $[i_{\min}, i_{\max}]$ with $i_{\min} = d$, completely avoiding false-positive atomic contention from small divisors ($M_1 = 9$, $M_2 = 99$, …).
6. **Slang-Specific Optimizations (`kaprekar.slang`)**:
   - Inline SPIR-V `spirv_asm { OpIAddCarry }` on 64-bit integers for hardware carry-chain 128-bit addition.
   - 4× unrolled inner loop with merged 32-bit top-word `min` reduction (1 branch per 36 consecutive integers) and cold-path recomputation (zero extra live registers in the hot loop).

> **Note on Full `u128::MAX` Enumeration**: Exhaustive brute-force scanning of all $2^{64}$ bases is a great GPU throughput benchmark, but from number theory, factoring $10^i - 1$ ($i = 1 \dots 38$) and combining $x \equiv 0, 1 \pmod{p^e}$ via the Chinese Remainder Theorem (CRT) enumerates all Kaprekar numbers in `u128` on a single CPU core in milliseconds.

---

## Performance Benchmarks

Measured on **Intel Core i7-11800H (16T)** vs **NVIDIA GeForce RTX 3060 Laptop GPU (Vulkan)**:

| Search Range | Bases | Original Rayon (16T CPU) | WGSL GPU (`unchecked`) | Slang GPU (`OpIAddCarry`) | Slang vs Rayon | Slang vs WGSL |
|---|---:|---:|---:|---:|---:|---:|
| `0..=10^16` (`u64`) | 100 M | 1,233.8 ms (0.081 G/s) | 1.47 ms (67.94 G/s) | 1.59 ms (62.83 G/s) | **775×** | (short run) |
| `0..=10^18` (`u64`) | 1 B | 14,913.6 ms (0.067 G/s) | 6.03 ms (165.89 G/s) | **4.62 ms (216.67 G/s)** | **3,231×** | **+30.6%** |
| `0..=(2^32-1)^2` (`u64`) | 4.295 B | ~64 s (est.) | 23.97 ms (179.16 G/s) | **16.91 ms (254.00 G/s)** | **~3,780×** | **+41.8%** |
| `0..=10^20` (`u64`+`u128`) | 10 B | ~160 s (est.) | 104.24 ms (95.93 G/s) | **63.64 ms (157.13 G/s)** | **~2,500×** | **+63.8%** |
| `0..=10^22` (95.7% `u128`) | 100 B | ~30 min (est.) | 1,098.19 ms (91.06 G/s) | **961.22 ms (104.04 G/s)** | **~1,900×** | **+14.3%** |
| `10^15` + `10^8` (30 digits) | 100 M | 3,542.3 ms (0.028 G/s) | 3.45 ms (29.02 G/s) | **3.34 ms (29.98 G/s)** | **1,062×** | +3.3% |
| `10^15` + `10^10` (30 digits) | 10 B | ~354 s (est.) | 157.32 ms (63.57 G/s) | **134.11 ms (74.57 G/s)** | **~2,640×** | **+17.3%** |

*(GPU search timings exclude one-time ~0.18s Vulkan device/pipeline init.)*

---

## CLI Usage & Tests

```bash
# Search 0..=10^18 with Slang GPU and print all 112 Kaprekar numbers + timing
cargo run --release --bin kaprekar-gpu -- --shader slang -s 0 -e 1000000000000000000 -b

# Benchmark 100 billion bases (0..=10^22, crosses into u128 kernel)
cargo run --release --bin kaprekar-gpu -- --shader slang -s 0 -e 10000000000000000000000 -b -n
cargo run --release --bin kaprekar-gpu -- --shader wgsl  -s 0 -e 10000000000000000000000 -b -n

# Force the 128-bit kernel on smaller ranges for comparison
cargo run --release --bin kaprekar-gpu -- --shader slang --force-u128 -s 0 -e 1000000000000000000 -b -n

# Run GPU-vs-CPU verification tests (up to 10^12, boundaries, 2^32 crossover, 10^15, u64::MAX)
cargo test --release --test kaprekar_verify
```
