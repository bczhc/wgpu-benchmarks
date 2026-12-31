use wgpu_benchmarks::kaprekar::{KaprekarGpuEngine, KaprekarHit, ShaderBackend, check_split};

fn cpu_reference(start: u128, end: u128) -> Vec<KaprekarHit> {
    let base_min = start.isqrt() as u64;
    let base_max = end.isqrt() as u64;
    let mut out = Vec::new();
    for x in base_min..=base_max {
        let n = (x as u128) * (x as u128);
        if let Some((part1, part2)) = check_split(n) {
            out.push(KaprekarHit { n, part1, part2 });
        }
    }
    out
}

fn gpu_collect(
    engine: &KaprekarGpuEngine,
    start: u128,
    end: u128,
    force_u128: bool,
) -> Vec<KaprekarHit> {
    let mut out = Vec::new();
    engine
        .search_range(start, end, force_u128, |h| out.push(h))
        .expect("GPU search failed");
    out
}

#[test]
fn test_kaprekar_slang_and_wgsl_match_cpu_up_to_1e12() {
    let start = 0u128;
    let end = 1_000_000_000_000u128; // base 0..=1_000_000
    let expected = cpu_reference(start, end);
    assert!(
        expected.len() >= 50,
        "Expected at least 50 Kaprekar numbers <= 10^12, got {}",
        expected.len()
    );

    let slang = KaprekarGpuEngine::new(None, ShaderBackend::Slang, 64, 64)
        .expect("Failed to init Slang GPU engine");
    let wgsl = KaprekarGpuEngine::new(None, ShaderBackend::Wgsl, 64, 64)
        .expect("Failed to init WGSL GPU engine");

    assert_eq!(gpu_collect(&slang, start, end, false), expected);
    assert_eq!(gpu_collect(&slang, start, end, true), expected);
    assert_eq!(gpu_collect(&wgsl, start, end, false), expected);
    assert_eq!(gpu_collect(&wgsl, start, end, true), expected);
}

#[test]
fn test_kaprekar_boundaries_and_u32_crossover() {
    let slang = KaprekarGpuEngine::new(None, ShaderBackend::Slang, 64, 64)
        .expect("Failed to init Slang GPU engine");
    let wgsl = KaprekarGpuEngine::new(None, ShaderBackend::Wgsl, 64, 64)
        .expect("Failed to init WGSL GPU engine");

    // Tiny edge cases: 0, 1, 0..100
    for &(s, e) in &[(0u128, 0u128), (1, 1), (0, 1), (0, 100), (81, 100)] {
        let expected = cpu_reference(s, e);
        assert_eq!(gpu_collect(&slang, s, e, false), expected);
        assert_eq!(gpu_collect(&wgsl, s, e, false), expected);
    }

    // Crossing the 2^32 boundary (switches from search_u64 to search_u128 mid-search)
    let lo_x = (u32::MAX as u128) - 200_000;
    let hi_x = (u32::MAX as u128) + 200_000;
    let start = lo_x * lo_x;
    let end = hi_x * hi_x;
    let expected = cpu_reference(start, end);
    assert_eq!(gpu_collect(&slang, start, end, false), expected);
    assert_eq!(gpu_collect(&wgsl, start, end, false), expected);
}

#[test]
fn test_kaprekar_high_u128_and_u64_max_no_overflow() {
    let slang = KaprekarGpuEngine::new(None, ShaderBackend::Slang, 64, 64)
        .expect("Failed to init Slang GPU engine");
    let wgsl = KaprekarGpuEngine::new(None, ShaderBackend::Wgsl, 64, 64)
        .expect("Failed to init WGSL GPU engine");

    // Around 10^15 (contains 999_999_999_999_999 and 1_000_000_000_000_000)
    let base_a = 1_000_000_000_000_000u128 - 50_000;
    let base_b = 1_000_000_000_000_000u128 + 50_000;
    let expected_15 = cpu_reference(base_a * base_a, base_b * base_b);
    assert!(
        expected_15.len() >= 2,
        "Expected at least 10^15-1 and 10^15 around 10^15"
    );
    assert_eq!(
        gpu_collect(&slang, base_a * base_a, base_b * base_b, false),
        expected_15
    );
    assert_eq!(
        gpu_collect(&wgsl, base_a * base_a, base_b * base_b, false),
        expected_15
    );

    // Near u64::MAX (tests 128-bit arithmetic and D0 = 162*k + 72 > u64::MAX with zero overflow!)
    let top_lo = (u64::MAX as u128) - 100_000;
    let top_hi = u64::MAX as u128;
    let expected_top = cpu_reference(top_lo * top_lo, u128::MAX);
    assert_eq!(
        gpu_collect(&slang, top_lo * top_lo, u128::MAX, false),
        expected_top
    );
    assert_eq!(
        gpu_collect(&wgsl, top_lo * top_lo, u128::MAX, false),
        expected_top
    );
    assert_eq!(top_hi, u128::MAX.isqrt());
}
