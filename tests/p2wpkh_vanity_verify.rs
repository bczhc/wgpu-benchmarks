use std::collections::HashSet;

use bitcoin::secp256k1::{PublicKey, Secp256k1};
use bitcoin::{Address, CompressedPublicKey, Network, PrivateKey};

use wgpu_benchmarks::p2wpkh_vanity::crypto::{
    AffinePoint, BATCH_M, STEP_SCALAR, THREAD_STRIDE, bech32_init_state, network_hrp,
    reconstruct_and_verify, scalar_from_u128, secret_key_add_i128, secret_key_from_hex,
};
use wgpu_benchmarks::p2wpkh_vanity::gpu::{ShaderBackend, VanityGpuEngine};
use wgpu_benchmarks::p2wpkh_vanity::pattern::{CompiledPattern, MatchMode};

#[test]
fn test_gpu_init_and_step_points_match_cpu() {
    let base_key = secret_key_from_hex(
        "deadbeefcafebabe0123456789abcdef00112233445566778899aabbccddeeff",
    )
    .unwrap();
    let pat = CompiledPattern::compile("0000000000", MatchMode::Substring, "bc", 0).unwrap();
    let workgroups = 4u32; // 512 threads
    let mut engine =
        VanityGpuEngine::new(None, workgroups, &base_key, bech32_init_state("bc"), &pat.gpu_specs)
            .expect("GPU engine init failed");

    let secp = Secp256k1::new();

    // 1. Verify ALL 512 initial points bit-for-bit against libsecp256k1
    let init_pts = engine.read_points(512).unwrap();
    assert_eq!(init_pts.len(), 512);
    for tid in 0..512u32 {
        let offset = (tid as u128) * THREAD_STRIDE;
        let sk = if offset == 0 {
            base_key
        } else {
            base_key.add_tweak(&scalar_from_u128(offset)).unwrap()
        };
        let pk = PublicKey::from_secret_key(&secp, &sk);
        let expected = AffinePoint::from_pubkey(&pk);
        assert_eq!(init_pts[tid as usize], expected, "init_points mismatch at tid={tid}");
    }

    // 2. Dispatch 5 steps (advances every thread by 5 * 65 = 325 * G) and verify again!
    let _ = engine.dispatch_steps(5).unwrap();
    let stepped_pts = engine.read_points(512).unwrap();
    let step_delta = 5u128 * (STEP_SCALAR as u128);
    for tid in 0..512u32 {
        let offset = (tid as u128) * THREAD_STRIDE + step_delta;
        let sk = base_key.add_tweak(&scalar_from_u128(offset)).unwrap();
        let pk = PublicKey::from_secret_key(&secp, &sk);
        let expected = AffinePoint::from_pubkey(&pk);
        assert_eq!(
            stepped_pts[tid as usize], expected,
            "stepped point mismatch at tid={tid}"
        );
    }
}

#[test]
fn test_gpu_vs_cpu_exhaustive_66560_keys_exact_match() {
    let base_key = secret_key_from_hex(
        "7a9b1c2d3e4f5061728394a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e8f",
    )
    .unwrap();
    let network = Network::Bitcoin;
    let hrp = network_hrp(network);
    let pat = CompiledPattern::compile("000", MatchMode::Substring, hrp, 0).unwrap();

    let workgroups = 2u32; // 256 threads
    let num_threads = workgroups * 128;
    let steps = 2u32; // 256 * 2 * 130 = 66,560 keys checked!

    let mut engine =
        VanityGpuEngine::new(None, workgroups, &base_key, bech32_init_state(hrp), &pat.gpu_specs)
            .unwrap();
    let (hits, raw_count) = engine.dispatch_steps(steps).unwrap();
    assert!(
        (raw_count as usize) <= 256,
        "Test pattern matched too many hits ({raw_count}), pick a slightly rarer pattern"
    );

    let mut gpu_addrs: HashSet<String> = HashSet::new();
    for h in hits {
        let m = reconstruct_and_verify(
            &base_key,
            network,
            h.tid,
            h.batch_step(),
            h.j_offset,
            h.parity as u8,
            h.pattern_idx as usize,
        )
        .expect("GPU hit failed CPU verification");
        assert!(
            pat.matches_address(&m.address),
            "GPU reported non-matching address: {}",
            m.address
        );
        gpu_addrs.insert(m.address);
    }

    // Independently compute ALL 66,560 addresses on CPU via bitcoin crate
    let secp = Secp256k1::new();
    let mut cpu_addrs: HashSet<String> = HashSet::new();
    for tid in 0..num_threads {
        let tid_off = (tid as u128) * THREAD_STRIDE;
        let sk_tid = if tid_off == 0 {
            base_key
        } else {
            base_key.add_tweak(&scalar_from_u128(tid_off)).unwrap()
        };
        for step in 0..(steps as u64) {
            let batch_off = (step as u128) * (STEP_SCALAR as u128);
            let sk_center = if batch_off == 0 {
                sk_tid
            } else {
                sk_tid.add_tweak(&scalar_from_u128(batch_off)).unwrap()
            };
            for j in -(BATCH_M as i32)..=(BATCH_M as i32) {
                let sk_pos = secret_key_add_i128(&sk_center, j as i128).unwrap();
                for sk in [sk_pos, sk_pos.negate()] {
                    let pk = PrivateKey::new(sk, network);
                    let cpk = CompressedPublicKey::from_private_key(&secp, &pk).unwrap();
                    let addr = Address::p2wpkh(&cpk, network).to_string();
                    if pat.matches_address(&addr) {
                        cpu_addrs.insert(addr);
                    }
                }
            }
        }
    }

    assert!(
        cpu_addrs.len() >= 20,
        "Expected plenty of matches in 66,560 keys, got {}",
        cpu_addrs.len()
    );
    assert_eq!(
        gpu_addrs, cpu_addrs,
        "GPU and CPU match sets diverged! GPU-only: {:?}, CPU-only: {:?}",
        gpu_addrs.difference(&cpu_addrs).collect::<Vec<_>>(),
        cpu_addrs.difference(&gpu_addrs).collect::<Vec<_>>()
    );
}

#[test]
fn test_gpu_boundary_patterns_and_networks() {
    let base_key = secret_key_from_hex("0123456789abcdef0123456789abcdef").unwrap();

    for network in [Network::Bitcoin, Network::Testnet, Network::Regtest] {
        let hrp = network_hrp(network);
        let p_len = hrp.len() + 1; // 3 for bc1/tb1, 5 for bcrt1

        // Pick a specific known key inside tid=19, step=1, j=-17, negated parity!
        let target = reconstruct_and_verify(&base_key, network, 19, 1, -17, 3, 0).unwrap();
        let addr = &target.address;

        // Test various slices: middle, prefix, q-spanning, checksum-spanning, suffix, wildcard, >12 chars
        let cases: Vec<(String, MatchMode)> = vec![
            (addr[p_len + 8..p_len + 15].to_string(), MatchMode::Substring),
            (addr[0..p_len + 8].to_string(), MatchMode::Substring),
            (addr[p_len..p_len + 8].to_string(), MatchMode::Substring),
            (addr[p_len + 29..p_len + 36].to_string(), MatchMode::Substring),
            (addr[addr.len() - 6..].to_string(), MatchMode::Suffix),
            (addr[p_len + 1..p_len + 8].to_string(), MatchMode::Prefix),
            (
                format!(
                    "{}?{}",
                    &addr[p_len + 5..p_len + 8],
                    &addr[p_len + 9..p_len + 13]
                ),
                MatchMode::Substring,
            ),
            (addr[p_len + 2..p_len + 20].to_string(), MatchMode::Substring),
        ];

        for (pat_str, mode) in cases {
            let compiled = CompiledPattern::compile(&pat_str, mode, hrp, 0).unwrap();
            let mut engine = VanityGpuEngine::new(
                None,
                1, // 128 threads (covers tid=19)
                &base_key,
                bech32_init_state(hrp),
                &compiled.gpu_specs,
            )
            .unwrap();
            let (hits, _) = engine.dispatch_steps(2).unwrap();
            let found_target = hits.iter().any(|h| {
                reconstruct_and_verify(
                    &base_key,
                    network,
                    h.tid,
                    h.batch_step(),
                    h.j_offset,
                    h.parity as u8,
                    0,
                )
                .map(|m| m.address == *addr)
                .unwrap_or(false)
            });
            assert!(
                found_target,
                "GPU missed target {addr} on {network:?} with pattern '{pat_str}' ({mode:?})"
            );
        }
    }
}

#[test]
fn test_gpu_u32_fallback_matches_cpu() {
    let base_key = secret_key_from_hex("99887766554433221100aabbccddeeff").unwrap();
    let target = reconstruct_and_verify(&base_key, Network::Bitcoin, 7, 1, -41, 3, 0).unwrap();
    let pat_str = &target.address[8..16];
    let compiled = CompiledPattern::compile(pat_str, MatchMode::Substring, "bc", 0).unwrap();

    let mut engine = VanityGpuEngine::new_with_options(
        None,
        1,
        &base_key,
        bech32_init_state("bc"),
        &compiled.gpu_specs,
        true, // force_u32 fallback path
    )
    .unwrap();
    assert!(!engine.using_int64);
    let (hits, _) = engine.dispatch_steps(2).unwrap();
    assert!(
        hits.iter().any(|h| {
            reconstruct_and_verify(
                &base_key,
                Network::Bitcoin,
                h.tid,
                h.batch_step(),
                h.j_offset,
                h.parity as u8,
                0,
            )
            .map(|m| m.address == target.address)
            .unwrap_or(false)
        }),
        "GPU u32 fallback missed target {}",
        target.address
    );
}

#[test]
fn test_gpu_multi_pattern_simultaneous() {
    let base_key = secret_key_from_hex("abcdef0123456789fedcba9876543210").unwrap();
    let t1 = reconstruct_and_verify(&base_key, Network::Bitcoin, 5, 0, 12, 2, 0).unwrap();
    let t2 = reconstruct_and_verify(&base_key, Network::Bitcoin, 11, 1, -50, 3, 1).unwrap();
    let p1 = CompiledPattern::compile(&t1.address[6..14], MatchMode::Substring, "bc", 0).unwrap();
    let p2 = CompiledPattern::compile(&t2.address[30..38], MatchMode::Substring, "bc", 1).unwrap();
    let mut specs = Vec::new();
    specs.extend_from_slice(&p1.gpu_specs);
    specs.extend_from_slice(&p2.gpu_specs);

    let mut engine =
        VanityGpuEngine::new(None, 1, &base_key, bech32_init_state("bc"), &specs).unwrap();
    let (hits, _) = engine.dispatch_steps(2).unwrap();
    let found: HashSet<String> = hits
        .iter()
        .filter_map(|h| {
            reconstruct_and_verify(
                &base_key,
                Network::Bitcoin,
                h.tid,
                h.batch_step(),
                h.j_offset,
                h.parity as u8,
                h.pattern_idx as usize,
            )
            .ok()
            .map(|m| m.address)
        })
        .collect();
    assert!(found.contains(&t1.address), "Multi-pattern missed t1");
    assert!(found.contains(&t2.address), "Multi-pattern missed t2");
}

#[test]
fn test_gpu_slang_spirv_exhaustive_matches_cpu() {
    let base_key = secret_key_from_hex(
        "7a9b1c2d3e4f5061728394a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e8f",
    )
    .unwrap();
    let network = Network::Bitcoin;
    let hrp = network_hrp(network);
    let pat = CompiledPattern::compile("000", MatchMode::Substring, hrp, 0).unwrap();

    let workgroups = 1u32; // 128 threads * 2 steps * 258 keys = 66,048 keys
    let num_threads = workgroups * 128;
    let steps = 2u32;

    let mut engine = VanityGpuEngine::new_with_backend(
        None,
        workgroups,
        &base_key,
        bech32_init_state(hrp),
        &pat.gpu_specs,
        ShaderBackend::Slang,
    )
    .expect("Slang SPIR-V GPU engine init failed");

    // Verify init_points bit-for-bit first
    let secp = Secp256k1::new();
    let init_pts = engine.read_points(128).unwrap();
    for tid in 0..128u32 {
        let offset = (tid as u128) * THREAD_STRIDE;
        let sk = if offset == 0 {
            base_key
        } else {
            base_key.add_tweak(&scalar_from_u128(offset)).unwrap()
        };
        let pk = PublicKey::from_secret_key(&secp, &sk);
        assert_eq!(init_pts[tid as usize], AffinePoint::from_pubkey(&pk), "Slang init_points mismatch at tid={tid}");
    }

    let (hits, raw_count) = engine.dispatch_steps(steps).unwrap();
    assert!((raw_count as usize) <= 256);

    let mut gpu_addrs: HashSet<String> = HashSet::new();
    for h in hits {
        let m = reconstruct_and_verify(
            &base_key,
            network,
            h.tid,
            h.batch_step(),
            h.j_offset,
            h.parity as u8,
            h.pattern_idx as usize,
        )
        .expect("Slang GPU hit failed CPU verification");
        assert!(pat.matches_address(&m.address));
        gpu_addrs.insert(m.address);
    }

    // Independently compute all 66,048 addresses on CPU
    let mut cpu_addrs: HashSet<String> = HashSet::new();
    for tid in 0..num_threads {
        let tid_off = (tid as u128) * THREAD_STRIDE;
        let sk_tid = if tid_off == 0 {
            base_key
        } else {
            base_key.add_tweak(&scalar_from_u128(tid_off)).unwrap()
        };
        for step in 0..(steps as u64) {
            let batch_off = (step as u128) * (STEP_SCALAR as u128);
            let sk_center = if batch_off == 0 {
                sk_tid
            } else {
                sk_tid.add_tweak(&scalar_from_u128(batch_off)).unwrap()
            };
            for j in -(BATCH_M as i32)..=(BATCH_M as i32) {
                let sk_pos = secret_key_add_i128(&sk_center, j as i128).unwrap();
                for sk in [sk_pos, sk_pos.negate()] {
                    let pk = PrivateKey::new(sk, network);
                    let cpk = CompressedPublicKey::from_private_key(&secp, &pk).unwrap();
                    let addr = Address::p2wpkh(&cpk, network).to_string();
                    if pat.matches_address(&addr) {
                        cpu_addrs.insert(addr);
                    }
                }
            }
        }
    }

    assert!(cpu_addrs.len() >= 20);
    assert_eq!(
        gpu_addrs, cpu_addrs,
        "Slang GPU and CPU match sets diverged! GPU-only: {:?}, CPU-only: {:?}",
        gpu_addrs.difference(&cpu_addrs).collect::<Vec<_>>(),
        cpu_addrs.difference(&gpu_addrs).collect::<Vec<_>>()
    );
}

#[test]
fn test_gpu_seed_one_zero_dx_edge_case() {
    // base_key = 1 => at tid=0, step=0, P = 1*G == g_table[0], so dx[0] == 0!
    // Verify batch inversion handles dx == 0 cleanly and still finds P + 5*G = 6*G!
    let base_key = secret_key_from_hex("1").unwrap();
    let target = reconstruct_and_verify(&base_key, Network::Bitcoin, 0, 0, 5, 2, 0).unwrap();
    let pat_str = &target.address[6..15];
    let compiled = CompiledPattern::compile(pat_str, MatchMode::Substring, "bc", 0).unwrap();

    let mut engine = VanityGpuEngine::new(
        None,
        1,
        &base_key,
        bech32_init_state("bc"),
        &compiled.gpu_specs,
    )
    .unwrap();
    let (hits, _) = engine.dispatch_steps(1).unwrap();
    assert!(
        hits.iter().any(|h| {
            reconstruct_and_verify(
                &base_key,
                Network::Bitcoin,
                h.tid,
                h.batch_step(),
                h.j_offset,
                h.parity as u8,
                0,
            )
            .map(|m| m.address == target.address)
            .unwrap_or(false)
        }),
        "GPU failed to handle dx==0 edge case with seed=1"
    );
}
