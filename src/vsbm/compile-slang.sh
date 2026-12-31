#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

compile_spv() {
    local define="$1"
    local entry="$2"
    local stage="$3"
    local out="$4"
    timeout 30 slangc vsbm.slang -D"$define" \
        -target spirv -profile spirv_1_5 -entry "$entry" -stage "$stage" \
        -O3 -fp-mode fast -fvk-use-scalar-layout -fvk-use-entrypoint-name \
        -o "$out"
    if command -v spirv-opt >/dev/null 2>&1; then
        timeout 30 spirv-opt -O --strip-debug "$out" -o "${out}.tmp" && mv "${out}.tmp" "$out"
    fi
    if command -v spirv-val >/dev/null 2>&1; then
        spirv-val "$out"
    fi
}

compile_spv STAGE_VS vs_main vertex vsbm_vs.spv
compile_spv KERNEL_ORIG fs_main fragment vsbm_fs_orig.spv
compile_spv KERNEL_FAST_TRIG fs_main fragment vsbm_fs_fast_trig.spv
compile_spv KERNEL_ALGEBRAIC fs_main fragment vsbm_fs_algebraic.spv
compile_spv KERNEL_ALGEBRAIC_OPT fs_main fragment vsbm_fs_algebraic_opt.spv

ls -lh vsbm_*.spv
