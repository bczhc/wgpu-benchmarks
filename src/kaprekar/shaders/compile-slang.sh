#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

compile_spv() {
    local define="$1"
    local entry="$2"
    local out="$3"
    timeout 30 slangc kaprekar.slang -D"$define" \
        -target spirv -profile spirv_1_5 -entry "$entry" -stage compute \
        -O3 -fvk-use-scalar-layout -fvk-use-entrypoint-name \
        -o "$out"
    if command -v spirv-opt >/dev/null 2>&1; then
        timeout 30 spirv-opt -O --strip-debug "$out" -o "${out}.tmp" && mv "${out}.tmp" "$out"
    fi
    if command -v spirv-val >/dev/null 2>&1; then
        spirv-val "$out"
    fi
}

compile_spv ENTRY_U64 search_u64 kaprekar_u64.spv
compile_spv ENTRY_U128 search_u128 kaprekar_u128.spv

ls -lh kaprekar_*.spv
