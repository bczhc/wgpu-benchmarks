#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Compile both entry points from p2wpkh_vanity.slang to Vulkan SPIR-V 1.5
slangc p2wpkh_vanity.slang -DENTRY_INIT \
    -target spirv -profile spirv_1_5 -entry init_points -stage compute \
    -O3 -fvk-use-scalar-layout -fvk-use-entrypoint-name \
    -o init_points.spv

slangc p2wpkh_vanity.slang \
    -target spirv -profile spirv_1_5 -entry search_main -stage compute \
    -O3 -fvk-use-scalar-layout -fvk-use-entrypoint-name \
    -o search.spv

if command -v spirv-opt >/dev/null 2>&1; then
    spirv-opt --strip-debug init_points.spv -o init_points.tmp.spv && mv init_points.tmp.spv init_points.spv
    spirv-opt --strip-debug search.spv -o search.tmp.spv && mv search.tmp.spv search.spv
fi

if command -v spirv-val >/dev/null 2>&1; then
    spirv-val init_points.spv
    spirv-val search.spv
fi

ls -lh init_points.spv search.spv
