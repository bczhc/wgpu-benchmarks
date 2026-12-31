#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

timeout 30 slangc sha256_miner.slang \
    -target spirv -profile spirv_1_5 -entry main -stage compute \
    -O3 -fvk-use-scalar-layout -fvk-use-entrypoint-name \
    -o sha256_miner.spv

if command -v spirv-opt >/dev/null 2>&1; then
    timeout 30 spirv-opt -O --strip-debug sha256_miner.spv -o sha256_miner.tmp.spv \
        && mv sha256_miner.tmp.spv sha256_miner.spv
fi

if command -v spirv-val >/dev/null 2>&1; then
    spirv-val sha256_miner.spv
fi

ls -lh sha256_miner.spv
