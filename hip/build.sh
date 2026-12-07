#!/usr/bin/env bash
# Build libw4a16.so. Links in a local temp dir: ld.lld fails intermittently writing to /workspace (network FS).
set -e
cd "$(dirname "$0")"
TMP=$(mktemp -d)
hipcc --offload-arch=gfx942 -O3 -std=c++17 -fPIC -shared w4a16_gemv.hip w4a16_stream.hip w4a16_lds.hip w4a16_mf1.hip w4a16_mfma.hip w4a16_gemm.hip w4a16_dequant.hip -o "$TMP/libw4a16.so"
cp "$TMP/libw4a16.so" libw4a16.so.new && mv libw4a16.so.new libw4a16.so
rm -rf "$TMP"
echo built libw4a16.so
