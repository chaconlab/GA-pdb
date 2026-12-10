#!/bin/sh
# SPDX-License-Identifier: MIT
#
# Compile the CUDA kernel to PTX for a real GPU architecture.
#
# There is no NVIDIA hardware or toolkit here, and nvcc does not exist for
# macOS arm64 at all. But clang carries the NVPTX backend, and
# include/gapdb/cuda_min.hpp supplies the built-ins the SDK wrapper normally
# would, so the device code can still be type-checked and code-generated.
#
# Where there is no such clang but nvcc is on PATH (a Linux CUDA machine), nvcc
# generates the same sm_75 PTX instead. Skips rather than fails when neither is
# available: Apple's clang has the NVPTX backend stripped out, so on macOS this
# needs Homebrew LLVM or similar.
set -e
SRC="$1"
INC="$2"
OUT="${TMPDIR:-/tmp}/gapdb_kernel.ptx"

CLANG=""
for c in /opt/homebrew/opt/llvm/bin/clang++ /usr/local/opt/llvm/bin/clang++ clang++; do
    if command -v "$c" >/dev/null 2>&1 && "$c" --print-targets 2>/dev/null | grep -q nvptx64; then
        CLANG="$c"; break
    fi
done
if [ -n "$CLANG" ]; then
    TOOL="$CLANG"
    "$CLANG" -x cuda --cuda-device-only --cuda-gpu-arch=sm_75 \
        -nocudainc -nocudalib -std=c++17 -O3 -I"$INC" "$SRC" -S -o "$OUT"
elif command -v nvcc >/dev/null 2>&1; then
    TOOL=nvcc
    nvcc --ptx -arch=sm_75 -std=c++17 -O3 -I"$INC" "$SRC" -o "$OUT"
else
    echo "SKIP: no clang with an NVPTX backend and no nvcc"
    exit 0
fi

grep -q '\.target sm_75' "$OUT" || { echo "FAIL: no sm_75 target in PTX"; exit 1; }
grep -q '\.visible \.entry.*decode_blocks' "$OUT" || { echo "FAIL: kernel entry missing"; exit 1; }
FMA=$(grep -c 'fma.rn.f64' "$OUT" || true)
ST=$(grep -c 'st.global' "$OUT" || true)
[ "$FMA" -gt 0 ] || { echo "FAIL: no f64 arithmetic emitted"; exit 1; }
[ "$ST" -gt 0 ] || { echo "FAIL: kernel writes nothing"; exit 1; }
echo "ok   PTX for sm_75 ($TOOL): $(grep -c '' "$OUT") lines, entry present,"
echo "     $FMA fma.rn.f64, $ST st.global"
echo "NOTE: compiled, not executed (test_cuda_device runs it where a GPU exists)."
