#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

sdk=${1:?Path to the OpenVINO 2026.5 wheel package directory}
output=${2:?Output directory for the CPU adapter and support files}
models=${3:?Directory containing the checked INT8 ONNX, IR and sparse patch}
core="$sdk/libs/libopenvino.so.2650"
frontend="$sdk/libs/libopenvino_onnx_frontend.so.2650"
ir_frontend="$sdk/libs/libopenvino_ir_frontend.so.2650"
licenses=("$sdk"/../openvino-2026.5*.dist-info/licenses)
[[ -r "$core" && -r "$frontend" && -r "$ir_frontend" &&
   ${#licenses[@]} == 1 && -d ${licenses[0]} ]]
mkdir -p -- "$output/licenses"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

spatial=cpu/spatial-sparsity
flags=(-std=c++20 -O3 -march=x86-64 -Wall -Wextra -Werror -fPIC)
exports=(-DPP_SPARSE_STRIPES -DPP_SPARSE_PANELS -DPP_SPARSE_GRID -DPP_SPARSE_COMPACT)
link=(-isystem "$sdk/include" -L "$sdk/libs" -l:"${core##*/}" -Wl,--disable-new-dtags,-rpath,'$ORIGIN' -Wl,-z,defs)

g++ "${flags[@]}" -mtune=native -c "$spatial/spatial.cpp" -o "$scratch/spatial.o"
g++ "${flags[@]}" -mtune=native -c cpu/activation-sparsity/pointwise.cpp -o "$scratch/pointwise.o"
g++ "${flags[@]}" -mtune=generic -ffp-contract=off -fvisibility=hidden -shared -pthread "${exports[@]}" \
    cpu/openvino-cpu.cpp "$scratch/spatial.o" "$scratch/pointwise.o" cpu/output-sigmoid/kernel.cpp \
    -I. -Icpu -I"$spatial" "${link[@]}" -ltbb -ldl -o "$output/ppmatting-cpu.so"
g++ "${flags[@]}" -mtune=generic -ffp-contract=off -fvisibility=hidden -shared -pthread \
    -DPP_SPARSE_SHARE_BLOB -DPP_SPARSE_MMAP_DICT -DPP_SPARSE_CHUNK_DIGEST \
    "$spatial/cache-helper.cpp" -Icpu "${link[@]}" -lzstd -lcrypto -o "$output/ppmatting-sparse-cache.so"

install -m 755 -- "$core" "$frontend" "$ir_frontend" "$sdk/libs/libopenvino_intel_cpu_plugin.so" \
    "$sdk/libs/"{libtbb.so.12,libtbbmalloc.so.2,libtbbbind_2_5.so.3,libhwloc.so.15} "$output/"
cp -r -- "${licenses[0]}/." "$output/licenses/"
install -m 644 -- "$models/"ppmatting-int8.{onnx,xml,bin,sparse.zst} "$output/"
