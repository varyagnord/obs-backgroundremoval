#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source env.sh
export NPU_CACHE_HOME="$PP_NATIVE_WORK/cache"
cxx="$PEANO_INSTALL_DIR/bin/clang++"
opts=(-std=c++20 -D__AIE_API_AIE_ADF_HPP__ -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16
      -DACTIVATIONS_TANH_LUT=1 --target=aie2p-none-unknown-elf -I"$MLIR_AIE_INSTALL_DIR/include"
      -I"$MLIR_AIE_INSTALL_DIR/aie_runtime_lib/AIE2P" -I"$PP_AIE_KERNELS"
      --system-header-prefix=aie_api/ -Wno-attributes -fno-fast-math -ffunction-sections -fdata-sections -fstack-size-section)
if [[ ${1:-} == --packed-decoder-attention ]]; then
    opts+=(-Os)
    packed=(-DPP_MLFF_PACKED_ATTENTION -DPP_SHIFTED_WINDOWS -DPP_MLFF8_CARRY)
    "$cxx" "${opts[@]}" "${packed[@]}" -DPP_MLFF8_PAIR -c mlff8_tail.cc -o mlff8_tail_carry_packed.o
    "$cxx" "${opts[@]}" "${packed[@]}" -DPP_MLFF16 -c mlff8_tail.cc -o mlff16_tail_carry_packed.o
    "$cxx" "${opts[@]}" "${packed[@]}" -DPP_MLFF32 -DPP_WIDE_ATTENTION \
        -c mlff8_tail.cc -o mlff32_tail_wide_packed.o
    exit
fi
opts+=(-O2)
"$cxx" "${opts[@]}" -DPP_PACK_PANELS=72 -c coarse_pack.cc -o mlff8_pack.o
"$cxx" "${opts[@]}" -c mlff8_tail.cc -o mlff8_tail.o
"$cxx" "${opts[@]}" -DPP_ATTENTION_PROBE -c mlff8_tail.cc -o mlff8_probe.o
"$cxx" "${opts[@]}" -DPP_MLFF8_CYCLES -c mlff8_tail.cc -o mlff8_tail_timed.o
"$cxx" "${opts[@]}" -DPP_MLFF8_PAIR -c mlff8_tail.cc -o mlff8_tail_pair.o
"$cxx" "${opts[@]}" -DPP_SHIFTED_WINDOWS -c mlff8_tail.cc -o mlff8_tail_shifted.o
"$cxx" "${opts[@]}" -DPP_SHIFTED_WINDOWS -DPP_ATTENTION_PROBE -c mlff8_tail.cc -o mlff8_probe_shifted.o
"$cxx" "${opts[@]}" -DPP_SHIFTED_WINDOWS -DPP_MLFF8_PAIR -c mlff8_tail.cc -o mlff8_tail_combined.o
"$cxx" "${opts[@]}" -DPP_SHIFTED_WINDOWS -DPP_MLFF8_PAIR -DPP_MLFF8_CARRY -c mlff8_tail.cc -o mlff8_tail_carry.o
"$cxx" "${opts[@]}" -DPP_MLFF16 -DPP_SHIFTED_WINDOWS -c mlff8_tail.cc -o mlff16_tail.o
"$cxx" "${opts[@]}" -DPP_MLFF16 -DPP_SHIFTED_WINDOWS -DPP_MLFF8_CARRY -c mlff8_tail.cc -o mlff16_tail_carry.o
if [[ ${1:-} == --mlff32 ]]; then
    "$cxx" "${opts[@]}" -DPP_MLFF32 -DPP_SHIFTED_WINDOWS -c mlff8_tail.cc -o mlff32_tail.o
    "$cxx" "${opts[@]}" -DPP_MLFF32 -DPP_SHIFTED_WINDOWS -DPP_MLFF8_CARRY -c mlff8_tail.cc -o mlff32_tail_carry.o
    "$cxx" "${opts[@]}" -DPP_MLFF32 -DPP_SHIFTED_WINDOWS -DPP_MLFF8_CARRY -DPP_WIDE_ATTENTION -c mlff8_tail.cc -o mlff32_tail_wide.o
fi
