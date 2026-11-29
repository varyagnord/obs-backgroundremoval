#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source env.sh
cxx="$PEANO_INSTALL_DIR/bin/clang++"
opts=(-std=c++20 -O2 -D__AIE_API_AIE_ADF_HPP__ -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16
      --target=aie2p-none-unknown-elf -I"$MLIR_AIE_INSTALL_DIR/include" --system-header-prefix=aie_api/
      -Wno-attributes -fno-fast-math -ffunction-sections -fdata-sections -fstack-size-section)
front_opts=("${opts[@]}" -Os)
"$cxx" "${opts[@]}" -DPP_PACK_PANELS=64 -c coarse_pack.cc -o mlff8_front_pack.o
"$cxx" "${front_opts[@]}" -c mlff8_front.cc -o mlff8_front.o
if [[ ${1:-} == --mlff16 || ${1:-} == --decoder-fronts ]]; then
    "$cxx" "${front_opts[@]}" -DPP_MLFF16_HIGH -c mlff8_front.cc -o mlff16_high.o
    "$cxx" "${front_opts[@]}" -DPP_MLFF16_HIGH -DPP_MLFF16_PAIR -c mlff8_front.cc -o mlff16_high_pair.o
    "$cxx" "${front_opts[@]}" -DPP_MLFF16_FRONT -c mlff8_front.cc -o mlff16_front.o
fi
if [[ ${1:-} == --trace-mlff16 ]]; then
    "$cxx" "${opts[@]}" -DPP_MLFF16_HIGH -DPP_MLFF16_TRACE -c mlff8_front.cc -o mlff16_high_trace.o
    "$cxx" "${opts[@]}" -DPP_MLFF16_HIGH -DPP_MLFF16_TRACE -DPP_MLFF16_PAIR -c mlff8_front.cc -o mlff16_high_pair_trace.o
fi
if [[ ${1:-} == --mlff32 || ${1:-} == --decoder-fronts ]]; then
    "$cxx" "${opts[@]}" -DPP_PACK_PANELS=128 -c coarse_pack.cc -o mlff32_front_pack.o
    "$cxx" "${front_opts[@]}" -DPP_MLFF32_FRONT -DPP_MLFF32_HIGH -DPP_MLFF16_PAIR -c mlff8_front.cc -o mlff32_high.o
    "$cxx" "${front_opts[@]}" -DPP_MLFF32_FRONT -DPP_MLFF16_PAIR -c mlff8_front.cc -o mlff32_dpp.o
fi
if [[ ${1:-} == --trace-mlff32 ]]; then
    "$cxx" "${opts[@]}" -DPP_MLFF32_FRONT -DPP_MLFF32_HIGH -DPP_MLFF16_PAIR -DPP_MLFF32_TRACE -c mlff8_front.cc -o mlff32_high_trace.o
fi
if [[ ${1:-} == --dpp ]]; then
    "$cxx" "${opts[@]}" -DPP_MLFF32_FRONT -DPP_MLFF16_PAIR -c mlff8_front.cc -o dpp_projection.o
    "$cxx" "${opts[@]}" -c dpp_tail.cc -o dpp_tail.o
    "$cxx" "${opts[@]}" -DPP_DPP_TRACE -c dpp_tail.cc -o dpp_tail_trace.o
    "$cxx" "${opts[@]}" -DPP_DPP_COMPACT -c dpp_tail.cc -o dpp_tail_compact.o
    "$cxx" "${opts[@]}" -DPP_DPP_COMPACT -DPP_DPP_TRACE -c dpp_tail.cc -o dpp_tail_compact_trace.o
    "$PP_NATIVE_PY" dpp_tail.py --emit-compact-layout > dpp_resize_layout.inc
    "$cxx" "${opts[@]}" -DPP_DPP_FIXED -c dpp_tail.cc -o dpp_tail_fixed.o
    "$cxx" "${opts[@]}" -DPP_DPP_FIXED -DPP_DPP_TRACE -c dpp_tail.cc -o dpp_tail_fixed_trace.o
fi
if [[ ${1:-} == --dpp-mlp ]]; then
    for grid in 2 4 6; do
        "$cxx" "${opts[@]}" -DPP_MLFF32_FRONT -DPP_MLFF16_PAIR -DPP_DPP_MLP -DPP_DPP_GRID="$grid" \
            -c mlff8_front.cc -o "dpp_mlp_$grid.o"
    done
fi
if [[ ${1:-} == --dpp-mlp-bfp ]]; then
    for grid in 2 4 6; do
        "$cxx" "${opts[@]}" -DPP_MLFF32_FRONT -DPP_MLFF16_PAIR -DPP_DPP_MLP -DPP_DPP_PACK_ACTIVATION \
            -DPP_DPP_GRID="$grid" -c mlff8_front.cc -o "dpp_mlp_${grid}_bfp.o"
    done
fi
if [[ ${1:-} == --dpp-attention ]]; then
    "$cxx" "${opts[@]}" -c dpp_pool.cc -o dpp_pool.o
    for grid in 2 4 6; do
        for mode in dot matrix; do
            flags=()
            if [[ "$mode" == matrix ]]; then
                flags=(-DPP_DPP_MATRIX)
            fi
            "$cxx" "${opts[@]}" "${flags[@]}" -DPP_MLFF32_FRONT -DPP_MLFF16_PAIR -DPP_DPP_ATTN -DPP_DPP_GRID="$grid" \
                -c mlff8_front.cc -o "dpp_attention_${grid}_${mode}.o"
            if [[ "$grid" == 6 ]]; then
                "$cxx" "${opts[@]}" "${flags[@]}" -DPP_MLFF32_FRONT -DPP_MLFF16_PAIR -DPP_DPP_ATTN \
                    -DPP_DPP_GRID=6 -DPP_DPP_ATTN_TRACE -c mlff8_front.cc -o "dpp_attention_6_${mode}_trace.o"
            fi
        done
    done
fi
if [[ ${1:-} == --dpp-neck ]]; then
    "$cxx" "${opts[@]}" -DPP_DPP_NECK -DPP_MLFF16_PAIR -c mlff8_front.cc -o dpp_mid.o
    "$cxx" "${opts[@]}" -c dpp_neck.cc -o dpp_neck.o
    "$cxx" "${opts[@]}" -DPP_PACK_PANELS=232 -c coarse_pack.cc -o dpp_neck_pack.o
fi
if [[ ${1:-} == --dpp-vector-softmax ]]; then
    for grid in 2 4 6; do
        for mode in dot matrix; do
            flags=(-I"$PP_AIE_KERNELS" -DPP_DPP_SOFTMAX_VEC -DEXP2_BF16_ACCURATE)
            if [[ "$mode" == matrix ]]; then
                flags+=(-DPP_DPP_MATRIX)
            fi
            "$cxx" "${opts[@]}" "${flags[@]}" -DPP_MLFF32_FRONT -DPP_MLFF16_PAIR -DPP_DPP_ATTN -DPP_DPP_GRID="$grid" \
                -c mlff8_front.cc -o "dpp_attention_${grid}_${mode}_softmax.o"
            if [[ "$grid" == 6 ]]; then
                "$cxx" "${opts[@]}" "${flags[@]}" -DPP_MLFF32_FRONT -DPP_MLFF16_PAIR -DPP_DPP_ATTN -DPP_DPP_GRID=6 \
                    -DPP_DPP_ATTN_TRACE -c mlff8_front.cc -o "dpp_attention_6_${mode}_softmax_trace.o"
            fi
        done
    done
fi
