#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source env.sh
export NPU_CACHE_HOME="$PP_NATIVE_WORK/cache"
compile() {
    local source=coarse_project.cc
    local object=$1
    shift
    if [[ $object == coarse_pack.o || $object == mlff2-low-pack.o ]]; then source=coarse_pack.cc; fi
    "$PEANO_INSTALL_DIR/bin/clang++" -std=c++20 -O2 -D__AIE_API_AIE_ADF_HPP__ \
      -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 --target=aie2p-none-unknown-elf \
      -DACTIVATIONS_TANH_LUT=1 -I"$PP_AIE_KERNELS" \
      -I"$MLIR_AIE_INSTALL_DIR/include" -I"$MLIR_AIE_INSTALL_DIR/aie_runtime_lib/AIE2P" --system-header-prefix=aie_api/ -Wno-attributes \
      -fno-fast-math -ffunction-sections -fdata-sections -fstack-size-section \
      "$@" -c "$source" -o "$object"
}
if [[ ${1:-} == --mlff2-low-kernel ]]; then
    compile coarse_attention_mlff2_low.o -DPP_COARSE_ATTENTION -DPP_COARSE_NATIVE_WEIGHTS -DPP_COARSE_MLFF2_LOW
    compile coarse_attention_mlff2_low_packed.o -DPP_COARSE_ATTENTION -DPP_COARSE_NATIVE_WEIGHTS \
        -DPP_COARSE_MLFF2_LOW -DPP_MLFF_PACKED_ATTENTION
    compile coarse_attention_mlff2_low_cached.o -Os -DPP_COARSE_ATTENTION -DPP_COARSE_NATIVE_WEIGHTS \
        -DPP_COARSE_MLFF2_LOW -DPP_COARSE_SUMMARY_CARRY
    compile coarse_attention_mlff2_low_cached_dma.o -Os -DPP_COARSE_ATTENTION -DPP_COARSE_NATIVE_WEIGHTS \
        -DPP_COARSE_MLFF2_LOW -DPP_COARSE_SUMMARY_CARRY -DPP_COARSE_AUXILIARY_DMA -DPP_TAIL_GATE_VECTOR
    exit
fi
if [[ ${1:-} == --pack-mlff2-low ]]; then
    compile mlff2-low-pack.o -DPP_PACK_PANELS=16
    "$PP_NATIVE_PY" coarse_pack.py --mlff2-low "${@:2}"
    exit
fi
compile coarse_project.o
compile coarse_project_packed.o -DPP_COARSE_PACKED_MAC
compile coarse_attention_b4.o -DPP_COARSE_ATTENTION -DPP_COARSE_BLOCK=4
compile coarse_attention_b8.o -DPP_COARSE_ATTENTION -DPP_COARSE_BLOCK=8
compile coarse_attention_native_b8.o -DPP_COARSE_ATTENTION -DPP_COARSE_NATIVE_WEIGHTS
compile coarse_attention_native_color.o -DPP_COARSE_ATTENTION -DPP_COARSE_NATIVE_WEIGHTS -DPP_COARSE_COLOR_BETWEEN
compile coarse_attention_native_b8_cycles.o -DPP_COARSE_ATTENTION -DPP_COARSE_NATIVE_WEIGHTS -DPP_COARSE_CYCLES
if [[ ${1:-} == --prepare-native-weights ]]; then
    compile coarse_pack.o
    "$PP_NATIVE_PY" coarse_pack.py
    shift
fi
"$PP_NATIVE_PY" coarse_project.py "$@"
