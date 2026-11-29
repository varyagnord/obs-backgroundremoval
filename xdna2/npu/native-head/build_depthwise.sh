#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source env.sh
export NPU_CACHE_HOME="$PP_NATIVE_WORK/cache"
build_kernel() {
    "$PEANO_INSTALL_DIR/bin/clang++" -std=c++20 -O2 -D__AIE_API_AIE_ADF_HPP__ --target=aie2p-none-unknown-elf \
        -I"$MLIR_AIE_INSTALL_DIR/include" --system-header-prefix=aie_api/ -Wno-attributes \
        -fno-fast-math -ffunction-sections -fdata-sections -fstack-size-section \
        -c depthwise.cc -o depthwise.o
}
build_pointwise() {
    "$PEANO_INSTALL_DIR/bin/clang++" -std=c++20 -O2 -D__AIE_API_AIE_ADF_HPP__ \
        -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 --target=aie2p-none-unknown-elf \
        -I"$MLIR_AIE_INSTALL_DIR/include" --system-header-prefix=aie_api/ -Wno-attributes \
        -fno-fast-math -ffunction-sections -fdata-sections -fstack-size-section \
        -c pointwise.cc -o pointwise.o
}
flags='-DPP_PAIR_INPUT -DPP_ROW_RING -DPP_MID_RING -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 -DPP_PACKED_PROJECTION -DPP_PACKED_FIRST -DPP_TAIL_PAIR -DPP_TAIL_INSPECT'
if [[ ${1:-} == --native-head-kernel ]]; then
    PP_KERNEL_FLAGS="$flags -DPP_NATIVE_WIDE_HEAD" PP_KERNEL_OBJECT=head-depthwise-native.o ./build.sh
    exit
fi
if [[ ${1:-} == --pointwise-kernel ]]; then
    build_pointwise
    exit
fi
if [[ ${1:-} == --kernel-only ]]; then
    build_kernel
    exit
fi
./build_projection.sh --attention --stripes --shared --label static
PP_KERNEL_FLAGS="$flags" PP_KERNEL_OBJECT=head-depthwise.o ./build.sh
build_kernel
case " $* " in
    *" --pointwise "*)
        build_pointwise ;;
esac
case " $* " in
    *" --stem "*)
        "$PEANO_INSTALL_DIR/bin/clang++" -std=c++20 -O2 -D__AIE_API_AIE_ADF_HPP__ \
            -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 --target=aie2p-none-unknown-elf \
            -I"$MLIR_AIE_INSTALL_DIR/include" --system-header-prefix=aie_api/ -Wno-attributes \
            -fno-fast-math -ffunction-sections -fdata-sections -fstack-size-section \
            -c stem.cc -o stem.o ;;
esac
"$PP_NATIVE_PY" depthwise.py "$@"
