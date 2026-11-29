#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source env.sh
export NPU_CACHE_HOME="$PP_NATIVE_WORK/cache"
if [[ ${1:-} == --mlff2-native ]]; then
    cxx="$PEANO_INSTALL_DIR/bin/clang++"
    opts=(-std=c++20 -O2 -D__AIE_API_AIE_ADF_HPP__
          -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 -DACTIVATIONS_TANH_LUT=1
          -DPP_ATTENTION -DPP_PROJECTION_LANES -DPP_STATIC_ATTENTION
          --target=aie2p-none-unknown-elf -I"$MLIR_AIE_INSTALL_DIR/include"
          -I"$MLIR_AIE_INSTALL_DIR/aie_runtime_lib/AIE2P" -I"$PP_AIE_KERNELS"
          --system-header-prefix=aie_api/ -Wno-attributes -fno-fast-math
          -ffunction-sections -fdata-sections -fstack-size-section)
    "$cxx" "${opts[@]}" -DPP_TAIL_NATIVE_PROJECTION -c projection.cc -o projection-attention-native.o
    if [[ ${2:-} == --vector-gate ]]; then
        "$cxx" "${opts[@]}" -DPP_TAIL_GATE_VECTOR -c projection.cc -o projection-attention-vector-gate.o
        "$cxx" "${opts[@]}" -DPP_TAIL_GATE_VECTOR -DPP_TAIL_NATIVE_PROJECTION \
            -c projection.cc -o projection-attention-native-vector.o
    fi
    if [[ ${2:-} == --trace ]]; then
        "$cxx" "${opts[@]}" -DPP_PROJECTION_TRACE -c projection.cc -o projection-attention-static-trace.o
        "$cxx" "${opts[@]}" -DPP_PROJECTION_TRACE -DPP_TAIL_NATIVE_PROJECTION \
            -c projection.cc -o projection-attention-native-trace.o
    fi
    if [[ ${2:-} == --summary-carry ]]; then
        "$cxx" "${opts[@]}" -Os -DPP_TAIL_GATE_VECTOR -DPP_TAIL_NATIVE_PROJECTION -DPP_TAIL_SUMMARY_CARRY \
            -c projection.cc -o projection-attention-native-cached.o
        "$cxx" "${opts[@]}" -Os -DPP_TAIL_GATE_VECTOR -DPP_TAIL_NATIVE_PROJECTION -DPP_TAIL_SUMMARY_CARRY \
            -DPP_PROJECTION_TRACE -c projection.cc -o projection-attention-native-cached-trace.o
        "$cxx" "${opts[@]}" -DPP_TAIL_GATE_VECTOR -DPP_TAIL_NATIVE_PROJECTION -DPP_PROJECTION_TRACE \
            -c projection.cc -o projection-attention-native-vector-trace.o
    fi
    exit
fi
head_flags='-DPP_PAIR_INPUT -DPP_ROW_RING -DPP_MID_RING -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16'
PP_KERNEL_FLAGS="$head_flags" PP_KERNEL_OBJECT=head-paired-dual-ring-bfp.o ./build.sh
projection_flags=()
optimization=-O2
case " $* " in *" --label o3 "*) optimization=-O3 ;; esac
object=projection.o
case " $* " in *" --attention "*) projection_flags+=(-DPP_ATTENTION); object=projection-attention.o ;; esac
case " $* " in
    *" --timers "*)
        PP_KERNEL_FLAGS="$head_flags -DPP_TIMERS" PP_KERNEL_OBJECT=head-timers.o ./build.sh
        projection_flags+=(-DPP_TIMERS)
        object=projection-attention-timers.o ;;
esac
case " $* " in
    *" --label lanes "*|*" --label static "*)
        PP_KERNEL_FLAGS="$head_flags -DPP_PACKED_PROJECTION -DPP_PACKED_FIRST" \
            PP_KERNEL_OBJECT=head-paired-dual-ring-bfp-lanes.o ./build.sh
        projection_flags+=(-DPP_PROJECTION_LANES)
        case " $* " in
            *" --label static "*)
                projection_flags+=(-DPP_STATIC_ATTENTION)
                object="${object%.o}-static.o" ;;
            *) object="${object%.o}-lanes.o" ;;
        esac ;;
esac
"$PEANO_INSTALL_DIR/bin/clang++" -std=c++20 "$optimization" -D__AIE_API_AIE_ADF_HPP__ \
    -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 -DACTIVATIONS_TANH_LUT=1 --target=aie2p-none-unknown-elf \
    -I"$MLIR_AIE_INSTALL_DIR/include" -I"$MLIR_AIE_INSTALL_DIR/aie_runtime_lib/AIE2P" \
    -I"$PP_AIE_KERNELS" --system-header-prefix=aie_api/ -Wno-attributes \
    -fno-fast-math -ffunction-sections -fdata-sections -fstack-size-section \
    "${projection_flags[@]}" -c projection.cc -o "$object"
"$PP_NATIVE_PY" projection.py "$@"
