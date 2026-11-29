#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source env.sh
"$PEANO_INSTALL_DIR/bin/clang++" -std=c++20 -O2 -D__AIE_API_AIE_ADF_HPP__ -DACTIVATIONS_TANH_LUT=1 \
    --target=aie2p-none-unknown-elf -I"$MLIR_AIE_INSTALL_DIR/include" \
    -I"$MLIR_AIE_INSTALL_DIR/aie_runtime_lib/AIE2P" -I"$PP_AIE_KERNELS" \
    --system-header-prefix=aie_api/ -Wno-attributes -fno-fast-math -ffunction-sections \
    -fdata-sections -fstack-size-section ${PP_KERNEL_FLAGS:-} -c head.cc -o "${PP_KERNEL_OBJECT:-head.o}"
for specification in "$@"; do
    case "$specification" in
        c4d2) flags=(--columns 4) ;;
        c4d2-gather) flags=(--columns 4 --gather) ;;
        c8d1-gather) flags=(--columns 8 --depth 1 --gather) ;;
        c8d2-gather) flags=(--columns 8 --gather) ;;
        *) printf 'Unsupported build %s\n' "$specification" >&2; exit 2 ;;
    esac
    "$PP_NATIVE_PY" design.py "${flags[@]}" > "build-$specification.log" 2>&1
done
