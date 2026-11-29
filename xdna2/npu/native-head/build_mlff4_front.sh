#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source env.sh
"$PEANO_INSTALL_DIR/bin/clang++" -std=c++20 -Os -D__AIE_API_AIE_ADF_HPP__ \
  -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 --target=aie2p-none-unknown-elf \
  -I"$MLIR_AIE_INSTALL_DIR/include" --system-header-prefix=aie_api/ -Wno-attributes \
  -fno-fast-math -ffunction-sections -fdata-sections -fstack-size-section \
  -c mlff4_front.cc -o mlff4_front.o
