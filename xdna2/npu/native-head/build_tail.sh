#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source env.sh
export NPU_CACHE_HOME="$PP_NATIVE_WORK/cache"
PP_KERNEL_FLAGS='-DPP_PAIR_INPUT -DPP_ROW_RING -DPP_MID_RING -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16' \
    PP_KERNEL_OBJECT=head-paired-dual-ring-bfp.o ./build.sh
"$PP_NATIVE_PY" tail.py --rows 2 --variant=-paired-dual-ring-bfp
