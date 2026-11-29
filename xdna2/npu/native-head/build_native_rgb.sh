#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source env.sh
headers="${PP_XRT_HEADERS:-$XILINX_XRT/include}"
"$PP_NATIVE_PY" generate_native_rgb_layout.py native_rgb_layout.h "$@"
opts=(-std=c++20 -O3 -march=native -Wall -Wextra -I"$headers" -Ixrt-extra-headers)
libs=(-L"$XILINX_XRT/lib" -Wl,-rpath,"$XILINX_XRT/lib" -l:libxrt_coreutil.so.2)
g++ "${opts[@]}" -fPIC -shared native_rgb.cpp "${libs[@]}" -o libppmatting_xdna.so
g++ "${opts[@]}" run_native_rgb.cpp -L. -lppmatting_xdna -Wl,-rpath,'$ORIGIN' -o run_native_rgb
