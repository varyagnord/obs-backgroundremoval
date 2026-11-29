#!/usr/bin/env bash
# Source this file before building this crate on the research host.
if ! command -v cargo >/dev/null 2>&1 && [[ -x "$HOME/.cargo/bin/cargo" ]]; then
    export PATH="$HOME/.cargo/bin:$PATH"
fi
export PP_XRT_HEADERS="${PP_XRT_HEADERS:-${XILINX_XRT:-/opt/xilinx/xrt}/include}"
export PP_XRT_LIB="${PP_XRT_LIB:-${XILINX_XRT:-/opt/xilinx/xrt}/lib}"
export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"
