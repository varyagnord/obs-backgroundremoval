#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
: "${MLIR_AIE_INSTALL_DIR:?set to the installed MLIR-AIE package directory}"
: "${PEANO_INSTALL_DIR:?set to the LLVM-AIE toolchain directory}"
: "${PP_AIE_KERNELS:?set to the aie_kernels directory in the MLIR-AIE source checkout}"
export MLIR_AIE_INSTALL_DIR PEANO_INSTALL_DIR PP_AIE_KERNELS
export XILINX_XRT="${XILINX_XRT:-/opt/xilinx/xrt}"
PP_NATIVE_WORK=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export PP_NATIVE_PY="${PP_NATIVE_PY:-$(command -v python3)}"
export PATH="$(dirname "$PP_NATIVE_PY"):$MLIR_AIE_INSTALL_DIR/bin:$XILINX_XRT/bin:$PATH"
export PYTHONPATH="$MLIR_AIE_INSTALL_DIR/python:$XILINX_XRT/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$MLIR_AIE_INSTALL_DIR/lib:$XILINX_XRT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NPU_RUNTIME=xrt OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONHOME LD_PRELOAD
