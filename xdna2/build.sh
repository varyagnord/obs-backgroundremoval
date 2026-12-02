#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
native=${PP_NATIVE_WORK:-"$PWD/npu/native-head"}
artifact=${1:?path to the verified ELF and weights package}
model=${2:?path to the fixed-input ONNX model}
build=${PP_OBS_BUILD:-"$PWD/build"}
mkdir -p "$build/bin/64bit" "$build/data/xrt"
(
    cd "$native/rust-native"
    source build-env.sh
    if [[ -n ${PP_PGO_LIBRARY:-} ]]; then
        install -m 755 "$PP_PGO_LIBRARY" "$build/data/xrt/libppmatting_xdna.so"
    else
        cargo build --release --offline
        install -m 755 "${CARGO_TARGET_DIR:-target}/release/"libppmatting_xdna.so "$build/data/xrt/libppmatting_xdna.so"
    fi
)
read -r -a graphics_cflags <<< "$(pkg-config --cflags libobs libdrm_amdgpu egl gl)"
read -r -a graphics_libs <<< "$(pkg-config --libs libobs libdrm_amdgpu egl gl)"
ort_include=${PP_ONNXRUNTIME_INCLUDE:-/usr/include/onnxruntime}
ort_library=${PP_ONNXRUNTIME_LIBRARY:--lonnxruntime}
g++ -std=c++20 -O3 -march=x86-64 -mtune=generic -ffp-contract=off -flto=auto -fPIC -fvisibility=hidden -Wall -Wextra -Werror -shared filter.cpp host-pixels.cpp \
    "${graphics_cflags[@]}" -I/usr/include/obs -I"$ort_include" -Ithird-party/gbm \
    "$ort_library" -l:libgbm.so.1 -ldl -pthread "${graphics_libs[@]}" \
    -o "$build/bin/64bit/obs-ppmatting-xdna.so"
rm -f -- "$build/bin/64bit/libppmatting_xdna.so"
cp -r data/. "$build/data/"
install -m 644 "$artifact/ppmatting-317.elf" "$build/data/ppmatting.elf"
install -m 644 "$artifact/weights.u16le" "$build/data/weights.u16le"
if [[ ! "$model" -ef "$build/data/ppmatting.onnx" ]]; then
    install -m 644 "$model" "$build/data/ppmatting.onnx"
fi
if [[ -n ${PP_OPENVINO_ROOT:-} ]]; then
    bash build-openvino.sh "$PP_OPENVINO_ROOT" "$build/data/cpu" "${PP_CPU_OPT_MODEL:?set to the INT8 ONNX, IR and sparse patch directory}"
else
    if [[ -d "$build/data/cpu" ]]; then
        printf '%s\n' 'Use a clean output directory for a build without OpenVINO.' >&2
        exit 1
    fi
fi
(
    cd "$build"
    find bin data -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
