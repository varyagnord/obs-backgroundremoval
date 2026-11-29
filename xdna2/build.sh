#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
native=${PP_NATIVE_WORK:-"$PWD/npu/native-head"}
artifact=${1:?path to the verified ELF and weights package}
model=${2:?path to the fixed-input ONNX model}
build=${PP_OBS_BUILD:-"$PWD/build"}
mkdir -p "$build/bin/64bit" "$build/data"
(
    cd "$native/rust-native"
    source build-env.sh
    if [[ -n ${PP_PGO_LIBRARY:-} ]]; then
        install -m 755 "$PP_PGO_LIBRARY" "$build/bin/64bit/libppmatting_xdna.so"
    else
        cargo build --release --offline
        install -m 755 "${CARGO_TARGET_DIR:-target}/release/libppmatting_xdna.so" "$build/bin/64bit/libppmatting_xdna.so"
    fi
)
read -r -a graphics_cflags <<< "$(pkg-config --cflags libobs libdrm_amdgpu egl gl)"
read -r -a graphics_libs <<< "$(pkg-config --libs libobs libdrm_amdgpu egl gl)"
g++ -std=c++20 -O3 -ffp-contract=off -flto -fPIC -fvisibility=hidden -Wall -Wextra -Werror -shared filter.cpp \
    "${graphics_cflags[@]}" -I/usr/include/obs -I/usr/include/onnxruntime -Ithird-party/gbm \
    -lonnxruntime -l:libgbm.so.1 -ldl -pthread "${graphics_libs[@]}" \
    -L"$build/bin/64bit" -lppmatting_xdna -Wl,-rpath,'$ORIGIN' \
    -o "$build/bin/64bit/obs-ppmatting-xdna.so"
cp -r data/. "$build/data/"
install -m 644 "$artifact/ppmatting-317.elf" "$build/data/ppmatting.elf"
install -m 644 "$artifact/weights.u16le" "$build/data/weights.u16le"
if [[ ! "$model" -ef "$build/data/ppmatting.onnx" ]]; then
    install -m 644 "$model" "$build/data/ppmatting.onnx"
fi
(cd "$build" && sha256sum bin/64bit/*.so data/ppmatting.elf data/weights.u16le data/ppmatting.onnx > SHA256SUMS)
