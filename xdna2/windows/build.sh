#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
umask 022

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
toolchain=$(realpath -e -- "${1:?Usage: build.sh LLVM_MINGW OBS_SOURCE OBS_WINDOWS OPENVINO_WHEEL_ROOT LINUX_PLUGIN OUTPUT}")
source_dir=$(realpath -e -- "${2:?OBS 32.2.2 source tree}")
obs=$(realpath -e -- "${3:?OBS 32.2.2 Windows x64 ZIP contents}")
ov=$(realpath -e -- "${4:?Extracted OpenVINO 2026.5.0 Windows x64 wheel}")
model=$(realpath -e -- "${5:?Linux release plugin folder containing the CPU model}")
out=$(realpath -m -- "${6:?Output directory}")
version=$(cat "$root/../VERSION")
name=obs-ppmatting-xdna
archive="$name-$version-windows-x64"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT

# Check the common model against the published release manifest. No NPU
# binaries or Linux libraries are part of the Windows archive.
(
    cd "$model"
    sed -n '/  data\/cpu\/ppmatting-int8\.\(bin\|xml\)$/p' "$root/../tests/verified-installed.sha256" | sha256sum --quiet -c -
)
readobj="$toolchain/bin/llvm-readobj"
dlltool="$toolchain/bin/llvm-dlltool"
cxx="$toolchain/bin/x86_64-w64-mingw32-clang++"
libobs="$source_dir/libobs"
cat > "$stage/obsconfig.h" <<'CONFIG'
#pragma once
#define OBS_DATA_PATH "data"
#define OBS_PLUGIN_PATH "obs-plugins"
#define OBS_PLUGIN_DESTINATION "obs-plugins"
#define OBS_RELEASE_CANDIDATE 0
#define OBS_BETA 0
CONFIG
{
    printf 'LIBRARY obs.dll\nEXPORTS\n'
    "$readobj" --coff-exports "$obs/bin/64bit/obs.dll" | awk '/^  Name: [A-Za-z_][A-Za-z0-9_]*$/ {print "  " $2}'
} > "$stage/obs.def"
"$dlltool" -m i386:x86-64 -d "$stage/obs.def" -l "$stage/libobs.dll.a"

package="$stage/package"
plugin="$package/obs-studio/plugins/$name"
cpu="$plugin/data/cpu"
mkdir -p "$out" "$plugin/bin/64bit" "$cpu/licenses"
"$cxx" -std=c++20 -O3 -march=x86-64 -ffp-contract=off -static -shared \
    -DNOMINMAX -DWIN32_LEAN_AND_MEAN -Wall -Wextra -Werror \
    -isystem "$libobs" -isystem "$ov/openvino/include" -I"$stage" \
    "$root/filter.cpp" "$root/../host-pixels.cpp" "$stage/libobs.dll.a" \
    -o "$plugin/bin/64bit/$name.dll"

install -m 644 "$root/../data/matte.effect" "$plugin/data/"
cp -a "$root/../data/locale" "$plugin/data/"
install -m 644 "$model/data/cpu/"ppmatting-int8.{xml,bin} "$cpu/"
install -m 644 "$ov/openvino/libs/"{openvino.dll,openvino_c.dll,openvino_intel_cpu_plugin.dll,openvino_ir_frontend.dll,tbb12.dll,tbbmalloc.dll,tbbbind_2_5.dll} "$cpu/"
cp -a "$ov/openvino-2026.5.0.dist-info/licenses/." "$cpu/licenses/"
install -m 644 "$root/../../LICENSES/"{GPL-3.0-or-later,Apache-2.0}.txt "$plugin/"
install -m 644 "$toolchain/LICENSE.TXT" "$plugin/LLVM-MinGW-NOTICE.txt"
install -m 644 "$root/INSTALL.md" "$package/"
(
    cd "$package"
    find obs-studio -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
    zip -qr "$stage/$archive.zip" .
)
install -m 644 "$stage/$archive.zip" "$out/$archive.zip"
(cd "$out" && sha256sum "$archive.zip" > SHA256SUMS)
